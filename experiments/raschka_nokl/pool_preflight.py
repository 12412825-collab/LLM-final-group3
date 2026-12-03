"""CPU checks for release queues consumed by the existing No-KL runners."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from reward import scalar


NATIVE_FIELDS = ('question_id', 'canonical_question_id', 'source_id', 'problem', 'canonical_answer', 'split')
RELEASE_FIELDS = ('parent_question_id', 'answer_type', 'target_unit', 'relation_family', 'answerability', 'release_version')
ROLE_MARKER = re.compile(r'<\|[^<>\r\n]+\|>|</?think>', re.I)


def unique_keys(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f'duplicate JSON field {key!r}')
        output[key] = value
    return output


def read_pinned(path, expected):
    raw = path.read_bytes()
    if not re.fullmatch('[a-f0-9]{64}', expected) or sha256(raw).hexdigest() != expected:
        raise ValueError('question queue does not match the pinned SHA-256')
    return [json.loads(line, object_pairs_hook=unique_keys) for line in raw.splitlines()]


def check_queue(rows, *, mode, release=None, split='train', legacy_prefix=0, complete_pairs=False):
    if not rows or not 0 <= legacy_prefix <= len(rows):
        raise ValueError('expected a nonempty native queue and a valid prefix length')
    if mode not in ('scalar', 'mixed'):
        raise ValueError('unknown native reward domain')
    ids, canonical_ids, prompts = set(), set(), set()
    pairs, parents, types, families, sources = defaultdict(list), {}, Counter(), Counter(), Counter()
    for pos, row in enumerate(rows):
        strict = release is not None and pos >= legacy_prefix
        fields = NATIVE_FIELDS + RELEASE_FIELDS if strict else NATIVE_FIELDS
        if (not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip() for key in fields)
                or row['split'] != split or ROLE_MARKER.search(row['problem'])):
            raise ValueError(f'invalid native question row at position {pos + 1}')
        identifier, canonical = row['question_id'], row['canonical_question_id']
        prompt = ' '.join(unicodedata.normalize('NFKC', row['problem']).casefold().split())
        if identifier in ids or canonical in canonical_ids or (strict and prompt in prompts):
            raise ValueError(f'duplicated question identity at position {pos + 1}')
        ids.add(identifier)
        canonical_ids.add(canonical)
        prompts.add(prompt)
        answer = row['canonical_answer']
        kind = 'underdetermined' if answer == 'None' else 'answerable'
        evidence = row.get('verification_evidence')
        if strict and (row['release_version'] != release or row['answerability'] != kind
                       or row['answer_type'] != ('none' if kind == 'underdetermined' else 'scalar')
                       or not isinstance(evidence, dict) or not evidence):
            raise ValueError(f'invalid release evidence or answer domain at position {pos + 1}')
        if kind == 'underdetermined':
            if mode != 'mixed':
                raise ValueError('the scalar No-KL reward does not support None')
            if strict:
                targets = evidence.get('witness_targets')
                if (not row.get('pair_id') or not isinstance(targets, list) or len(targets) != 2
                        or scalar(targets[0]) == scalar(targets[1])):
                    raise ValueError('underdetermined row needs distinct exact witness targets')
        else:
            scalar(answer)
        if strict:
            parent = row['parent_question_id']
            group = row.get('group_id', row['source_id'])
            group_split = (row['source_id'], group, row['split'])
            if parents.setdefault(parent, group_split) != group_split:
                raise ValueError('a source parent must stay inside one group and split')
        if row.get('pair_id'):
            pairs[row['pair_id']].append((kind, row['source_id'], row.get('group_id'), row.get('parent_question_id'),
                                         row.get('relation_family'), row.get('target_unit')))
        types[kind] += 1
        families[row.get('relation_family', row.get('relation', 'legacy'))] += 1
        sources[row['source_id']] += 1
    if complete_pairs:
        for pair in pairs.values():
            if (len(pair) != 2 or {x[0] for x in pair} != {'answerable', 'underdetermined'}
                    or pair[0][1:] != pair[1][1:]):
                raise ValueError('a paired queue must retain both arms, source, target unit and relation')
        if not pairs or types['underdetermined'] != len(pairs):
            raise ValueError('an underdetermined row must belong to an intact pair')
    return {'rows': len(rows), 'unique_canonical_questions': len(canonical_ids), 'sources': len(sources),
            'largest_source_rows': max(sources.values()), 'relations': dict(families), 'answerability': dict(types),
            'pair_ids': len(pairs), 'native_split': split, 'legacy_prefix_rows': legacy_prefix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--mode', choices=('scalar', 'mixed'), default='scalar')
    parser.add_argument('--split', choices=('train', 'dev'), default='train')
    parser.add_argument('--release')
    parser.add_argument('--complete-pairs', action='store_true')
    parser.add_argument('--parent-pool', type=Path)
    parser.add_argument('--parent-pool-sha256')
    parser.add_argument('--preserve-prefix', type=int, default=0)
    args = parser.parse_args()
    try:
        rows = read_pinned(args.pool, args.sha256)
        if args.parent_pool or args.preserve_prefix or args.parent_pool_sha256:
            if not (args.parent_pool and args.parent_pool_sha256 and args.preserve_prefix > 0):
                raise ValueError('continuation requires the previous pin and a positive preserved prefix')
            parent = read_pinned(args.parent_pool, args.parent_pool_sha256)
            if len(parent) < args.preserve_prefix or parent[:args.preserve_prefix] != rows[:args.preserve_prefix]:
                raise ValueError('continuation changed a previously sealed native row')
        result = check_queue(rows, mode=args.mode, release=args.release, split=args.split,
                             complete_pairs=args.complete_pairs, legacy_prefix=args.preserve_prefix)
    except (OSError, ValueError, ArithmeticError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({'status': 'NATIVE_QUEUE_PREFLIGHT_PASS', 'pool_sha256': args.sha256,
                      'reward_mode': args.mode, 'model_loaded': False, 'optimizer_updates': 0, **result}, sort_keys=True))


if __name__ == '__main__':
    main()
