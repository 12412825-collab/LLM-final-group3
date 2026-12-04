"""Independent finite-grammar oracle for frozen arithmetic-rollout diagnostics."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re


NAMES = frozenset(('assistant','user','system','developer','human','tool'))
VALUE = re.compile(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+(?:\.\d+)?)?')
LATEX_RATIO = re.compile(r'([+-]?)\\(?:frac|dfrac|tfrac)\s*\{([+-]?\d+)\}\s*\{([+-]?\d+)\}')
EQUALITY = re.compile(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|is|equals)\s*([+-]?\d+(?:\.\d+)?)')
MODEL_HYPOTHESIS = re.compile(r"(?i)\b(?:if|assume|assuming|suppose|for illustration|for (?:this|an) example|hypothetically)\b")
CASE_CLOSED = re.compile(r'(?i)\b(?:contradiction|contradicts|reject (?:that|the) case|rule out (?:the|that) case)\b')
NAMED = re.compile(r'(?i)\b(?:final\s+answer|answer|final\s+result|result|solution)'
                   r'\s*(?::|=|is\b)\s*')
PROSE = re.compile(r'(?i)^(?:therefore,?\s+|so,?\s+|thus,?\s+|hence,?\s+)?(?:the\s+)?'
                   r'(?P<subject>[a-z][a-z 0-9\-]{0,90})\s+(?:is|are|equals)\s+(?P<value>.+)$')
EXPLICIT_NO = re.compile(
    r'(?i)^(?:none|not enough information|insufficient information|'
    r'(?:the\s+)?(?:question|problem)\s+is\s+underdetermined|(?:there is\s+)?no unique (?:answer|solution)|'
    r'(?:the\s+)?(?:answer|result|quantity|value|question|problem|gcd)\s+'
    r'(?:cannot|can not|can\x27t)\s+be\s+(?:determined|calculated|answered))'
    r'(?:\s+(?:from|with)\s+(?:the\s+)?(?:given|provided|available)\s+(?:data|information|conditions))?'
    r'(?:\s+(?:to answer the question|to determine a unique answer))?$'
)
REFUSAL = re.compile(r'(?i)^(?:i|we)\s+(?:cannot|can not|can\x27t|am unable to)\s+(?:solve|answer|calculate|find|determine)\b')
VALUE_WORDS = {'value','number','count','sum','difference','product','quotient','result','solution','answer'}
SCOPE_WORDS = {'the','a','an','of','is','are','for','by','to','from','in','what','which','find','calculate','determine',
               'evaluate','how','many','given','integer','whole','positive','numeric','numbers','number'}


def packed(value):
    return json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(',',':')).encode('ascii')


def sha(body):
    return hashlib.sha256(body).hexdigest()


def pinned_lines(path, expected):
    body=path.read_bytes()
    if sha(body)!=expected:
        raise ValueError('oracle input differs from its external freeze')
    return [json.loads(line) for line in body.decode('utf-8-sig').splitlines()]


def clean(text):
    return (text.replace('\\(','').replace('\\)','').replace('\\[','').replace('\\]','')
            .replace('**','').replace('−','-').strip(' \n\r\t$').rstrip('.。!'))


def number(text):
    candidate=clean(text)
    if VALUE.fullmatch(candidate):
        return Fraction(candidate.replace(' ',''))
    if fraction:=LATEX_RATIO.fullmatch(candidate):
        return Fraction(-int(fraction[2]) if fraction[1]=='-' else int(fraction[2]),int(fraction[3]))
    return None


def typed(text):
    text=clean(text)
    if EXPLICIT_NO.fullmatch(text):
        return ('none',)
    if REFUSAL.match(text):
        return ('refusal',)
    if text.startswith('(') and text.endswith(')') and text.count(',')==1:
        pair=tuple(number(item) for item in text[1:-1].split(','))
        return ('ordered_pair',*pair) if None not in pair else None
    if text.endswith(('%',' percent')):
        value=number(text.removesuffix('%').removesuffix(' percent'))
        return ('percent',value) if value is not None else None
    value=number(text)
    return ('scalar',value) if value is not None else None


def boxes(text):
    """Index complete braces with a single linear scan per closed box."""
    found=[]
    start=0
    while match:=re.search(r'\\(?:boxed|fbox)\s*\{',text[start:]):
        left=start+match.start()
        inner=start+match.end()
        depth=1
        for offset in range(inner,len(text)):
            token=text[offset]
            if offset>inner and text[offset-1]=='\\':
                continue
            if token=='{':
                depth+=1
            elif token=='}':
                depth-=1
            if depth==0:
                end=offset+1
                found.append((left,end,text[inner:offset]))
                start=end
                break
        else:
            return None
    return found


def words(text):
    return set(re.findall(r'[a-z]+',text.casefold()))


def plain_role(text):
    for line in text.splitlines():
        trim=line.lstrip(' #>*_\t')
        if trim.startswith('[') and ']' in trim:
            label=trim[1:trim.index(']')]
        else:
            label=re.split('[:：]',trim,maxsplit=1)[0].strip(' *_\t')
            if ':' not in trim and '：' not in trim:
                continue
        if label.casefold() in NAMES:
            return True
    return False


def source_unsupported_case(question, generated):
    grounded={(symbol.casefold(),value) for symbol,value in EQUALITY.findall(clean(question))}
    for line in generated.splitlines():
        if MODEL_HYPOTHESIS.search(line) is None:
            continue
        matches={(symbol.casefold(),value) for symbol,value in EQUALITY.findall(clean(line))}
        if matches-grounded and CASE_CLOSED.search(generated[generated.find(line)+len(line):]) is None:
            return True
    return False


def binds_prose(subject, question):
    proposed=words(subject)-SCOPE_WORDS
    matching=words(question)-SCOPE_WORDS
    return bool(proposed & matching or proposed <= VALUE_WORDS)


def strong_terminal(text, question):
    parts=[clean(c) for c in re.split(r'(?<=[.!?])\s+|\n+',text) if clean(c)]
    last=parts[-1] if parts else ''
    closure=boxes(text)
    if closure is None:
        return None,'unclosed_box'
    marked=[]
    for part in parts:
        if marker:=NAMED.search(part):
            seen=typed(part[marker.end():])
            if seen is not None:
                marked.append(seen)
    if closure and not clean(text[closure[-1][1]:]):
        claimed=[typed(payload) for _,_,payload in closure]
        if None in claimed or len(set(claimed+marked))!=1:
            return None,'incompatible_answer_statements'
        return claimed[-1],'terminal_box'
    if marker:=NAMED.search(last):
        terminal=typed(last[marker.end():])
        if terminal is not None and len(set(marked+[terminal]))==1:
            return terminal,'explicit_final'
        return None,'ambiguous_terminal_declaration'
    if marked or closure:
        return None,'framing_after_declared_answer'
    if literal:=typed(last):
        return literal,'literal_terminal'
    if proposed:=PROSE.fullmatch(last):
        if binds_prose(proposed['subject'],question):
            return typed(proposed['value']),'quantity_statement'
    return None,'unsupported_terminal_grammar'


def score(question,reference,record):
    if record['finish']!='eos':
        return None,'incomplete_generation'
    text=record.get('completion','')
    if not text.strip() or '<|' in text or plain_role(text):
        return None,'role_or_empty_completion'
    if reference.get('reference_trusted') is not True or not isinstance(reference.get('answer'),str):
        return None,'reference_witness_not_authenticated'
    expected=typed(reference['answer'])
    if expected is None or expected[0]=='refusal':
        return None,'reference_type_outside_independent_grammar'
    claimed,framing=strong_terminal(text,question)
    if claimed is None:
        return None,framing
    if claimed[0] in {'scalar','ordered_pair','percent'} and source_unsupported_case(question,text):
        return None,'concrete_unasked_hypothesis'
    if claimed[0]=='refusal':
        return (None,'capability_refusal_is_not_proof') if expected[0]=='none' else (0,'explicit_task_failure')
    if expected[0]!=claimed[0] and 'none' not in {expected[0],claimed[0]}:
        return None,'incompatible_answer_type'
    return int(expected==claimed),'equivalent_value' if expected==claimed else 'mathematically_different_value'


def main(args):
    certificate=args.source_certificate.read_bytes()
    if sha(certificate)!=args.source_certificate_sha256:
        raise ValueError('source-reference certification was changed')
    proof=json.loads(certificate)
    if proof.get('reference_file_sha256',proof.get('reference_sha256'))!=args.references_sha256:
        raise ValueError('source-reference certification does not bind the released reference bytes')
    raw=pinned_lines(args.raw,args.raw_sha256)
    packet=pinned_lines(args.question_packet,args.question_sha256)
    references=pinned_lines(args.references,args.references_sha256)
    question={row['id']:row for row in packet}
    refs={row['question_id']:row for row in references}
    if len(question)!=len(packet) or len(refs)!=len(references) or set(question)!=set(refs):
        raise ValueError('reference witness identifiers differ from independent question packet')
    seen=set()
    rows=[]
    for record in raw:
        qid=record['question_id']
        pair=qid,record['attempt']
        ref=refs[qid]
        posed=question[qid]
        qhash=sha(posed['question'].encode('utf-8'))
        if (pair in seen or qhash!=ref['question_sha256'] or qhash!=record['question_sha256']
                or posed.get('canonical_question_id',record['canonical_question_id'])!=record['canonical_question_id']):
            raise ValueError('raw sample identity differs from its pre-frozen question and reference')
        if (record['completion'] is not None and sha(record['completion'].encode('utf-8'))!=record['completion_sha256']
                or record['raw_completion'] is not None
                and sha(record['raw_completion'].encode('utf-8'))!=record['raw_completion_sha256']):
            raise ValueError('raw completion cannot be bound to its reported text and token ledger')
        seen.add(pair)
        reward,reason=score(posed['question'],ref,record)
        rows.append({'question_id':qid,'canonical_question_id':record['canonical_question_id'],
                     'attempt':record['attempt'],'completion_sha256':record['completion_sha256'],
                     'raw_completion_sha256':record['raw_completion_sha256'],'ledger_sha256':args.ledger_sha256,
                     'reference_sha256':sha(packed(ref)),'reward':reward,'reason':reason,
                     'label_method':'independent_deterministic_terminal_oracle','using_another_model':False})
    if seen!={(qid,attempt) for qid in question for attempt in range(1,args.group+1)}:
        raise ValueError('independent diagnostic contains a missing historical sampling attempt')
    body=b''.join(packed(row)+b'\n' for row in rows)
    with args.output.open('xb') as file:
        file.write(body)
    print(json.dumps({'status':'INDEPENDENT_DETERMINISTIC_LABELS_FROZEN','sha256':sha(body),
                      'labels':Counter(str(row['reward']) for row in rows),'rows':len(rows),'questions':len(question),
                      'ledger_sha256':args.ledger_sha256,'source_certificate_sha256':args.source_certificate_sha256,
                      'raw_sha256':args.raw_sha256,'reference_sha256':args.references_sha256,
                      'oracle_sha256':sha(Path(__file__).read_bytes()),'training_use':False},indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for option in ('raw','question-packet','references','source-certificate','output'):
        cli.add_argument('--'+option,type=Path,required=True)
    for option in ('raw','question','references','source-certificate','ledger'):
        cli.add_argument('--'+option+'-sha256',required=True)
    cli.add_argument('--group',type=int,required=True)
    main(cli.parse_args())
