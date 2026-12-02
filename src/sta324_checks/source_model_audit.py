"""Join independent question semantics to narrowly witnessed source outcomes."""

from __future__ import annotations

import re
from decimal import Decimal, localcontext
from fractions import Fraction

from . import question_models
from .verifiers import make_span


VERSION = 'sta324-source-model-audit-v1'
NUMBER = question_models.NUMBER
RESULT = rf'(?P<value>{NUMBER})'
REFERENCE_RULES = {
    'bond_coupon': rf'semiannual coupon payment is \${RESULT}\b',
    'area_conversion': rf'equivalent to {RESULT} square feet',
    'fraction_remainder': rf'Claire initially had P{RESULT}\b',
    'recipe_mixed_sum': r'(?P<whole>\d+) \\frac\{(?P<numerator>\d+)\}\{(?P<denominator>\d+)\}\\\) cups are needed in total',
    'catch_up': rf'catches up to train A in {RESULT} hours',
    'candy_mixture': rf'(?P<a>{NUMBER}) pounds of the first type and (?P<b>{NUMBER}) pounds of the second type are needed',
    'electrical_energy': rf'correct answer is \*\*[A-Z]\. {RESULT} kWh',
    'kinetic_energy': rf'average speed of the object is approximately [^\d\n]*{RESULT}[^\n]*m/s',
    'annuity_due': rf'number of months required\s*:\s*{RESULT} months',
    'heron_land_price': rf'value of the parcel of land is approximately \${RESULT}\b',
    'ladder_height': rf'ladder reaches {RESULT} feet up the wall',
    'play_duration': rf'third act was {RESULT} minutes long',
    'equal_sale_net': rf'(?:resulting in a |she made a |she incurred a )(?P<sign>loss|profit) of \${RESULT}\b',
    'dancers': rf'Thus,\s*\\\(\s*N\s*=\s*{RESULT}\s*\\\)',
    'paper_wall_height': rf'(?P<option>[A-E])\. {RESULT}\s*m(?:\*\*|\b)',
    'nested_bus_legs': rf'total number of legs in the bus is {RESULT}\b',
    'school_ratio': rf'^(?:(?:the )?correct answer is\s*:\s*)?{RESULT} boys\.?\s*$',
    'half_then_joint_work': rf'total time taken is {RESULT} days',
    'exam_weighted_score': rf'Joseph needs a minimum score of {RESULT} on the final exam',
    'milk_jugs': rf'\(a\) (?P<a>{NUMBER}) ml, \(b\) (?P<b>{NUMBER}) ml',
    'hatch_complement': rf'^{RESULT} eggs did not hatch\b',
    'song_budget': rf'round down to {RESULT} songs',
    'money_remaining': rf'has \${RESULT} left',
    'candy_count': rf'^Tom has {RESULT} candies\b',
}
SEPARATOR = re.compile(r'^\s*(?:-{3,}|_{3,})\s*$', re.M)
TRAILER = re.compile(r'^\s*(?:These worksheets are designed|Recommended Videos|Comments\s*:|Related Topics)', re.I | re.M)
AUTHOR_DATELINE = re.compile(r'^[^\n,]+,\s*(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),[^\n]*\n+', re.I)
VERIFICATION_POSTSCRIPT = re.compile(r'^\s*(?:\*\*)?Verification:(?:\*\*)?\s*$', re.I | re.M)
STANDALONE_CONCLUSION = re.compile(r'(?m)^\s*(?:Thus|Therefore),[^\n]*$')


def unit_price_reference(part, question):
    product = re.match(r'^([A-Za-z][A-Za-z -]{1,60}) classes cost ', question, re.I)
    if product:
        name = re.escape(product[1])
        pattern = rf'\b(?:the )?fee for one (?:session|{name} class) is \${RESULT}(?![\d,]|\.\d)'
    elif re.search(r'what is the cost per ounce of [A-Za-z][A-Za-z -]{1,48}\?\Z', question, re.I):
        pattern = rf'(?<![\d.,-])\$?{RESULT}\s*(?:\\\)\s*)?per ounce\b'
    else:
        return []
    return [(m.start(), m.end(), str(Fraction(m['value'].replace(',', '')))) for m in re.finditer(pattern, part, re.I)]


def reference(family, part, question):
    if family == 'equal_quantity_unit_price':
        return unit_price_reference(part, question)
    pattern = REFERENCE_RULES.get(family)
    if pattern is None:
        return []
    references = []
    for match in re.finditer(pattern, part, re.I | re.M):
        values = match.groupdict()
        if 'option' in values:
            option = re.escape(values['option'])
            number = re.escape(values['value'])
            if re.search(rf'^\s*-\s*{option}\. {number}\s*m\s*$', question, re.I | re.M) is None:
                continue
        if 'a' in values:
            normalized = ','.join(str(Fraction(values[name].replace(',', ''))) for name in ('a', 'b'))
        elif 'whole' in values:
            normalized = str(Fraction(values['whole']) + Fraction(int(values['numerator']), int(values['denominator'])))
        else:
            normalized = str(Fraction(values['value'].replace(',', '')))
            if values.get('sign') == 'loss':
                normalized = str(-Fraction(normalized))
        references.append((match.start(), match.end(), normalized))
    return references


def typed_target(model):
    value = model['computed']
    return ','.join(value) if isinstance(value, list) else value


def tolerance_for(family):
    return {'heron_land_price': '1/200', 'kinetic_energy': '1/20'}.get(family, '0')


def agrees(expected, supplied, tolerance):
    ea, sa = expected.split(','), supplied.split(',')
    if len(ea)!=len(sa):
        return False
    return all(abs(Fraction(x)-Fraction(y)) <= Fraction(tolerance) for x,y in zip(ea,sa))


def candidate_solution(source, spans):
    """Clip at explicit web or section delimiters, with internal rules retained when needed."""
    selected = []
    for part in spans:
        left, right = part['start'], part['end']
        text = source[left:right]
        trailer = TRAILER.search(text)
        if trailer:
            right = left+trailer.start()
        trimmed = source[left:right].strip()
        if trimmed:
            actual_left = source.index(trimmed, left, right)
            selected.append(make_span(source, actual_left, actual_left+len(trimmed)))
    return selected


def select_reference(source, projection, model):
    family, question = model['family'], projection['question']
    solutions = candidate_solution(source, projection['solution_spans'])
    proof_only = []
    for part in solutions:
        # A credited reference in the first coherent section stops the worked block
        # before later unrelated questions. An internal horizontal line is allowed
        # when this section has no credited reference, as in a multi-step worked proof.
        separators = list(SEPARATOR.finditer(part['text']))
        right = len(part['text'])
        parts = [*separators, None]
        for separator in parts:
            cutoff = separator.start() if separator else len(part['text'])
            if reference(family, part['text'][:cutoff], question):
                right = cutoff
                break
        clipped = part['text'][:right].rstrip()
        if clipped:
            proof_only.append(make_span(source,part['start'],part['start']+len(clipped)))
    external = projection['answer_spans']+projection['answer_section_spans']+projection['inline_answer_spans']
    proof_end = max((span['end'] for span in proof_only), default=None)
    initial_end = max((span['end'] for span in solutions), default=None)
    filtered = [s for s in external if not (proof_end is not None and proof_end <= s['start'] < initial_end)]
    targets = {}
    for part in [*filtered,*proof_only]:
        for a,b,norm in reference(family, part['text'],question):
            span = make_span(source,part['start']+a,part['start']+b)
            targets[(span['start'],span['end'])] = (norm,span)
    results = sorted(targets.values(),key=lambda entry:entry[1]['start'])
    normalized = {item[0] for item in results}
    if len(normalized)!=1:
        return {'status': 'CONFLICTING_SAME_SOURCE_TARGETS' if len(normalized)>1 else 'NO_SAME_TARGET_SOURCE_VALUE',
                'matches': [item[1] for item in results], 'observed_source_values': sorted(normalized),
                'solution_spans': proof_only}
    value, span = results[0]
    return {'status': 'BOUND_EXPLICIT_SOURCE_TARGET', 'normalized_value':value, 'answer_span':span,
            'matches':[item[1] for item in results], 'solution_spans':proof_only,
            'normalization_rule':family, 'normalization_version': VERSION,
            'legacy_answer_anchor_outside_worked_block': bool(len(external) > len(filtered))}


def compact_math(text):
    text = text.replace('×', '*').replace('−', '-').replace(r'\times','*').replace(r'\cdot','*')
    text = re.sub(r'\\text\{([^{}]*)\}',r'\1',text)
    text = re.sub(r'(?<=\d),(?=\d{3}\b)','',text)
    text = re.sub(r'\b(\d+\.\d+)\b',lambda m: m[1].rstrip('0').rstrip('.'),text)
    old = None
    while old != text:
        old = text
        text = re.sub(r'\\(?:dfrac|tfrac|frac)\{([^{}]*)\}\{([^{}]*)\}',r'(\1/\2)',text)
    text = re.sub(r'\\(?:left|right)|\\[,!; ]','',text)
    return ''.join(text.lower().split())


def small_english(value):
    return canonical_decimal(value).lower()


def canonical_decimal(value):
    fraction = Fraction(value)
    if fraction.denominator == 1:
        return str(fraction.numerator)
    d = fraction.denominator
    for prime in (2,5):
        while d%prime==0:
            d//=prime
    if d != 1:
        return str(fraction)
    with localcontext() as context:
        context.prec = 30
        return format(Decimal(fraction.numerator)/Decimal(fraction.denominator),'f')


def proof_requirements(model):
    """A bounded certificate of necessary source relationships and recalculated values."""
    family,c = model['family'],model['computed']
    p = {k:canonical_decimal(v) for k,v in model['parameters'].items()}
    i = model['intermediates']
    if family=='bond_coupon':
        rate = canonical_decimal(Fraction(p['annual_percent'])/100)
        return [f"({p['face']}*{rate}/2)", f"({i['annual_coupon']}/2)={c}"]
    if family=='area_conversion':
        return [f"{p['acres']}*{p['factor']}={c}"]
    if family=='recipe_mixed_sum':
        a,b = i['flour'],i['sugar']
        return [f"{p['whole_a']}({p['num_a']}/{p['den_a']})=({a})", f"{p['whole_b']}({p['num_b']}/{p['den_b']})=({b})", f"({a})+({b})=", f"=({c})"]
    if family=='catch_up':
        distance = str(Fraction(c)*Fraction(p['fast']))
        return ['be the distance traveled by both trains', f"(d/{p['slow']})-(d/{p['fast']})={p['delay']}", f"d={distance}", f"({distance}/{p['fast']})={c}"]
    if family=='candy_mixture':
        return [f"x+y={p['mass']}", f"{p['price_a']}x+{p['price_b']}y={p['price_mix']}*{p['mass']}", f"y={p['mass']}-x", f"x={c[0]}", f"y={c[1]}"]
    if family=='electrical_energy':
        return [f"{p['watts']}w={small_english(i['kilowatts'])}kw", f"{p['days']}days*24hours/day={i['hours']}hours", f"{small_english(i['kilowatts'])}kw*{i['hours']}hours={small_english(c)}kwh"]
    if family=='ladder_height':
        return [f"{p['base']}^2+b^2={p['hypotenuse']}^2",f"b^2={i['height_squared']}",f"b={c}"]
    if family=='play_duration':
        return [f"first act is \\( x - {p['gap']}", f"(x-{p['gap']})+2(x-{p['gap']})+x", f"/3)={p['mean']}", f"x={c}"]
    if family=='dancers':
        return [f"n<{p['limit']}", "is divisible by 5", r"n\equiv2\pmod{3}", r"n\equiv3\pmod{4}", f"n={c}"]
    if family=='nested_bus_legs':
        big,small = i['big_cats'],i['small_cats']
        return [f"{p['girls']}*2={i['girl_legs']}", f"{Fraction(p['girls'])*Fraction(p['bags'])}*{p['big']}={big}",
                f"{big}*{p['small']}={small}", f"{big}*4={4*Fraction(big)}", f"{small}*4={4*Fraction(small)}", f"={c}"]
    if family=='half_then_joint_work':
        first = 2*Fraction(p['a'])
        joint = (Fraction(i['rate_a'])+Fraction(i['rate_b']))/2
        return [f"(t/{first})", f"({joint.numerator}t/{joint.denominator})", f"(t/{first})+({joint.numerator}t/{joint.denominator})=1", f"={c}days"]
    if family=='exam_weighted_score':
        weights = [small_english(Fraction(p[k])/100) for k in ('hw_weight','quiz_weight','test_weight','exam_weight')]
        return [f"{weights[0]}*{p['hw_value']}+{weights[1]}*{p['quiz_value']}+{weights[2]}*{p['test_value']}+{weights[3]}*x={p['goal']}", f"x={c}"]
    if family=='milk_jugs':
        return [f"x+(x+{p['gap']})+3(x+{p['gap']})={i['total_ml']}",f"x={c[1]}",f"3*{i['jug_a']}={c[0]}"]
    if family=='hatch_complement':
        return [f"{p['total']}-{p['hatched']}={c}"]
    if family=='song_budget':
        ratio = canonical_decimal(Fraction(p['budget'])/Fraction(p['price']))
        return [f"get {ratio} songs",f"round down to {c} songs"]
    if family=='money_remaining':
        return [f"{p['book']}+{p['snack']}={small_english(i['spent'])}", f"{p['budget']}-{small_english(i['spent'])}={small_english(c)}"]
    if family=='candy_count':
        return [f"{p['start']}+{p['added']}={c}"]
    return []


def check_proof(model, text):
    family = model['family']
    normalized = compact_math(text)
    if family == 'equal_quantity_unit_price':
        parameters = model['parameters']
        needed = f"{canonical_decimal(parameters['total'])}/{canonical_decimal(parameters['units'])}={canonical_decimal(model['computed'])}"
        remainders = [str(Fraction(m[1].replace(',', ''))) for m in re.finditer(
            rf'\bremainder\s*(?:=|is|:)\s*\$?(-?{NUMBER})', text, re.I)]
        if any(Fraction(remainder) != 0 for remainder in remainders):
            return {'status': 'SOURCE_COT_UNSUPPORTED',
                    'reason': 'Claimed nonzero remainder contradicts the exact reconstructed total.',
                    'counterexample': {'reported_remainders': remainders, 'correct_remainder': '0',
                                       'exact_reconstructed_total': model['intermediates']['reconstructed_total']}}
        divided = normalized.replace(r'\div', '/').replace('÷', '/').replace('$', '')
        if re.search(rf'(?<![\w./-]){re.escape(needed)}(?![\w./])', divided):
            return {'status': 'SOURCE_COT_SUPPORTED_BOUNDED', 'required_relationship_witnesses': [needed],
                    'coverage': 'Exact total divided by its measured quantity with a matching same-unit source reference.'}
        return {'status': 'SOURCE_COT_UNSUPPORTED', 'reason': 'Source lacks the exact total/quantity/result equation.',
                'required_relationship_witnesses': [needed], 'missing': [needed]}
    if family=='equal_sale_net' and r'(5/6)*(5/4)' in normalized:
        return {'status':'SOURCE_COT_UNSUPPORTED',
                'reason':'The source multiplies the two purchase-price factors. Combining two equally priced sales requires the mean of the factors. They happen to coincide for exactly opposite equal percentage changes; that equivalence is absent from the source steps.',
                'witness':'At equal sale prices but profit p=20% and loss q=10%, 1/(1+p)×1/(1−q)=25/27 while their average is 35/36.'}
    if family=='paper_wall_height' and ('(l+b)/2' in normalized or 'semi-perimeterofthefloor=\\((l+b/2)' in normalized):
        return {'status':'SOURCE_COT_UNSUPPORTED', 'reason':'Source calls (length+breadth)/2 the semi-perimeter; it is length+breadth.'}
    if family=='school_ratio' and '4x=54' in normalized:
        return {'status':'SOURCE_COT_UNSUPPORTED', 'reason':'Source first substitutes the final number of girls into the initial ratio and later revises the model; the mixed proof is kept outside this dataset.'}
    required = proof_requirements(model)
    missing = [check for check in required if compact_math(check) not in normalized]
    if not required or missing:
        return {'status':'SOURCE_COT_UNSUPPORTED','reason':'Required independent model relationship not reproduced in the source proof text',
                'required_relationship_witnesses':required,'missing':missing}
    witnesses = []
    paragraphs = list(re.finditer(r'\S[\s\S]*?(?=\n[ \t]*\n|\Z)',text))
    for relation in required:
        matched = next((p for p in paragraphs if compact_math(relation) in compact_math(p[0])),None)
        if matched:
            witnesses.append({'relationship':relation,'projection_start':matched.start(),'projection_end':matched.end(),
                              'projection_sha256':make_span(text,*matched.span())['sha256']})
        else:
            return {'status':'SOURCE_COT_UNSUPPORTED','reason':'No single source paragraph witnesses a required relationship',
                    'missing':[relation]}
    return {'status':'SOURCE_COT_SUPPORTED_BOUNDED','required_relationship_witnesses':required,'witnesses':witnesses,
            'coverage':'Recomputed quantities and necessary steps aligned to source paragraphs within bounded model families'}


def project_compact_proof(source, spans, model):
    """Keep exact source reasoning and remove audited datelines and redundant tails."""
    projected, edits = [],[]
    for part in spans:
        text, base = part['text'],part['start']
        start, end = 0,len(text)
        if dateline := AUTHOR_DATELINE.match(text):
            start = dateline.end()
            edits.append({'kind':'remove_attribution_dateline','span':make_span(source,base,base+start)})
        cut = VERIFICATION_POSTSCRIPT.search(text,start)
        if not cut:
            conclusions = list(STANDALONE_CONCLUSION.finditer(text,start))
            cut = conclusions[-1] if conclusions and not text[conclusions[-1].end():].strip() else None
        if cut and all(compact_math(test) in compact_math(text[start:cut.start()]) for test in proof_requirements(model)):
            end = cut.start()
            edits.append({'kind':'remove_redundant_conclusion_or_postscript','span':make_span(source,base+end,part['end'])})
        kept = text[start:end].strip()
        if kept:
            left = text.index(kept,start,end)
            projected.append(make_span(source,base+left,base+left+len(kept)))
    return projected,edits


def project_binding(source, question_spans, relative):
    position = 0
    projected = []
    for source_span in question_spans:
        length = source_span['end']-source_span['start']
        left, right = max(position,relative['start']),min(position+length,relative['end'])
        if right>left:
            mapped_left = source_span['start']+left-position
            mapped_right = source_span['start']+right-position
            projected.append(make_span(source,mapped_left,mapped_right))
        position += length+2
    if '\n\n'.join(span['text'] for span in projected) != relative['text']:
        raise ValueError('Question-only field cannot be replayed as source intervals')
    return projected


def math_bindings(source, question_spans, model):
    return {
        'quantities':{name:project_binding(source,question_spans,part) for name,part in model['parameter_spans'].items()},
        'constraints':project_binding(source,question_spans,model['constraint_span']),
        'target':project_binding(source,question_spans,model['target_span']),
    }


def replay_typed(spec, source, question_spans, base):
    """Re-derive semantics and reference independently of stored result fields."""
    question = '\n\n'.join(source[span['start']:span['end']] for span in question_spans)
    independent = question_models.model(question)
    restricted = {**base, 'checker':VERSION, 'support_scope':'exact bounded source-mapped relation templates'}
    if independent.get('status')!='MODELED' or independent != spec.get('question_model'):
        return {**restricted,'decision':'BINDING_REJECT','reason':'QUESTION_MODEL_REPLAY_DIFFERS'}
    if spec.get('math_bindings') != math_bindings(source,question_spans,independent):
        return {**restricted,'decision':'BINDING_REJECT','reason':'QUESTION_PARAMETER_CONDITION_OR_TARGET_SPAN_DIFFERS'}
    spans = spec.get('source_reference_spans',[])
    values = set()
    for bound in spans:
        normalized = make_span(source,bound['start'],bound['end'])
        if bound != normalized:
            return {**restricted,'decision':'BINDING_REJECT','reason':'SOURCE_TARGET_SPAN_DIFFERS'}
        matches = reference(independent['family'],normalized['text'],question)
        if not matches or any(a!=0 or b!=len(normalized['text']) for a,b,_ in matches):
            return {**restricted,'decision':'BINDING_REJECT','reason':'SOURCE_TARGET_NORMALIZATION_DIFFERS'}
        values.update(value for _,_,value in matches)
    value = spec.get('source_reference_value')
    if not values or values != {value} or spec.get('absolute_tolerance') != tolerance_for(independent['family']):
        return {**restricted,'decision':'BINDING_REJECT','reason':'SOURCE_TARGET_OR_TOLERANCE_DIFFERS'}
    result = typed_target(independent)
    matches = agrees(result,value,spec['absolute_tolerance'])
    steps = independent['intermediates']
    return {**restricted,'decision':'AUTO_VERIFIED' if matches else 'SOURCE_ERROR_REJECT',
            'source_value_matches':matches,'computed_value':result,'details':steps,
            'accepted_conventions':independent['conventions'],
            'counterexample':None if matches else {'source_value':value,'computed_value':result,'recalculated_intermediates':steps}}
