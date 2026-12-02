"""Bounded math models for a fresh process which accepts only question text."""

from __future__ import annotations

import json
import re
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb, isqrt


VERSION = "sta324-question-only-v1"
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
MODELS = (
    ("bond_coupon", rf"(?P<target>determine (?:the )?coupon payments).*?\$(?P<face>{NUMBER}) bond with an? (?P<annual_percent>{NUMBER})% coupon rate, paid semiannually", "currency per half-year"),
    ("area_conversion", rf"one acre is defined as (?P<factor>{NUMBER}) square feet\.[\s\S]*?(?P<target>convert (?P<acres>{NUMBER}) acres to square feet)", "square feet"),
    ("fraction_remainder", rf"spent [^\n]{{0,15}}?\\frac\{{(?P<numerator>\d+)\}}\{{(?P<denominator>\d+)\}}[^\n]{{0,10}}? of her money and found she had [P$₹](?P<remaining>{NUMBER}) left\. (?P<target>how much money did she have at first)\?", "source currency"),
    ("recipe_mixed_sum", rf"recipe calls for .{{0,4}}?(?P<whole_a>\d+) \\frac\{{(?P<num_a>\d+)\}}\{{(?P<den_a>\d+)\}}.{{0,4}}? cups of flour and .{{0,4}}?(?P<whole_b>\d+) \\frac\{{(?P<num_b>\d+)\}}\{{(?P<den_b>\d+)\}}.{{0,4}}? cups of sugar\. (?P<target>how much flour and sugar are needed in total)\?", "cups"),
    ("catch_up", rf"train A leaves a station traveling at (?P<slow>{NUMBER}) km/h\. (?P<delay>\d+|one|two|three|four|five) hours? later, train B leaves the same direction at (?P<fast>{NUMBER}) km/h\. (?P<target>how long does it take train B to catch up to train A)\?", "hours after train B leaves"),
    ("equal_stamps", rf"bought only \$(?P<unit_a>{NUMBER}) stamps and \$(?P<unit_b>{NUMBER}) stamps\. (?P<target>how many \$(?P<target_unit>{NUMBER}) stamps did she buy)\?\s*1\. she bought \$(?P<total>{NUMBER}) worth of stamps\.\s*2\. she bought an equal number of \$(?P<equal_a>{NUMBER}) stamps and \$(?P<equal_b>{NUMBER}) stamps\.", "stamps at the requested price"),
    ("candy_mixture", rf"one type of candy costs (?P<price_a>{NUMBER}) cents a pound while a second type costs (?P<price_b>{NUMBER}) cents a pound\. (?P<target>how many pounds of each type) must be combined to produce (?P<mass>{NUMBER}) pounds of a mixture worth (?P<price_mix>{NUMBER}) cents a pound\?", "ordered pounds of first and second candy"),
    ("electrical_energy", rf"appliance uses (?P<watts>{NUMBER}) W\. If it is allowed to run continuously for (?P<days>{NUMBER}) days, (?P<target>how many kilowatt-hours of energy does it consume)\?", "kWh"),
    ("kinetic_energy", rf"mass of \$(?P<mass>{NUMBER}) [^$]+\$\. The object's kinetic energy uniformly changes from \$(?P<first_kj>{NUMBER}) [^$]+\$ to \$(?P<last_kj>{NUMBER}) [^$]+\$ over \$t \\in \[0, (?P<seconds>{NUMBER}) [^$]+\$\. (?P<target>what is the average speed of the object)\?", "m/s"),
    ("annuity_due", rf"deposits ₹(?P<deposit>{NUMBER}) at the beginning of each month in an account that pays an interest of (?P<annual_percent>{NUMBER})% per annum compounded monthly, (?P<target>how many months will be required for the deposit to amount to at least ₹(?P<balance>{NUMBER}))\?", "months at end of month"),
    ("heron_land_price", rf"triangular parcel of land has sides of lengths (?P<a>{NUMBER}) feet, (?P<b>{NUMBER}) feet, and (?P<c>{NUMBER}) feet\. If land is valued at \$(?P<price>{NUMBER}) per acre \(1 acre is (?P<factor>{NUMBER}) square feet\), (?P<target>what is the value of the parcel of land)\?", "currency"),
    ("ladder_height", rf"ladder leaning against a wall, forming a right triangle with the ground\. If the ladder is (?P<hypotenuse>{NUMBER}) feet long and the base of the ladder is (?P<base>{NUMBER}) feet away from the wall, (?P<target>how high up the wall does the ladder reach)\?", "feet"),
    ("play_duration", rf"first act was (?P<gap>{NUMBER}) minutes shorter than the third act and half as long as the second act\. If the average \(arithmetic mean\) length of the 3 acts was (?P<mean>{NUMBER}) minutes, (?P<target>how many minutes long was the third act)\?", "minutes"),
    ("equal_sale_net", rf"sold each lamp for \$(?P<sale>{NUMBER})\. On one of the lamps, she made a (?P<profit>{NUMBER})% profit, and on the other, she incurred a (?P<loss>{NUMBER})% loss\. (?P<target>did she make or lose money on the whole deal\? by how much)\?", "signed net currency, loss negative"),
    ("dancers", r"there are (?P<limit>\d+) fifth graders in the school, but not all danced\. When the dancers rehearsed in rows of 2, one dancer was left to dance alone\. When in rows of 3, two dancers were left\. When in rows of 4, three were left\. When in rows of 5, every dancer was in a row\. (?P<target>how many dancers were there)\?", "people"),
    ("paper_wall_height", rf"height of a room is (?P<pct>{NUMBER})% of its semi-perimeter\. It costs Rs\. (?P<cost>{NUMBER}) to paper the walls of the room with a paper (?P<width_cm>{NUMBER})cm wide at Rs\.(?P<price>{NUMBER})/m allowing an area of (?P<uncovered>{NUMBER}) square meters for doors and windows\. (?P<target>what is the height of the room)\?", "metres"),
    ("nested_bus_legs", r"there are (?P<girls>\d+) girls on a bus with NO DRIVER\. Each girl has (?P<bags>\d+) backpacks\. In each backpack, there are (?P<big>\d+) big cats\. For every big cat, there are (?P<small>\d+) little cats\.[\s\S]*?(?P<target>how many total legs are there in the bus)\?", "legs"),
    ("school_ratio", r"initially, the ratio of the number of boys to the number of girls in school A was [^\n]*?\\frac\{(?P<boys_first>\d+)\}\{(?P<girls_first>\d+)\}[^\n]*\.\s*after (?P<joined>\d+) students joined school A, the ratio of the number of boys to girls became [^\n]*?\\frac\{(?P<boys_end>\d+)\}\{(?P<girls_end>\d+)\}[^\n]*\.\s*in the end, there were (?P<girls>\d+) girls in the school\.\s*(?P<target>how many boys were there in school A at first)\?", "boys"),
    ("half_then_joint_work", r"A and B can complete a piece of work in (?P<a>\d+) days and (?P<b>\d+) days respectively\. A starts the work and does it for the first half of the time, then A and B together do the remaining work to complete it in the rest half of the time\. (?P<target>what is the total time taken to complete the work in such a manner)\?", "days"),
    ("exam_weighted_score", r"(?P<target>calculate the minimum score he needs on the final exam to achieve an overall average of (?P<goal>\d+))\.\s*\| Component \|[^\n]+\n[^\n]+\n\| Homework\s*\| (?P<hw_weight>\d+)%\s*\| (?P<hw_value>\d+)\s*\|\s*\| Quizzes\s*\| (?P<quiz_weight>\d+)%\s*\| (?P<quiz_value>\d+)\s*\|\s*\| Tests\s*\| (?P<test_weight>\d+)%\s*\| (?P<test_value>\d+)\s*\|\s*\| Final Exam\s*\| (?P<exam_weight>\d+)%\s*\| \?\s*\|", "grade points out of 100"),
    ("milk_jugs", rf"jug A contains (?P<gap>{NUMBER}) ml more milk than jug B\. Jug C has three times the quantity of milk in jug A\. The total quantity of milk in all three jugs is (?P<total>{NUMBER}) litres\.\s*(?P<target>\(a\) how much milk does jug C have\?\s*\(b\) find the quantity of milk in jug B)\.", "ordered ml in jug C then B"),
    ("hatch_complement", r"lays (?P<total>\d+) eggs and (?P<hatched>\d+) hatch, (?P<target>how many eggs did not hatch)\?", "eggs"),
    ("song_budget", rf"it costs \$(?P<price>{NUMBER}) to download a song\. You have \$(?P<budget>{NUMBER})\. (?P<target>how many songs can you download)\?", "songs"),
    ("money_remaining", rf"has \$(?P<budget>{NUMBER})\. She buys a book for \$(?P<book>{NUMBER}) and a snack for \$(?P<snack>{NUMBER})\. (?P<target>how much money does she have left)\?", "currency"),
    ("candy_count", r"has (?P<start>\d+) candies\. He receives (?P<added>\d+) more candies from his teacher\. (?P<target>how many candies does .+? have now)\?", "candies"),
    ("equal_quantity_unit_price", rf"\A[A-Za-z][A-Za-z -]{{1,60}} classes cost \$(?P<total>{NUMBER}) for (?P<units>\d+) sessions\. (?P<target>what is the fee for one session)\?\Z", "dollars per session"),
    ("equal_quantity_unit_price", rf"\AA package of ([A-Za-z][A-Za-z -]{{1,48}}) weighing (?P<units>{NUMBER}) ounces costs \$(?P<total>{NUMBER})\. (?P<target>what is the cost per ounce of \1)\?\Z", "dollars per ounce"),
)


UNRESOLVED = (
    (r"pints are in a quarter", "AMBIGUOUS_UNIT_QUARTER", "A quarter of a gallon means 2 US liquid pints; a quarter of a quart means 1/2 pint."),
    (r"share the same birthday", "UNSTATED_BIRTHDAY_DISTRIBUTION_AND_INDEPENDENCE", "A point-mass birthday distribution gives threshold 2; 365 equally likely independent days give threshold 23."),
    (r"probability that .*?a > b > c", "UNSTATED_RANDOM_INTEGER_DISTRIBUTION", "A point mass on 210 gives probability 1, while a point mass on 123 gives 0."),
    (r"two containers of Brand A yogurt for every one container of Brand B or Brand C", "AMBIGUOUS_RATIO_AND_INTEGER_CONSTRAINT", "Interpreting the ratio against each brand gives (50,25,25); interpreting it against the combined B+C gives A=200/3 and no integer solution."),
    (r"flyers cost between \$0\.50 and \$0\.70", "AMBIGUOUS_ENDPOINT", "Both 168×$0.60 and 144×$0.70 equal $100.80; a strict endpoint excludes the second solution."),
    (r"hits a target [\d.]+% of the time", "EXPECTED_VS_GUARANTEED_HITS", "A fixed success rate alone does not ensure a fixed number of successes within finitely many trials."),
    (r"room temperature", "ROOM_TEMPERATURE_AND_SPEED_STATISTIC_UNDEFINED", "Mean, most-probable, and root-mean-square speeds differ at the same temperature; changing the temperature changes every value."),
    (r"probable for the electric field to be zero", "PROBABLE_NOT_A_DEFINED_SAMPLING_MODEL", "A nonzero constant potential yields a zero field, whereas a potential with nonzero gradient yields a nonzero field."),
    (r"How do I calculate this type of loan", "MISSING_LOAN_TERM_OR_TARGET", "Changing the repayment horizon changes the required installments even at the same principal and rate."),
    (r"find the tension in the chord", "MISSING_SUPPORT_GEOMETRY", "A single vertical support and a pair of symmetric tilted supports give different tension forces."),
    (r"next number in the pattern", "FINITE_PREFIX_DOES_NOT_FIX_A_SEQUENCE", "The listed terms fit both an arithmetic sequence and a polynomial with an added term vanishing at all listed indexes."),
)


CONVENTIONS = {
    "nested_bus_legs": ("ordinary_leg_counts_and_distinct_nested_objects",),
    "half_then_joint_work": ("constant_additive_agent_rates",),
}


def canonical(value):
    return format(value, "f") if isinstance(value, Decimal) else str(value)


def power_root(value):
    n, d = isqrt(value.numerator), isqrt(value.denominator)
    if n*n == value.numerator and d*d == value.denominator:
        return Fraction(n, d)
    return (Decimal(value.numerator)/Decimal(value.denominator)).sqrt()


def compute_model(family, parameters):
    """Return typed result and independently calculated intermediates."""
    p = {key: Fraction(value) for key, value in parameters.items()}
    with localcontext() as context:
        context.prec = 50
        return _compute(family, p)


def _compute(family, p):
    if family == "bond_coupon":
        annual = p['face'] * p['annual_percent'] / 100
        return annual / 2, {"annual_coupon": annual, "payments_per_year": 2}
    if family == "area_conversion":
        return p['acres'] * p['factor'], {}
    if family == "fraction_remainder":
        unspent = 1 - p['numerator'] / p['denominator']
        if not 0 < unspent <= 1:
            raise ValueError("Unspent fraction is not in (0, 1]")
        return p['remaining'] / unspent, {"unspent_fraction": unspent}
    if family == "recipe_mixed_sum":
        flour = p['whole_a'] + p['num_a'] / p['den_a']
        sugar = p['whole_b'] + p['num_b'] / p['den_b']
        return flour+sugar, {"flour": flour, "sugar": sugar}
    if family == "catch_up":
        difference = p['fast'] - p['slow']
        if difference <= 0 or p['delay'] <= 0:
            raise ValueError("No positive catch-up time")
        head_start = p['slow'] * p['delay']
        return head_start/difference, {"head_start_km": head_start, "relative_speed_kmh": difference}
    if family == "equal_stamps":
        if {p['unit_a'], p['unit_b']} != {p['equal_a'], p['equal_b']} or p['target_unit'] not in {p['unit_a'], p['unit_b']}:
            raise ValueError("Requested or equal-count stamp units disagree")
        count = p['total']/(p['unit_a']+p['unit_b'])
        if count.denominator != 1:
            raise ValueError("Fractional number of stamps")
        return count, {"one_of_each_total": p['unit_a']+p['unit_b']}
    if family == "candy_mixture":
        a = p['mass']*(p['price_b']-p['price_mix'])/(p['price_b']-p['price_a'])
        if not 0 <= a <= p['mass']:
            raise ValueError("Mixture lies outside the input price interval")
        return (a, p['mass']-a), {"total_value_cents": p['mass']*p['price_mix']}
    if family == "electrical_energy":
        return p['watts']/1000*p['days']*24, {"hours": p['days']*24, "kilowatts": p['watts']/1000}
    if family == "kinetic_energy":
        u, v = (2000*p[key]/p['mass'] for key in ('first_kj','last_kj'))
        if u <= 0 or v <= 0 or p['mass'] <= 0 or p['seconds'] <= 0:
            raise ValueError("Nonpositive physical inputs")
        root_u, root_v = power_root(u), power_root(v)
        dec = lambda x: Decimal(x.numerator)/Decimal(x.denominator) if isinstance(x,Fraction) else x
        mean = root_u if u == v else 2*(dec(u)*dec(root_u)-dec(v)*dec(root_v))/(3*dec(u-v))
        return mean, {"start_speed": root_u, "end_speed": root_v, "arithmetic_endpoint_mean_not_applicable": (dec(root_u)+dec(root_v))/2}
    if family == "annuity_due":
        growth = 1 + p['annual_percent']/1200
        if p['deposit'] <= 0 or p['balance'] <= 0 or growth < 1:
            raise ValueError("Unsupported annuity inputs")
        balance = Fraction()
        for month in range(1, 241):
            prior, balance = balance, (balance+p['deposit'])*growth
            if balance >= p['balance']:
                return month, {"previous_end": prior, "qualifying_end": balance}
        raise ValueError("Threshold exceeds bounded annuity horizon")
    if family == "heron_land_price":
        s = (p['a']+p['b']+p['c'])/2
        deltas = [s-p[side] for side in ('a','b','c')]
        if min(deltas) <= 0:
            raise ValueError("Triangle inequality failed")
        radicand = s*deltas[0]*deltas[1]*deltas[2]
        area = power_root(radicand)
        rate = p['price']/p['factor']
        price = area*rate if isinstance(area,Fraction) else area*Decimal(rate.numerator)/Decimal(rate.denominator)
        return price, {"semi_perimeter": s, "area": area, "heron_radicand": radicand}
    if family == "ladder_height":
        if not 0 < p['base'] < p['hypotenuse']:
            raise ValueError("Invalid right-triangle sides")
        return power_root(p['hypotenuse']**2-p['base']**2), {"height_squared": p['hypotenuse']**2-p['base']**2}
    if family == "play_duration":
        first = (3*p['mean']-p['gap'])/4
        if first <= 0:
            raise ValueError("Nonpositive act length")
        return first+p['gap'], {"first_act": first, "second_act": 2*first, "total_minutes": 3*p['mean']}
    if family == "equal_sale_net":
        first = p['sale']/(1+p['profit']/100)
        second = p['sale']/(1-p['loss']/100)
        if min(first,second) <= 0:
            raise ValueError("Nonpositive lamp cost")
        return 2*p['sale']-first-second, {"first_cost": first, "second_cost": second, "total_cost": first+second}
    if family == "dancers":
        if not 1 < p['limit'] <= 10000:
            raise ValueError("Population outside supported interval")
        possible = [n for n in range(1,int(p['limit'])) if n%2==1 and n%3==2 and n%4==3 and n%5==0]
        if len(possible) != 1:
            raise ValueError("Dancer count not uniquely determined")
        return possible[0], {"residues": "1 mod 2; 2 mod 3; 3 mod 4; 0 mod 5"}
    if family == "paper_wall_height":
        papered = p['cost']/p['price']*p['width_cm']/100
        height_square = (papered+p['uncovered'])*p['pct']/200
        return power_root(height_square), {"papered_area_m2": papered, "gross_wall_area_m2": papered+p['uncovered'], "height_squared": height_square}
    if family == "nested_bus_legs":
        big = p['girls']*p['bags']*p['big']
        small = big*p['small']
        return 2*p['girls']+4*(big+small), {"big_cats": big, "small_cats": small, "girl_legs": 2*p['girls']}
    if family == "school_ratio":
        final_boys = p['girls']*p['boys_end']/p['girls_end']
        first_total = final_boys+p['girls']-p['joined']
        first_boys = first_total*p['boys_first']/(p['boys_first']+p['girls_first'])
        first_girls = first_total-first_boys
        if min(first_boys, first_girls) <= 0 or first_boys > final_boys or first_girls > p['girls'] or any(n.denominator != 1 for n in (first_boys,first_girls,final_boys,p['girls'])):
            raise ValueError("Nonintegral or inconsistent school counts")
        return first_boys, {"final_boys": final_boys, "first_total": first_total, "first_girls": first_girls}
    if family == "half_then_joint_work":
        rate_a, rate_b = 1/p['a'], 1/p['b']
        return 2/(2*rate_a+rate_b), {"rate_a": rate_a, "rate_b": rate_b}
    if family == "exam_weighted_score":
        weights = [p[f'{label}_weight'] for label in ('hw','quiz','test','exam')]
        if sum(weights)!=100 or min(weights)<=0:
            raise ValueError("Grades require positive weights summing to 100")
        known = sum(p[f'{label}_value']*w for label,w in zip(('hw','quiz','test'),weights))/100
        score = (p['goal']-known)*100/weights[-1]
        if not 0 <= score <= 100:
            raise ValueError("Minimum exam score out of grading bounds")
        return score, {"known_weighted_total": known}
    if family == "milk_jugs":
        b = (1000*p['total']-4*p['gap'])/5
        if b <= 0:
            raise ValueError("Nonpositive milk volume")
        return (3*(b+p['gap']), b), {"jug_a": b+p['gap'], "total_ml": 1000*p['total']}
    if family == "hatch_complement":
        if not 0 <= p['hatched'] <= p['total']:
            raise ValueError("Hatched count outside original count")
        return p['total']-p['hatched'], {}
    if family == "song_budget":
        count = p['budget']//p['price']
        return count, {"count_cost": count*p['price'], "one_more_cost": (count+1)*p['price']}
    if family == "money_remaining":
        return p['budget']-p['book']-p['snack'], {"spent": p['book']+p['snack']}
    if family == "candy_count":
        return p['start']+p['added'], {}
    if family == "equal_quantity_unit_price":
        if p['total'] < 0 or p['units'] <= 0:
            raise ValueError("Positive measured quantities and nonnegative prices are required")
        unit_cost = p['total'] / p['units']
        return unit_cost, {"total_price": p['total'], "quantity": p['units'], "reconstructed_total": unit_cost*p['units']}
    raise KeyError(family)


def bind_match(question, start, end):
    return {"start": start, "end": end, "text": question[start:end]}


def model(question):
    for pattern, reason, witness in UNRESOLVED:
        if found := re.search(pattern, question, re.I | re.S):
            return {"status": "ASSUMPTION_UNRESOLVED", "reason": reason,
                    "witness": witness, "evidence": bind_match(question, *found.span())}
    for family, pattern, units in MODELS:
        match = re.search(pattern, question, re.I)
        if match is None:
            continue
        numbers = {name: bind_match(question, *match.span(name)) for name in match.groupdict() if name != "target"}
        words = {"one":"1", "two":"2", "three":"3", "four":"4", "five":"5"}
        parameters = {name: words.get(item["text"].lower(), item["text"].replace(",", "")) for name,item in numbers.items()}
        bases = {"family": family, "parameters": parameters, "parameter_spans": numbers,
                 "constraint_span": bind_match(question, *match.span()), "target_span": bind_match(question, *match.span('target')),
                 "output_units": units, "conventions": list(CONVENTIONS.get(family, ()))}
        try:
            value, steps = compute_model(family,parameters)
        except (ValueError, ArithmeticError, TypeError) as error:
            return {**bases, "status":"UNSUPPORTED", "reason":"INVALID_OR_NONUNIQUE_MODEL", "detail":str(error)}
        return {**bases, "status":"MODELED", "computed":[canonical(n) for n in value] if isinstance(value, tuple) else canonical(value),
                "intermediates": {key:canonical(number) for key,number in steps.items()}}
    return {"status":"UNSUPPORTED", "reason":"NO_COMPLETE_SUPPORTED_RELATION_AND_TARGET"}


def main():
    for line in sys.stdin.buffer:
        row = json.loads(line)
        if set(row) != {"job_id", "question"} or not isinstance(row["question"], str):
            raise ValueError("Isolated worker accepts only job_id and question")
        response = {"job_id":row["job_id"],"worker": VERSION, "model": model(row["question"])}
        sys.stdout.buffer.write((json.dumps(response,ensure_ascii=True,sort_keys=True)+"\n").encode())


if __name__ == "__main__":
    main()
