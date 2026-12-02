"""Execute supplementary question-only proof checks on three review tasks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


QUESTION_SOLVER = r'''
from collections import deque
from fractions import Fraction
import json
import re
import sys

payload = json.load(sys.stdin)
if set(payload) != {"question"}:
    raise SystemExit("The solver takes a question only")
question = payload["question"]
jug = re.fullmatch(r"\w+ has an? (\d+)-liter can and an? (\d+)-liter can\. How can she measure out exactly (\d+) liters of water into a third unmarked container\?", question)
motion = re.fullmatch(r"An object travels (North|South) at (\d+) m/s for (\d+) seconds and then travels (North|South) at (\d+) m/s for (\d+) seconds\. What are the object's average speed and velocity\?", question)
if jug:
    ca, cb, target = map(int, jug.groups())
    if not (0 < target <= max(ca,cb) <= 100):
        raise SystemExit("Out of supported bounds")
    todo = deque([((0,0), [])]); visited = {(0,0)}
    while todo:
        (a,b), path = todo.popleft()
        if target in (a,b):
            print(json.dumps({"family":"water_jugs", "parameter_group_spans":[jug.span(i) for i in range(1,4)],
                              "capacities_liters":[ca,cb], "target_liters":target, "action_path":path,
                              "model":"fillable/emptyable marked-capacity cans and full transfers, then pour to unmarked collector"}))
            break
        x,y = min(a,cb-b), min(b,ca-a)
        for action,s in (("fill_A",(ca,b)),("fill_B",(a,cb)),("empty_A",(0,b)),("empty_B",(a,0)),
                         ("pour_A_to_B",(a-x,b+x)),("pour_B_to_A",(a+y,b-y))):
            if s not in visited:
                visited.add(s); todo.append((s,path+[{"action":action,"state_liters":list(s)}]))
    else:
        raise SystemExit("No jug state with the target")
elif motion:
    d1,v1,t1,d2,v2,t2 = motion.groups()
    v1,t1,v2,t2 = map(int,(v1,t1,v2,t2)); dists = [v1*t1,v2*t2]
    time = t1+t2; displacement = sum(d if direction == "North" else -d for d,direction in zip(dists,[d1,d2]))
    print(json.dumps({"family":"average_speed_and_signed_velocity", "parameter_group_spans":[motion.span(i) for i in range(1,7)],
                      "durations_seconds":[t1,t2], "directions":[d1,d2], "speeds_m_per_s":[v1,v2],
                      "distances_m":dists, "total_time_seconds":time, "north_positive_displacement_m":displacement,
                      "average_speed_m_per_s":str(Fraction(sum(dists),time)), "north_positive_velocity_m_per_s":str(Fraction(displacement,time))}))
else:
    raise SystemExit("Unsupported question")
'''


TASKS = (38, 42, 79)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def span(text, start, end):
    if not 0 <= start < end <= len(text):
        raise ValueError("bad source offset")
    return {"start": start, "end": end, "byte_start": len(text[:start].encode()),
            "byte_end": len(text[:end].encode()), "sha256": sha(text[start:end].encode())}


def verify_block(text, block):
    projected = []
    for location in block["spans"]:
        start, end = location["start"], location["end"]
        if span(text, start, end) != location:
            raise ValueError("source span hash mismatch")
        projected.append(text[start:end])
    if "\n\n".join(projected) != block["text"]:
        raise ValueError("source projection does not match")
    return block["spans"]


def question_only(question):
    data = json.dumps({"question": question}, ensure_ascii=False).encode()
    with TemporaryDirectory() as isolated:
        result = subprocess.run([sys.executable, "-I", "-c", QUESTION_SOLVER], input=data, capture_output=True,
                                cwd=isolated, check=True, timeout=20)
    return {"executor": "separate fresh isolated Python process", "input_keys": ["question"], "input_sha256": sha(data),
            "solver_sha256": sha(QUESTION_SOLVER.encode()), "output_sha256": sha(result.stdout),
            "exit_code": result.returncode, "model": json.loads(result.stdout)}


def point(text, phrase, left, right):
    index = text.index(phrase, left, right)
    return span(text, index, index + len(phrase))


def audit(run, archive, approval_path, output):
    approval = json.loads(approval_path.read_bytes())
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != approval["archive_sha256"]:
            raise ValueError("course archive SHA mismatch")
    jobs = {n: json.loads(line) for n, line in enumerate((run / "review_jobs.jsonl").open(encoding="utf-8"), 1)
            if n in TASKS}
    selected = {row["candidate"]["source"]["archive_row"]: n for n, row in jobs.items()}
    originals = {}
    with ZipFile(archive) as source, source.open(approval["records_member"]) as package:
        for i, line in enumerate(package, 1):
            if i in selected:
                originals[selected[i]] = json.loads(line)
    outcomes = []
    for n, job in jobs.items():
        case = job["candidate"]
        original = originals[n]
        text = original["text"]
        if original["id"] != case["source"]["archive_id"] or sha(text.encode()) != case["source"]["source_text_sha256"]:
            raise ValueError("review input is not the attested course source")
        question, reasoning, reference = (case[key] for key in ("question", "solution", "final_answer"))
        qspans = verify_block(text, question)
        sspans = verify_block(text, reasoning)
        rspans = verify_block(text, reference)
        left, right = sspans[0]["start"], sspans[-1]["end"]
        row = {"job_number": n, "job_id": job["job_id"], "candidate_id": case["candidate_id"],
               "archive_row": case["source"]["archive_row"], "archive_id": original["id"],
               "source_text_sha256": sha(text.encode()), "review_origin": "automated_not_human",
               "question_spans": qspans, "question_complete": n != 79, "solution_spans": sspans,
               "historical_reference_spans": rspans, "short_target_allowed": False, "source_cot_allowed": False}
        if n == 79:
            row.update(decision="ASSUMPTION_UNRESOLVED", reason="EXPLICIT_OBJECTIVE_MISSING_FROM_QUESTION",
                       question_only_execution="NOT_DISPATCHED_FAILED_PROMPT_BOUNDARY",
                       supporting_spans=[point(text, "To find the probability that the box will be approved for sale", left, right),
                                         point(text, "**About the Author:**", left, right)],
                       counterexample="The retained premises alone permit different targets, including approval probability and rejection probability. The answer-only fragment must not supply the target.")
            outcomes.append(row)
            continue
        solver = question_only(question["text"])
        row["question_only_execution"] = solver
        base = qspans[0]["start"]
        row["parameter_spans"] = [span(text, base + a, base + b) for a, b in solver["model"]["parameter_group_spans"]]
        if n == 38:
            a, b = solver["model"]["capacities_liters"]
            target = solver["model"]["target_liters"]
            source_steps = list(re.finditer(r"(?m)^([1-9]\d*)\. \*\*(.*?)\*\*", text[left:right]))
            verbs = ["Fill", "Pour water", "Pour the water", "Empty", "Pour water", "Empty", "Pour the"]
            if ([int(step[1]) for step in source_steps] != list(range(1,8))
                    or not all(step[2].startswith(verb) for step, verb in zip(source_steps, verbs))):
                raise ValueError("the source action sequence no longer matches the state interpretation")
            stages = [(a, 0, 0), (a-b, b, 0), (0, b, a-b), (a, 0, a-b), (a-b, b, a-b),
                      (a-2*b, b, a-b), (0, b, 2*a-3*b)]
            if a < 2*b or a > 3*b or a == 2*b or stages[-1][-1] != target:
                raise ValueError("the source transfer sequence does not realize the requested volume")
            row.update(decision="UNSUPPORTED", reason="SOURCE_PROCEDURE_VERIFIED_TARGET_IS_ACTION_SEQUENCE",
                       verified_source_action_states_liters=stages,
                       source_action_label_spans=[span(text, left+step.start(2), left+step.end(2)) for step in source_steps],
                       adjudicated_reference_spans=[point(text, r"\( 6 + 1 = 7 \)", left, right)],
                       counterexample="After the first delivery the collector has only 6 L. Returning the already stated 7 L cannot answer how to measure it.")
        else:
            from fractions import Fraction
            independent = Fraction(solver["model"]["north_positive_velocity_m_per_s"])
            stated = Fraction(re.search(r"Velocity:\*\* \$v = ([\d.]+)", case["answer"]["text"])[1])
            explained = Fraction(re.search(r"Hence, the velocity \$v = ([\d.]+)", reasoning["text"])[1])
            if explained != independent or stated == independent:
                raise ValueError("source conflict signature changed")
            row.update(decision="SOURCE_ERROR_REJECT", reason="EXPLICIT_VELOCITY_ANSWER_CONFLICTS_WITH_SAME_SOURCE_WORK",
                       other_reference_spans=verify_block(text, case["answer"]),
                       counterexample={"stated_velocity_m_per_s": str(stated), "explanation_velocity_m_per_s": str(explained),
                                       "independent_signed_north_velocity_m_per_s": str(independent),
                                       "independent_average_speed_m_per_s": solver["model"]["average_speed_m_per_s"]})
        outcomes.append(row)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in outcomes:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"audited": len(outcomes), "question_only_executed": sum(row["question_complete"] for row in outcomes),
                      "outcomes": Counter(row["decision"] for row in outcomes)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("review-jobs", "archive", "approval", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    audit(args.review_jobs, args.archive, args.approval, args.output)
