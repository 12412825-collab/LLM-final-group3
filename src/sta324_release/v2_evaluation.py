"""Compile frozen course-source dev and structural probes for the internal panel."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

from sta324 import sc_data, sft
from sta324_checks import math_ir_v2, source_construction, v2_source_review

from .release import rows, sha_file, sha_text, write_json, write_rows
from .solo_release import archive_index


VERSION = "sta324-v2-source-conditioned-evaluation-v1"
FILES = ("D1.paired.jsonl", "D2.paired.jsonl", "short-only.jsonl", "lineage.jsonl",
         "source-index.jsonl", "group-members.jsonl", "group-edges.jsonl")
RESERVE_FLAG = "evaluation-reserve/dev"
TIERS = ("application", "relation", "answerability")
FALLBACKS = {"average_travel_speed", "rectangle_area", "rectangle_perimeter"}


def load(path):
    return json.loads(path.read_bytes())


def unique(items, field):
    result = {}
    for row in items:
        value = row[field]
        if not value or value in result:
            raise ValueError(f"missing or repeated row identity {field}")
        result[value] = row
    return result


def prompt_key(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def indexed_rows(path, expected):
    if sha_file(path) != expected["sha256"]:
        raise ValueError(f"release digest verification failed for {path.name}")
    items = list(rows(path))
    if len(items) != expected["rows"]:
        raise ValueError(f"release row receipt verification failed for {path.name}")
    return items


def load_release(release, expected_sha, reserve_sha):
    manifest_path = release / "manifest.json"
    if sha_file(manifest_path) != expected_sha:
        raise ValueError("requested training release manifest hash differs")
    manifest = load(manifest_path)
    if (manifest.get("status") != "AUDITED_DATA_ONLY_TRAIN_VIEWS" or manifest["formal_training_release"] is not True
            or manifest["course_validation_input"] is not False):
        raise ValueError("an audited course data-only training release is required")
    path = release / "release-evidence.json"
    if sha_file(path) != manifest["release_evidence_sha256"]:
        raise ValueError("training graph evidence hash differs from manifest")
    evidence = load(path)
    if evidence["protection_receipts"].get("assessment-reserve/evaluation-reserve.jsonl") != reserve_sha:
        raise ValueError("this held-out reserve is not bound to the training graph")
    for name in FILES:
        if manifest["files"][name] != evidence["files"][name]:
            raise ValueError(f"training manifest and graph disagree on {name}")
    payload = {name: indexed_rows(release / name, manifest["files"][name]) for name in FILES}
    origins = unique(payload["lineage.jsonl"], "candidate_id")
    sources = unique(payload["source-index.jsonl"], "archive_row")
    members = unique(payload["group-members.jsonl"], "id")
    grouped = defaultdict(list)
    for member in members.values():
        grouped[member["group_id"]].append(member)
    for edge in payload["group-edges.jsonl"]:
        if members[edge["left"]]["group_id"] != members[edge["right"]]["group_id"]:
            raise ValueError("grouping contains an edge across components")
    left, right = payload["D1.paired.jsonl"], payload["D2.paired.jsonl"]
    if len(left) != len(right) or any((a["candidate_id"], a["messages"][0], a["answer"]) !=
                                     (b["candidate_id"], b["messages"][0], b["answer"]) for a,b in zip(left,right)):
        raise ValueError("paired training views disagree")
    active = unique(left + payload["short-only.jsonl"], "candidate_id")
    if set(active) != set(origins):
        raise ValueError("training lineage does not cover every training instance")
    registry = []
    for candidate_id, row in active.items():
        origin = origins[candidate_id]
        member = members[candidate_id]
        source = sources[origin["archive_row"]]
        if (row["split"] != "train" or member["split"] != "train" or member["protected_by"]
                or member["group_id"] != row["group_id"] or origin["group_id"] != row["group_id"]
                or origin["archive_id"] != source["archive_id"] or origin["warc_id"] != source["warc_id"]
                or member["warc_key"] != source["warc_key"]):
            raise ValueError("training row does not match protected grouping and source registry")
        registry.append({"id": candidate_id, "question": row["messages"][0]["content"],
                         "source_doc_id": sc_data._digest(origin["warc_id"]),
                         "cluster_id": sc_data._digest(["solo-release-group", row["group_id"]])})
    return manifest, members, grouped, sources, registry


def source_member(case, reserved, members, grouped, sources):
    candidate_id = case["candidate_id"]
    source = sources.get(case["archive_row"])
    member = members.get(f"evaluation-reserve/{candidate_id}")
    request = reserved.get(candidate_id)
    content = case["source_original_text"]
    if (not source or not member or not request or member.get("pool") != "evaluation-reserve" or member.get("split") != "dev"
            or list(member["protected_by"]) != [RESERVE_FLAG]
            or any(item["split"] == "train" and item["pool"] == "current" for item in grouped[member["group_id"]])):
        raise ValueError("candidate has a missing reservation or a disallowed historical/training component")
    if any((row["archive_id"], row["archive_row"], sc_data._warc_record_key(row["warc_id"])) !=
           (source["archive_id"], source["archive_row"], source["warc_key"]) for row in (request, case)):
        raise ValueError("reserve, candidate and source index identity differ")
    if (request["question"] != case["question"] or case["source_text_sha256"] != source["source_text_hash"]
            or sha_text(content) != source["source_text_hash"] or member["warc_key"] != source["warc_key"]
            or (request.get("source_text_sha256") not in (None, source["source_text_hash"]))):
        raise ValueError("reserved text or source content hash differs")
    return source, member


def from_source(case):
    if case["verification"].get("decision") != "AUTO_VERIFIED" or not case["usage"].get("short_target_supported"):
        raise ValueError("source-recovered application has no verified source target")
    if errors := v2_source_review.replay_case(case):
        raise ValueError("source-recovered application evidence did not replay: " + ", ".join(errors))
    source = case["source"]
    question = case["question"]["text"]
    family = case["verification_spec"]["question_model"]["family"]
    value = case["source_answer"]["normalized_value"]
    if not isinstance(value, str) or "," in value:
        raise ValueError("this application panel requires a scalar certified gold target")
    value = str(Fraction(value))
    return {**source, "candidate_id": case["candidate_id"], "source_original_text": case["source_original_text"],
            "source_text_sha256": case["source_text_hash"], "question": question, "answer": value,
            "family": family, "origin": "recovered_course_source_question_and_gold", "reference": case["verification_spec"]}


def derived(row):
    case = source_construction.derived_case(row)
    return {**row, "origin": "rendered_from_course_source_relation", "reference": case["verification_spec"]}


def frozen_question_model(row, entries):
    source = row["source"]
    entry = entries[source["archive_row"]]
    original = entry["source_text"]
    if ((source["archive_id"], sc_data._warc_record_key(source["warc_id"]), row["source_text_hash"]) !=
            (entry["archive_id"], entry["warc_key"], entry["source_text_hash"])):
        raise ValueError("recorded question-only source does not match the certified course archive")
    projection = row["source_projection"]
    question = v2_source_review.project(original, projection["question"]["spans"])
    if question != projection["question"]:
        raise ValueError("question-only projection differs from the original source")
    for field in ("answer_spans", "inline_answer_spans", "answer_section_spans", "solution_spans"):
        if v2_source_review.project(original, projection[field])["spans"] != projection[field]:
            raise ValueError("a recorded source reference span differs from the certified archive")
    modeled = math_ir_v2.model(question["text"])
    if modeled != row["question_only_model"] or modeled["family"] != "average_speed_single_leg":
        raise ValueError("frozen question-only model did not replay the supported rate relation")
    spec, verdict = v2_source_review.verification(original, projection, modeled)
    if (verdict != row["verification"] or verdict["decision"] != "UNSUPPORTED" or verdict["binding_valid"] is not True
            or spec["reference"]["status"] != "NO_INDEPENDENT_SAME_TARGET_SOURCE_VALUE"
            or row["reasons_nonexclusive"] != ["NO_INDEPENDENT_SAME_TARGET_SOURCE_VALUE"]):
        raise ValueError("the course question lacks a clean evaluation-only certificate")
    return {**source, "candidate_id": row["candidate_id"], "source_original_text": original,
            "source_text_sha256": entry["source_text_hash"], "question": question["text"],
            "answer": str(Fraction(modeled["computed"])), "family": modeled["family"],
            "origin": "model_conditioned_course_question_with_independent_exact_evaluation_gold", "reference": spec}


def rate_pressure(seed):
    """Invert a distance/time target and prove ambiguity of a missing elapsed time."""
    parameters = {name: span["text"] for name, span in seed["parameter_spans"].items()}
    distance, duration = (source_construction.value(parameters[name]) for name in ("distance", "duration"))
    distance_unit, time_unit = (source_construction.unit(parameters[name]) for name in ("distance_unit", "duration_unit"))
    subject = parameters["subject"].casefold()
    if distance <= 0 or duration <= 0:
        raise ValueError("rate probe seed has a nonpositive physical quantity")
    _, speed, source_units = source_construction.solve_stem(seed["question"])
    if speed != distance / duration or seed["answer"] != str(speed) or seed["units"] != source_units:
        raise ValueError("independent base rate replay differs from source construction")
    return rate_perturbations(f"A {subject}", distance, duration, distance_unit, time_unit, speed,
                              seed["parameter_spans"]["duration"])


def frozen_rate_pressure(seed):
    modeled = seed["reference"]["question_model"]
    distance, duration = (modeled["quantities"][name] for name in ("distance", "duration"))
    length_names = {"km": "kilometers", "m": "meters", "mi": "miles"}
    time_names = {"h": "hours", "min": "minutes", "s": "seconds"}
    speed = Fraction(seed["answer"])
    distance_value, duration_value = Fraction(distance["value"]), Fraction(duration["value"])
    if (min(distance_value, duration_value) <= 0 or speed != distance_value / duration_value
            or modeled["target_units"] != [f"{distance['unit']}/{duration['unit']}"]):
        raise ValueError("frozen rate quantity or dimension differs from independently evaluated gold")
    removed = seed["reference"]["binding"]["bound_math_roles"]["parameters"]["duration"]
    return rate_perturbations("An object", distance_value, duration_value, length_names[distance["unit"]],
                              time_names[duration["unit"]], speed, removed)


def reviewed_pressure_seed(row, entries):
    source = row["source"]
    entry = entries[source["archive_row"]]
    original = entry["source_text"]
    if ((row["archive_id"], sc_data._warc_record_key(source["warc_id"]), row["source_text_hash"]) !=
            (entry["archive_id"], entry["warc_key"], entry["source_text_hash"])):
        raise ValueError("the supplemental source differs from the certified course archive")
    projections = {}
    for role in ("question", "source_answer", "source_solution"):
        expected = row[role]
        actual = v2_source_review.project(original, expected["spans"])
        if actual["text"] != expected["text"]:
            raise ValueError("a supplemental source projection changed")
        projections[role] = actual
    proof = row["proof"]
    model = proof["question_only_model"]
    question = projections["question"]
    bound = {role: v2_source_review.absolute_binding(original, question, span)
             for role, span in model["span_parameters_and_target"].items()}
    if (set(bound) != set(proof["absolute_bound_parameters"]) or
            any(len(spans) != 1 or any(spans[0][field] != proof["absolute_bound_parameters"][role][field]
                                      for field in ("start", "end", "sha256", "text")) for role,spans in bound.items())):
        raise ValueError("the supplemental parameter and target binding changed")
    answer = str(Fraction(model["result"]))
    if (not proof["source_final_matches"] or not proof["source_steps_replayed"] or row["is_human"] is not False
            or model["unit"] != row["unit"] or answer != row["answer"]
            or answer != row["source_answer"]["normalized_value"]):
        raise ValueError("supplemental exact value disagrees with certified reference")
    return {**source, "candidate_id": row["candidate_id"], "source_original_text": original,
            "source_text_sha256": entry["source_text_hash"], "question": question["text"],
            "answer": answer, "family": model["model"], "origin": "source_bound_targeted_pressure_followup",
            "reference": {**projections, "question_only_model": model, "binding": bound}}


def targeted_pressure(seed):
    """Recompute fitting-set seed targets and construct exact feasible perturbations."""
    model = seed["reference"]["question_only_model"]
    fields = model["span_parameters_and_target"]
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
             "eight": 8, "nine": 9, "ten": 10}

    def numeric(name):
        raw = fields[name]["text"].lower()
        return Fraction(words[raw] if raw in words else raw.replace(",", ""))

    family = model["model"]
    if family == "relative_motion_with_held_start":
        initial, lead, chaser, pause = (numeric(name) for name in ("v", "u", "w", "t"))
        if initial != lead or min(lead, pause) <= 0 or chaser <= lead:
            raise ValueError("invalid catch-up source conditions")
        gap = lead * pause / 60
        outcome = 60 * gap / (chaser - lead)
        alternative = outcome * (chaser - lead) / lead
        other = lead + 2 * (chaser - lead)
        inverse = (f"Two cars are together on a road. One continues at {lead} miles per hour while the other stops. "
                   f"The stopped car resumes at {chaser} miles per hour and catches up {outcome} minutes later. "
                   "How many minutes was that car stopped?")
        deleted = (f"Two cars are together on a road. One continues at {lead} miles per hour while the other stops "
                   f"for {pause} minutes and then drives faster than the first car. How many minutes after resuming "
                   "does the stopped car take to catch up?")
        removed = "w"
        formula = "minutes after resuming = 60 * gap miles / (chaser mph - lead mph)"
        examples = [("chaser_speed_mph", speed, 60 * gap / (speed - lead)) for speed in (chaser, other)]
        if alternative != pause:
            raise ValueError("catch-up inversion did not replay the source stop duration")
    elif family == "salary_table_two_stage_spend_percent":
        salary, rate, rent = (numeric(name) for name in ("salary", "savings", "rent"))
        if salary <= 0 or not 0 < rate < 100 or not 0 < rent < 100:
            raise ValueError("invalid salary source conditions")
        expenditure = salary * (1 - rate / 100)
        outcome = expenditure * rent / 100
        alternative = expenditure
        inverse = (f"A person earns {salary} currency units per month and saves {rate}% of the salary. "
                   "The person spends the rest. What is the person's total monthly expenditure in currency units?")
        deleted = (f"A person earns {salary} currency units per month, saves {rate}% of the salary, "
                   "and spends the rest. Some of the expenditure pays house rent. "
                   "How much is the monthly house rent in currency units?")
        removed = "rent"
        formula = "house rent = salary * (1 - savings percentage/100) * rent percentage/100"
        examples = [("expenditure_percentage_for_rent", percent, expenditure * percent / 100)
                    for percent in (rent, rent / 2)]
    elif family == "table_bound_mixed_scale_packing":
        total, capacity, large, small = (numeric(name) for name in ("total", "capacity", "large", "small"))
        if large != 10 or small != Fraction(1, 10) or min(total, capacity) <= 0:
            raise ValueError("invalid source quantities or metric conversions")
        weight = total * large
        outcome = weight / (capacity * small)
        if outcome.denominator != 1:
            raise ValueError("source packing did not exactly fill every box")
        alternative = weight / outcome / small
        inverse = (f"Workers put {total} dekagrams of a substance into {outcome} equal boxes. All boxes are full "
                   "and no substance is lost. How many decigrams fit into one box?")
        deleted = (f"Workers have {total} dekagrams of a substance and pack it into equal boxes, with no "
                   "spillage. How many boxes can be completely filled?")
        removed = "capacity"
        formula = "filled boxes = (total dekagrams * 10) / (capacity decigrams / 10)"
        examples = [("box_capacity_decigrams", size, weight / (size * small)) for size in (capacity, capacity / 2)]
        if alternative != capacity:
            raise ValueError("packing inversion did not replay the source capacity")
    else:
        raise ValueError("supplemental model family has no exact perturbation policy")
    if outcome != Fraction(seed["answer"]) or len({value for _,_,value in examples}) != 2:
        raise ValueError("targeted relationship or deleted-condition witnesses did not replay")
    return {"relation": {"question": inverse, "answer": str(alternative), "category": f"change_target_{family}",
                         "evidence": {"original_target": str(outcome), "perturbed_target": str(alternative), "relation": formula}},
            "answerability": {"question": deleted, "answer": "None", "category": f"remove_condition_{family}",
                              "evidence": {"removed_condition": removed,
                                           "parent_condition_span": seed["reference"]["binding"][removed],
                                           "witnesses": [{"variable": name, "value": str(value), "target": str(result),
                                                          "relation": formula} for name,value,result in examples]}}}


def rate_perturbations(subject, distance, duration, distance_unit, time_unit, speed, removed):
    inverse = (f"{subject} travels {distance} {distance_unit} at an average speed of {speed} "
               f"{distance_unit} per {time_unit.rstrip('s')}. How many {time_unit} does the trip take?")
    deleted = (f"{subject} travels {distance} {distance_unit}. What is its average speed "
               f"in {distance_unit} per {time_unit.rstrip('s')}?")
    check = distance / speed
    if check != duration or speed * check != distance:
        raise ValueError("inverse rate formulation cannot be verified by exact substitution")
    second_duration = 2 * duration
    other_speed = distance / second_duration
    witnesses = [{"distance": str(distance), "elapsed_time": str(t), "average_speed": str(v),
                  "relation": "distance = average_speed * elapsed_time"}
                 for t,v in ((duration,speed), (second_duration,other_speed))]
    if speed == other_speed or any(Fraction(w["elapsed_time"]) <= 0 or
            Fraction(w["elapsed_time"]) * Fraction(w["average_speed"]) != distance for w in witnesses):
        raise ValueError("condition deletion does not yield two feasible distinct objectives")
    return {
        "relation": {"question": inverse, "answer": str(check), "category": "inverse_average_rate",
                     "evidence": {"distance": str(distance), "average_speed": str(speed), "inverse_duration": str(check),
                                  "relation": "duration = distance / average_speed", "substitution": str(speed * check)}},
        "answerability": {"question": deleted, "answer": "None", "category": "missing_elapsed_time",
                          "evidence": {"removed_condition": "elapsed_time", "parent_condition_span": removed,
                                       "assumptions": ["stated positive distance retained", "elapsed time positive"],
                                       "witnesses": witnesses}},
    }


def rectangular_pressure(seed):
    parameters = {name: span["text"] for name, span in seed["parameter_spans"].items()}
    width,length=(source_construction.value(parameters[name]) for name in ("width", "length"))
    unit=source_construction.unit(parameters["length_unit"])
    if min(width,length)<=0 or unit!=source_construction.unit(parameters["width_unit"]):
        raise ValueError("incompatible rectangle constraints")
    is_area=seed["family"]=="rectangle_area"
    base = length * width if is_area else 2 * (length + width)
    if str(base) != seed["answer"]:
        raise ValueError("rectangle target did not replay")
    original, alternate=("area","perimeter") if is_area else ("perimeter","area")
    subject=parameters["subject"].casefold()
    target_units = unit if is_area else f"square {unit}"
    alternate_question=(f"A rectangular {subject} is {parameters['length']} {unit} long and {parameters['width']} {unit} wide. "
                        f"What is its {alternate} in {target_units}?")
    family,answer,_=source_construction.solve_stem(alternate_question)
    expected=2*(length+width) if is_area else length*width
    if family!=f"rectangle_{alternate}" or answer!=expected:
        raise ValueError("alternate rectangle objective did not replay")
    original_units=f"square {unit}" if is_area else unit
    deleted=f"A rectangular {subject} is {parameters['length']} {unit} long. What is its {original} in {original_units}?"
    witness_values=[length*w if is_area else 2*(length+w) for w in (width,2*width)]
    if witness_values[0]==witness_values[1]:
        raise ValueError("rectangle witness objectives are not distinct")
    witnesses=[{"length":str(length),"width":str(w),"target":str(value),"target_unit":original_units}
               for w,value in zip((width,2*width),witness_values)]
    return {"relation":{"question":alternate_question,"answer":str(answer),"category":f"alternate_rectangle_{alternate}",
                        "evidence":{"length":str(length),"width":str(width),"target":alternate,"computed":str(answer)}},
            "answerability":{"question":deleted,"answer":"None","category":"missing_rectangle_width",
                             "evidence":{"removed_condition":"width","parent_condition_span":seed["parameter_spans"]["width"],
                                         "assumptions":["stated positive length retained","width positive"],"witnesses":witnesses}}}


def panel_item(seed, source, member, suffix, question, answer, category, pair_id=None):
    if not question or len(question)>1800 or sft.SPECIAL.search(question):
        raise ValueError("unsafe or empty internal evaluation prompt")
    if answer != "None":
        Fraction(answer)
    return {"id": f"{VERSION}/{seed['candidate_id']}/{suffix}", "split": "dev", "question": question,
            "answer": answer, "category": category, "source_doc_id": sc_data._digest(source["warc_id"]),
            "cluster_id": sc_data._digest(["solo-release-group", member["group_id"]]),
            **({"pair_id": pair_id} if pair_id else {})}


def check_row(row, registry, lexical):
    if any(prompt_key(row[field]) in registry[field] for field in ("id", "question", "source_doc_id", "cluster_id")):
        raise ValueError("panel row overlaps a training identity, question, source or component")
    signature = sc_data._shingles(sc_data._tokens(row["question"]))
    if any(sc_data._is_near_duplicate(signature, witness, sc_data._NEAR_DUPLICATE_THRESHOLD) for witness in lexical):
        raise ValueError("panel row exceeds the released training or supplied prior near-duplicate threshold")


def build(release, prepared, conditional_casebook, output, training_hash, historical_registries=(),
          conditional_ledger=None, archive=None, approval=None, pressure_casebook=None, pressure_receipt=None):
    paths = {name: prepared / name for name in ("derived-application.jsonl", "derived-pressure.jsonl", "evaluation-reserve.jsonl")}
    evidence = load(prepared / "input-receipt.json")
    inputs = {name: sha_file(path) for name,path in paths.items()}
    for name,digest in inputs.items():
        if evidence["outputs"][name] != digest:
            raise ValueError(f"frozen evaluation input hash differs for {name}")
    manifest,members,grouped,sources,training = load_release(release,training_hash,inputs["evaluation-reserve.jsonl"])
    reserved = unique(rows(paths["evaluation-reserve.jsonl"]),"candidate_id")
    registry = {field:{prompt_key(row[field]) for row in training} for field in ("id","question","source_doc_id","cluster_id")}
    history = [row["question"] for path in historical_registries for row in rows(path)]
    lexical = [sc_data._shingles(sc_data._tokens(question)) for question in [*(row["question"] for row in training), *history]]
    derived_application = list(rows(paths["derived-application.jsonl"]))
    explicit_pressure = list(rows(paths["derived-pressure.jsonl"]))
    seeded = list(rows(conditional_casebook)) if conditional_casebook else []
    model_pressure = [row for row in rows(conditional_ledger) if
                      row["candidate_id"] in reserved and row["question_only_model"].get("family") == "average_speed_single_leg"
                      and row["primary_outcome"] == "NO_REPLAYABLE_SAME_TARGET_SOURCE_VALUE"] if conditional_ledger else []
    targeted = list(rows(pressure_casebook)) if pressure_casebook else []
    entries, archive_receipt = {}, None
    if conditional_ledger or pressure_casebook:
        entries, archive_receipt = archive_index(archive, approval, {row["source"]["archive_row"] for row in model_pressure + targeted})
        if archive_receipt["archive_sha256"] != manifest["course"]["archive_sha256"]:
            raise ValueError("the conditional ledger archive differs from the formal training source archive")
    if pressure_receipt:
        receipt = load(pressure_receipt)
        if (receipt["status"] != "PASS_SOURCE_CANDIDATE_REPLAY" or receipt["prior_fixed_pressure_coverage"] != 0
                or receipt["verified_cases_sha256"] != sha_file(pressure_casebook)
                or receipt["exact_source_final_and_proof"] != len(targeted)
                or receipt["inputs"]["archive_sha256"] != archive_receipt["archive_sha256"]
                or receipt["inputs"]["records_member_sha256"] != archive_receipt["member_sha256"]):
            raise ValueError("targeted pressure follow-up certificate does not match the cases and course source")
    results={tier:[] for tier in TIERS}
    provenance={tier:[] for tier in TIERS}
    rejections=[]
    occupied_sources, occupied_groups = set(),set()
    pressure_seeds = explicit_pressure or [row for row in derived_application if row["family"] in FALLBACKS]
    pressure_ids = {row["candidate_id"] for row in pressure_seeds}
    tagged_pressure = [(row, "derived-pressure" if explicit_pressure else "unused-derived-application-reserve")
                       for row in pressure_seeds]
    tagged_pressure.extend((row, "conditional-question-model") for row in model_pressure)
    tagged_pressure.extend((row, "targeted-frozen-pressure-followup") for row in targeted)

    def attest(row, origin):
        if origin == "source-recovered":
            case = from_source(row)
        elif origin == "conditional-question-model":
            case = frozen_question_model(row, entries)
        elif origin == "targeted-frozen-pressure-followup":
            case = reviewed_pressure_seed(row, entries)
        else:
            case = derived(row)
        source,member=source_member(case,reserved,members,grouped,sources)
        if source["warc_key"] in occupied_sources or member["group_id"] in occupied_groups:
            raise ValueError("an earlier evaluation seed already occupies this source or component")
        return case,source,member

    application_seeds = [(row,"source-recovered") for row in seeded]
    application_seeds += [(row,"derived") for row in derived_application if row["candidate_id"] not in pressure_ids]
    if not seeded and not application_seeds and derived_application:
        application_seeds = [(derived_application[0],"derived")]
    for row,origin in application_seeds:
        try:
            case,source,member = attest(row,origin)
            unit = panel_item(case,source,member,"application",case["question"],case["answer"],case["family"])
            check_row(unit,registry,lexical)
        except (ValueError,TypeError,KeyError,ArithmeticError) as error:
            rejections.append({"tier":"application","candidate_id":row["candidate_id"],"reason":str(error)})
            continue
        results["application"].append(unit)
        provenance["application"].append({"id":unit["id"],"seed":case["candidate_id"],"origin":case["origin"],
                                          "archive_id":source["archive_id"],"group_id":member["group_id"],"reference":case["reference"]})
        occupied_sources.add(source["warc_key"]); occupied_groups.add(member["group_id"])

    for row, origin in tagged_pressure:
        try:
            case,source,member = attest(row,origin)
            if case["family"]=="average_travel_speed":
                transforms=rate_pressure(case)
            elif case["family"]=="average_speed_single_leg":
                transforms=frozen_rate_pressure(case)
            elif case["family"] in {"rectangle_area","rectangle_perimeter"}:
                transforms=rectangular_pressure(case)
            elif origin == "targeted-frozen-pressure-followup":
                transforms=targeted_pressure(case)
            else:
                raise ValueError("no independent reversible structural and ambiguity witness for this family")
            pairs={}
            for tier,change in transforms.items():
                pair_id = f"{VERSION}/{tier}/{case['candidate_id']}"
                parent = panel_item(case,source,member,f"{tier}-anchor",case["question"],case["answer"],case["family"],pair_id)
                child = panel_item(case,source,member,f"{tier}-perturbed",change["question"],change["answer"],change["category"],pair_id)
                if prompt_key(parent["question"])==prompt_key(child["question"]) or (parent["answer"]==child["answer"]):
                    raise ValueError("structural pair has no distinct prompt and expected outcome")
                for item in (parent,child):
                    check_row(item,registry,lexical)
                pairs[tier]=(parent,child,change["evidence"])
        except (ValueError,TypeError,KeyError,ArithmeticError) as error:
            rejections.append({"tier":"pressure","candidate_id":row["candidate_id"],"reason":str(error)})
            continue
        for tier,(parent,child,proof) in pairs.items():
            results[tier].extend((parent,child))
            provenance[tier].append({"pair_id":parent["pair_id"],"seed":case["candidate_id"],"origin":case["origin"],
                                     "seed_tier":origin,
                                     "archive_id":source["archive_id"],"group_id":member["group_id"],"reference":case["reference"],
                                     "parent_id":parent["id"],"child_id":child["id"],"perturbation":proof})
        occupied_sources.add(source["warc_key"]); occupied_groups.add(member["group_id"])

    summary = {"version":VERSION,"scope":"course source-derived/model-conditioned diagnostic only",
               "unconditioned_frozen_64_24_audit_reclassified":False,"training_manifest_sha256":training_hash,
               "course_archive_sha256":manifest["course"]["archive_sha256"],"input_sha256":inputs,
               "conditional_casebook_sha256":sha_file(conditional_casebook) if conditional_casebook else None,
               "conditional_ledger_sha256":sha_file(conditional_ledger) if conditional_ledger else None,
               "targeted_pressure_replay_sha256":sha_file(pressure_receipt) if pressure_receipt else None,
               "targeted_pressure_casebook_sha256":sha_file(pressure_casebook) if pressure_casebook else None,
               "conditional_archive_receipt":archive_receipt,
               "seed_input_receipt_sha256":sha_file(prepared / "input-receipt.json"),
               "historical_variant_lexical_registry_sha256":[sha_file(path) for path in historical_registries],
               "train_registry_rows":len(training),"additional_historical_lexical_rows":len(history),
               "candidate_rejections":rejections,"accepted_sources":len(occupied_sources),"accepted_groups":len(occupied_groups),
               "compiler_sha256":sha_file(Path(__file__)),"tiers":{}}
    if output.exists():
        raise ValueError("write a new evaluation directory")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        root=Path(work)/"panels"
        root.mkdir()
        for tier,items in results.items():
            if not items:
                summary["tiers"][tier]={"rows":0,"status":"EMPTY_STRICT_GATE"}
                continue
            base=root/tier
            base.mkdir()
            write_rows(base/"items.jsonl",items)
            write_rows(base/"train-registry.jsonl",training)
            write_rows(base/"claim-evidence.jsonl",provenance[tier])
            categories=dict(Counter(row["category"] for row in items))
            panel={"tier":tier,"usage":"internal-evaluation-only","course_validation_input":False,
                   "archive_sha256":manifest["course"]["archive_sha256"],"training_manifest_sha256":[training_hash],
                   "files":{name:sha_file(base/name) for name in ("items.jsonl","train-registry.jsonl","claim-evidence.jsonl")},
                   "scope":summary["scope"],"frozen_archive_source_reserve_sha256":inputs["evaluation-reserve.jsonl"],
                   "rows":len(items),"categories":categories,"distinct_sources":len({row["source_doc_id"] for row in items}),
                   "pairs":len({row["pair_id"] for row in items}) if tier!="application" else 0}
            write_json(base/"manifest.json",panel)
            summary["tiers"][tier]={**{name:panel[name] for name in ("rows","pairs","categories","distinct_sources")},
                                     "status":"FROZEN","panel_manifest_sha256":sha_file(base/"manifest.json")}
        write_json(root/"summary.json",summary)
        root.rename(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release","prepared","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--conditional-casebook",type=Path)
    parser.add_argument("--conditional-ledger",type=Path)
    parser.add_argument("--pressure-casebook",type=Path)
    parser.add_argument("--pressure-receipt",type=Path)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--approval",type=Path)
    parser.add_argument("--expected-manifest-sha256",required=True)
    parser.add_argument("--historical-registry",type=Path,action="append",default=[])
    args=parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{64}",args.expected_manifest_sha256):
        parser.error("--expected-manifest-sha256 requires a pinned lowercase SHA-256")
    if bool(args.pressure_casebook) != bool(args.pressure_receipt):
        parser.error("--pressure-casebook and --pressure-receipt must be provided together")
    if bool(args.conditional_ledger or args.pressure_casebook) != bool(args.archive and args.approval):
        parser.error("the supplemental inputs require --archive and --approval")
    result=build(args.release,args.prepared,args.conditional_casebook,args.out,args.expected_manifest_sha256,
                 args.historical_registry,args.conditional_ledger,args.archive,args.approval,
                 args.pressure_casebook,args.pressure_receipt)
    print(json.dumps({"scope":result["scope"],"tiers":result["tiers"],"rejections":result["candidate_rejections"]},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
