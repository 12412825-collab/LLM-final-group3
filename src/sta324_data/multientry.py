"""Conservative extra source anchors for the full-corpus extraction path."""

from __future__ import annotations

import re

from .core import candidate_from_parts, normalized_question, trim_bounds


_WORKED = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?(?:worked[ \t]+example|sample[ \t]+problem|"
    r"practice[ \t]+(?:problem|question))\b[ \t]*(?:\d+[a-z]?)?[ \t]*(?:\*\*)?[ \t]*"
    r"(?:(?:[:.—-][ \t]*(?:\*\*)?[ \t]*)(?P<body>\S.*))?[ \t]*$", re.I | re.M,
)
_NUMBERED = re.compile(r"^[ \t]*(?:\*\*)?(?:\d{1,3}[.)]|\([a-z]\))[ \t]+(?P<body>\S[^\r\n]*)", re.M)
_TABLE = re.compile(r"(?:^[ \t]*\|[^\r\n]*\|[ \t]*\r?\n){2,}", re.M)
_PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")
_QUERY = re.compile(
    r"\bhow (?:many|much|long|far|fast|often)\b|\b(?:what|find|calculate|determine)\b[^.!?\n]{0,80}"
    r"\b(?:probability|cost|price|speed|distance|rate|percent(?:age)?|area|volume|time|total|amount)\b",
    re.I,
)
_SCENARIO = re.compile(
    r"\b(?:each|together|remaining|per|costs?|dollars?|coins?|marbles?|workers?|students?|people|"
    r"cars?|trains?|buses|trips?|tickets?|balls?|boxes|bags|mixture|tanks?|bought|sells?|"
    r"miles?|kilometers?|meters?|hours?|minutes?|days?|years?|liters?|gallons?|drawn|selected|toss(?:ed|es)?)\b",
    re.I,
)
_TASK = re.compile(r"\b(?:calculate|determine|find|compute|what|how)\b", re.I)
_IMPERATIVE = re.compile(r"^(?:calculate|determine|find|compute)\b", re.I)
_TAIL = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?(?:user comments?|comments?|related (?:topics?|questions?|articles?)|"
    r"recommended videos?|more practice|recommended reading|next question|you may also like|leave a (?:comment|reply))\b",
    re.I | re.M,
)
_EXPLAIN = re.compile(r"\b(?:answer\s*:|solution\s*:|therefore|thus|the answer is)\b", re.I)
_NUMBER = re.compile(r"\d")
_TABLE_FRAME = re.compile(r"\b(?:table|data|distribution|frequency|probability|following)\b", re.I)
_NEWLINE = re.compile(r"\r?\n")


def previous_signal(text: str) -> bool:
    """Replay the v1 human-review scenario cue, including its specific window."""
    for cue in _QUERY.finditer(text):
        window = text[max(0, cue.start() - 230):cue.end() + 150]
        if _SCENARIO.search(window) and _NUMBER.search(window):
            return True
    return False


def enhanced_heading_nodes(text: str, original: list[dict]) -> list[dict]:
    """Add explicit worked-problem headings and narrowly detected item boundaries."""
    nodes = {node["start"]: node for node in original}
    for match in _WORKED.finditer(text):
        start = match.start()
        nl = _NEWLINE.match(text, match.end())
        end = nl.end() if nl else match.end()
        nodes[start] = {"start": start, "end": end, "level": nodes.get(start, {}).get("level", 7),
                        "role": "question", "label": match[0], "inline_start": match.start("body") if match["body"] else None,
                        "method": "worked_example_heading"}
    for match in _NUMBERED.finditer(text):
        body = match["body"]
        # A reasoning list or a multiple-choice option is rarely a standalone prompt.
        if len(body) >= 20 and ("?" in body or _IMPERATIVE.match(body)) and _TASK.search(body) and not _EXPLAIN.search(body):
            nodes.setdefault(match.start(), {"start": match.start(), "end": match.end(), "level": 7,
                                             "role": "question", "label": match[0], "inline_start": match.start("body"),
                                             "method": "numbered_question_with_local_boundaries"})
    for match in _TAIL.finditer(text):
        start = match.start()
        nodes[start] = {"start": start, "end": match.end(), "level": 7, "role": "barrier", "label": match[0],
                        "inline_start": None}
    return sorted(nodes.values(), key=lambda node: node["start"])


def contextual_candidates(doc: dict, nodes: list[dict], existing: list[dict]) -> list[dict]:
    """Keep table/context spans, and preserve uncertainty for unheaded prose."""
    text = doc["text"]
    rows = []
    used = {normalized_question(row["question"]["text"]) for row in existing}
    question_windows = sorted((span["start"], span["end"]) for row in existing for span in row["question"]["spans"])
    solution_windows = sorted((span["start"], span["end"]) for row in existing
                              for role in ("solution", "answer") for span in row[role]["spans"])
    tail = next((node["start"] for node in nodes if node["role"] == "barrier"), len(text))

    def overlaps(begin, end, windows):
        return any(begin < right and left < end for left, right in windows if left < end)

    for table in _TABLE.finditer(text, 0, tail):
        prior = text.rfind("\n\n", max(0, table.start() - 650), table.start())
        frame_start = prior + 2 if prior >= 0 else table.start()
        body = text[frame_start:table.start()]
        if not body or not _TABLE_FRAME.search(body) or _EXPLAIN.search(body):
            frame_start = table.start()
        follow_end = min(tail, table.end() + 1500)
        for match in _NUMBERED.finditer(text, table.end(), follow_end):
            start, end = match.span("body")
            if not _TASK.search(match["body"]) or not ("?" in match["body"] or _IMPERATIVE.match(match["body"])):
                continue
            if any(table.end() < node["start"] < start and node["role"] in {"answer", "solution", "other", "barrier"}
                   for node in nodes):
                break
            if overlaps(start, end, solution_windows):
                continue
            row = candidate_from_parts(doc, [(frame_start, table.end()), (start, end)], [], [], "shared_table_subquestion")
            row["flags"] = sorted(set(row["flags"]) | {"POSSIBLE_SHARED_TABLE_CONTEXT_REVIEW"})
            key = normalized_question(row["question"]["text"])
            if key not in used:
                used.add(key)
                rows.append(row)

    start = 0
    paragraphs = [*(_PARAGRAPH_BREAK.finditer(text, 0, tail)), None]
    for stop in paragraphs:
        end = stop.start() if stop else tail
        begin, end = trim_bounds(text, start, end)
        if stop:
            start = stop.end()
        if not 30 <= end - begin <= 1400:
            continue
        body = text[begin:end]
        body_query = (body.endswith("?") and body.count("?") == 1) or (
            bool(_IMPERATIVE.match(body.splitlines()[-1].strip())) and len(body.splitlines()) > 1
        )
        if (not body_query or not previous_signal(body) or _EXPLAIN.search(body)
                or overlaps(begin, end, question_windows) or overlaps(begin, end, solution_windows)
                or any(begin <= node["start"] < end and node["role"] != "metadata" for node in nodes)):
            continue
        key = normalized_question(body)
        if key in used:
            continue
        used.add(key)
        row = candidate_from_parts(doc, [(begin, end)], [], [], "standalone_contextual_query")
        row["flags"] = sorted(set(row["flags"]) | {"PROSE_CONTEXT_REVIEW_REQUIRED"})
        rows.append(row)
    return rows
