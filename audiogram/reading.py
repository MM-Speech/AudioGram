"""Fixed CSV protocol. Always reparse the exact assistant text."""

import json
import unicodedata
from collections import Counter, defaultdict

from .tasks import COUNTS, code, output_path, read_record
from .text import aggregate_asr, score_transcript

COUNT_FIELDS = ("tp", "fp", "fn")
SED_ONSET_S = 0.20
MUSIC_ONSET_S = 0.05
OFFSET_FRACTION = 0.20
TIMING_EPSILON = 1e-9
SCORING_VERSION = "understanding-fixed-v1"


def unique_object(items: list[tuple]) -> dict:
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("Duplicate JSON key")
    return value


def reject_constant(_: str) -> None:
    raise ValueError("Non-finite JSON number")


def answer_key(case: dict) -> str:
    task = case["task"]
    if task == "speech_qa" or case.get("question_mode") == "spoken_mcq":
        return "choice"
    return {
        "asr": "text",
        "event_classification": "class",
        "event_detection": "events",
        "audio_qa": "answer",
        "music_transcription": "notes",
    }[task]


def valid_timing(row: dict, duration: float) -> bool:
    start, end = row["start_s"], row["end_s"]
    return (
        type(start) in (int, float)
        and type(end) in (int, float)
        and 0 <= start < end <= duration + TIMING_EPSILON
    )


def valid_answer(value: object, case: dict, key: str) -> bool:
    if key in {"text", "answer", "choice", "class"}:
        if not isinstance(value, str):
            return False
        if key in {"choice", "class"}:
            return value in case["options"]
        return key == "text" or bool(value.strip())

    if not isinstance(value, list):
        return False
    fields = (
        {"class", "start_s", "end_s"}
        if key == "events"
        else {"pitch_midi", "start_s", "end_s", "voice"}
    )
    for row in value:
        if (
            not isinstance(row, dict)
            or row.keys() != fields
            or not valid_timing(row, case["duration_s"])
        ):
            return False
        if key == "events":
            if not isinstance(row["class"], str) or row["class"] not in case["options"]:
                return False
        elif not (
            type(row["pitch_midi"]) is int
            and 0 <= row["pitch_midi"] <= 127
            and isinstance(row["voice"], str)
            and row["voice"].strip()
        ):
            return False
    return True


def parse_answer(case: dict, response: dict, key: str) -> tuple[str, object]:
    if response["status"] != "ok":
        return "response_error", None
    text = response.get("answer_text")
    if text is None or (isinstance(text, str) and not text.strip()):
        return "empty_answer", None
    if not isinstance(text, str):
        return "invalid_json", None
    try:
        obj = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return "invalid_json", None
    if not isinstance(obj, dict) or obj.keys() != {key} or not valid_answer(obj[key], case, key):
        return "invalid_schema", None
    return "valid", obj[key]


def normalize_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "").replace("'", "")
    return "".join(
        char if char.isalnum() or unicodedata.category(char).startswith("M") else " " for char in text
    ).split()


def ratio(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def temporal_counts(
    reference: list[dict], prediction: list[dict], label: str, onset: float, offset: float | None
) -> dict:
    eligible = []
    for ref in reference:
        offset_limit = (
            None if offset is None else max(offset, OFFSET_FRACTION * (ref["end_s"] - ref["start_s"]))
        )
        eligible.append(
            [
                i
                for i, pred in enumerate(prediction)
                if ref[label] == pred[label]
                and abs(ref["start_s"] - pred["start_s"]) <= onset + TIMING_EPSILON
                and (
                    offset_limit is None
                    or abs(ref["end_s"] - pred["end_s"]) <= offset_limit + TIMING_EPSILON
                )
            ]
        )

    matched = {}

    def augment(ref_index: int, visited: set[int]) -> bool:
        for guess in eligible[ref_index]:
            if guess in visited:
                continue
            visited.add(guess)
            if guess not in matched or augment(matched[guess], visited):
                matched[guess] = ref_index
                return True
        return False

    tp = sum(augment(i, set()) for i in range(len(reference)))
    return {"tp": tp, "fp": len(prediction) - tp, "fn": len(reference) - tp}


def with_detection_rates(counts: dict) -> dict:
    tp, fp, fn = (counts[k] for k in COUNT_FIELDS)
    return {
        **counts,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def sum_counts(rows, fields) -> dict:
    total = dict.fromkeys(fields, 0)
    for row in rows:
        for key in fields:
            total[key] += row[key]
    return total


def sed_score(reference: list[dict], prediction: list[dict], valid: bool) -> dict:
    refs, preds = defaultdict(list), defaultdict(list)
    for event in reference:
        refs[event["class"]].append(event)
    for event in prediction:
        preds[event["class"]].append(event)
    by_class = {
        label: temporal_counts(refs[label], preds[label], "class", SED_ONSET_S, SED_ONSET_S)
        for label in sorted(refs.keys() | preds.keys())
    }
    counts = sum_counts(by_class.values(), COUNT_FIELDS)
    return {
        "micro": with_detection_rates(counts),
        "by_class": by_class,
        "exact": valid and counts["fp"] == counts["fn"] == 0,
    }


def score_case(case: dict, response: dict) -> dict:
    key = answer_key(case)
    parse_status, answer = parse_answer(case, response, key)
    reference = case["gt"][key]
    subtask = case.get("stratum", case.get("language"))
    if key == "text":
        if subtask not in {"en", "zh"}:
            raise ValueError(f"{case['id']}: expected 'en' or 'zh' ASR stratum")
        score = score_transcript(reference, answer or "", subtask)
    elif key == "events":
        score = sed_score(reference, answer or [], parse_status == "valid")
    elif key == "notes":
        score = {
            "pitch_onset": with_detection_rates(
                temporal_counts(reference, answer or [], "pitch_midi", MUSIC_ONSET_S, None)
            ),
            "pitch_onset_offset": with_detection_rates(
                temporal_counts(reference, answer or [], "pitch_midi", MUSIC_ONSET_S, MUSIC_ONSET_S)
            ),
        }
    else:
        if key == "answer" and answer is not None:
            answer, reference = normalize_words(answer), normalize_words(reference)
        score = {"correct": parse_status == "valid" and reference == answer}
        if key == "class":
            subtask = reference
    return {
        "index": case["index"],
        "case_id": case["id"],
        "task": case["task"],
        "stratum": subtask,
        "pair_id": case.get("pair_id"),
        "pair_member": case.get("pair_member"),
        "question_mode": case.get("question_mode"),
        "response_status": response["status"],
        "finish_reason": response.get("finish_reason"),
        "parse_status": parse_status,
        "score": score,
    }


def by_stratum(rows: list[dict]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["stratum"]].append(row["score"])
    return grouped


def accuracy(values: list[bool]) -> dict:
    correct = sum(values)
    return {"count": len(values), "correct": correct, "accuracy": ratio(correct, len(values))}


def summarize_task(task: str, rows: list[dict]) -> dict:
    scores = [row["score"] for row in rows]
    strata = by_stratum(rows)
    if task == "asr":
        return aggregate_asr(scores)
    if task == "speech_qa":
        pairs = defaultdict(list)
        for row in rows:
            if row["pair_id"]:
                pairs[row["pair_id"]].append(row)
        complete = [
            pair
            for pair in pairs.values()
            if len(pair) == 2 and {r["pair_member"] for r in pair} == {"A", "B"}
        ]
        return {
            "individual": accuracy([score["correct"] for score in scores]),
            "complete_pairs": accuracy(
                [all(row["score"]["correct"] for row in pair) for pair in complete]
            ),
            "incomplete_pair_count": len(pairs) - len(complete),
        }
    if task == "event_detection":
        labels = sorted({label for score in scores for label in score["by_class"]})
        classes = {
            label: with_detection_rates(
                sum_counts(
                    (score["by_class"][label] for score in scores if label in score["by_class"]),
                    COUNT_FIELDS,
                )
            )
            for label in labels
        }
        return {
            "micro": with_detection_rates(sum_counts((s["micro"] for s in scores), COUNT_FIELDS)),
            "macro_f1": ratio(sum(c["f1"] for c in classes.values()), len(classes)),
            "by_class": classes,
            "exact_clips": accuracy([score["exact"] for score in scores]),
        }
    if task == "music_transcription":

        def summarize_music(group):
            return {
                "cases": len(group),
                **{
                    metric: with_detection_rates(
                        sum_counts((score[metric] for score in group), COUNT_FIELDS)
                    )
                    for metric in ("pitch_onset", "pitch_onset_offset")
                },
            }

        return {
            **summarize_music(scores),
            "by_voice_count": {name: summarize_music(group) for name, group in sorted(strata.items())},
        }
    breakdown = {
        name: accuracy([score["correct"] for score in group]) for name, group in sorted(strata.items())
    }
    overall = accuracy([score["correct"] for score in scores])
    if task == "event_classification":
        return {
            "overall": overall,
            "by_reference_label": breakdown,
            "macro_recall": ratio(sum(row["accuracy"] for row in breakdown.values()), len(breakdown)),
        }
    question_types = defaultdict(list)
    for row in rows:
        name = "spoken_mcq" if row.get("question_mode") == "spoken_mcq" else row["stratum"]
        question_types[name].append(row["score"]["correct"])
    types = {name: accuracy(values) for name, values in sorted(question_types.items())}
    rates = [types[name]["accuracy"] for name in ("yes_no", "one_word", "spoken_mcq") if name in types]
    return {
        "overall": overall,
        "by_stratum": breakdown,
        "by_question_type": types,
        "three_type_macro_accuracy": sum(rates) / 3 if len(rates) == 3 else None,
    }


def formal_task_score(task: str, cases: list[dict], rows: list[dict], metrics: dict) -> dict:
    """Fixed full-task score; partial metrics remain available for diagnosis."""
    missing = sorted({c["id"] for c in cases} - {r["case_id"] for r in rows})
    expected = COUNTS[code(cases[0])]
    complete = len(cases) == expected and not missing
    rate = None
    if complete:
        if task == "asr":
            complete = Counter(c["language"] for c in cases) == {"en": 28, "zh": 22}
            rate = metrics["score"] / 100 if metrics["score"] is not None else None
        elif task == "speech_qa":
            complete = (
                metrics["complete_pairs"]["count"] == 34 and metrics["incomplete_pair_count"] == 0
            )
            rate = metrics["complete_pairs"]["accuracy"]
        elif task == "event_classification":
            complete = len(metrics["by_reference_label"]) == 10
            rate = metrics["macro_recall"]
        elif task == "event_detection":
            rate = metrics["micro"]["f1"]
        elif task == "audio_qa":
            complete = {k: v["count"] for k, v in metrics["by_question_type"].items()} == {
                "yes_no": 27,
                "one_word": 16,
                "spoken_mcq": 7,
            }
            rate = metrics["three_type_macro_accuracy"]
        elif task == "music_transcription":
            complete = Counter(c["stratum"] for c in cases) == {"mono": 25, "duo": 25}
            rate = metrics["pitch_onset"]["f1"]
    return {
        "complete": complete,
        "task_score": 100 * rate if complete and rate is not None else None,
        "expected_cases": expected,
        "manifest_cases": len(cases),
        "processed_cases": len(rows),
        "unrecorded_case_ids": missing,
        "valid_output_rate": sum(r["parse_status"] == "valid" for r in rows) / expected
        if complete
        else None,
    }


def evaluate(cases, outputs, model):
    task = cases[0]["task"]
    rows = []
    for case in cases:
        path = output_path(outputs, model, case)
        if path is not None:
            rows.append(score_case(case, read_record(path, model, case)))
    metrics = summarize_task(task, rows) if rows else {}
    summary = formal_task_score(task, cases, rows, metrics)
    return {**summary, "protocol": SCORING_VERSION, "metrics": metrics, "cases": rows}
