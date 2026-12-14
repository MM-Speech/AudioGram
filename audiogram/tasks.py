"""One task vocabulary and file layout for the AudioGram dataset and submissions."""

import json
import re
from pathlib import Path

WRITING = {
    "tts": "tts",
    "itts": "instruct_tts",
    "tta": "tta",
    "ttm": "text_to_music",
    "s2i": "score_to_instrument",
    "svs": "svs",
}
READING = {
    "asr": "asr",
    "sqa": "speech_qa",
    "sec": "event_classification",
    "sed": "event_detection",
    "aqa": "audio_qa",
    "mt": "music_transcription",
}
TASKS = WRITING | READING
COUNTS = {task: 68 if task == "sqa" else 50 for task in TASKS}
_CODES = {v: k for k, v in TASKS.items()}


def code(case):
    return _CODES[case["task"]]


def load_cases(root, task):
    """Load a complete manifest. Use index for filenames and id for identity."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}")
    path = Path(root) / "audio_bench" / task / "manifest.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = {f"{i:03}" for i in range(1, COUNTS[task] + 1)}
    if (
        len(cases) != len(expected)
        or {c["index"] for c in cases} != expected
        or len({c["id"] for c in cases}) != len(cases)
    ):
        raise ValueError(f"{path}: expected {len(expected)} unique cases with consecutive indices")
    for c in cases:
        if c["task"] != TASKS[task] or not c["id"]:
            raise ValueError(f"{path}: incorrect task or missing id")
        if task in READING:
            csv = f"audio_bench/{task}/text/{task}#{c['index']}.csv"
            if c["csv_path"] != csv or c["prompt"]["user_text"].count("{{csv}}") != 1:
                raise ValueError(f"Invalid text input for {c['id']}")
    return sorted(cases, key=lambda c: c["index"])


def messages(root, case):
    """Build the published text-only request. No answers, rubric or reference media."""
    prompt = case["prompt"]
    text = prompt["user_text"]
    task = code(case)
    if task in READING:
        csv = Path(root) / "audio_bench" / task / "text" / f"{task}#{case['index']}.csv"
        text = text.replace("{{csv}}", csv.read_text(encoding="utf-8").strip())
    return [{"role": "system", "content": prompt["system_text"]}, {"role": "user", "content": text}]


def stem(outputs, model, case):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model) or not re.fullmatch(
        r"[0-9]{3}", case["index"]
    ):
        raise ValueError("Expected a model slug and a three-digit index")
    task = code(case)
    return Path(outputs) / task / model / f"{task}#{model}#{case['index']}"


def output_path(outputs, model, case):
    prefix = stem(outputs, model, case)
    found = [Path(f"{prefix}.{ext}") for ext in ("py", "json") if Path(f"{prefix}.{ext}").is_file()]
    if len(found) > 1:
        raise ValueError(f"Conflicting .py and .json for {prefix}")
    if found and code(case) in READING and found[0].suffix != ".json":
        raise ValueError(f"Reading expects JSON for {prefix}")
    return found[0] if found else None


def read_record(path, model, case):
    row = json.loads(path.read_text(encoding="utf-8"))
    for key, value in (
        ("id", case["id"]),
        ("case_id", case["id"]),
        ("index", case["index"]),
        ("model", model),
        ("task", case["task"]),
    ):
        if row.get(key) != value:
            raise ValueError(f"{path}: mismatched {key}")
    if code(case) in READING:
        if (
            row["representation"] != "text"
            or row["prompt_style"] != "transform"
            or row["status"] not in {"ok", "error", "invalid_output"}
        ):
            raise ValueError(f"{path}: invalid Reading record")
    elif row["status"] not in {"invalid_output", "render_failed"}:
        raise ValueError(f"{path}: expected a Writing failure record")
    return row


def save_response(outputs, model, case, text, *, status="ok", finish_reason=None):
    """Store assistant content without overwriting an existing submission."""
    prefix = stem(outputs, model, case)
    if output_path(outputs, model, case):
        raise FileExistsError(prefix)
    if status not in {"ok", "error", "invalid_output"} or not isinstance(text, str):
        raise ValueError("Expected a response string and status ok, error or invalid_output")
    row = {k: case[k] for k in ("index", "id", "task")}
    row.update(
        case_id=case["id"], model=model, status=status, answer_text=text, finish_reason=finish_reason
    )
    if code(case) in READING:
        from .reading import answer_key, parse_answer

        row.update(representation="text", prompt_style="transform")
        row["parse_status"] = parse_answer(case, row, answer_key(case))[0]
    elif status == "ok" and text.strip():
        fence = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)```", text.strip(), re.DOTALL)
        program = fence[1] if fence else text
        path = Path(f"{prefix}.py")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(program.rstrip() + "\n")
        return path
    else:
        row.update(status="invalid_output", score=0)
    path = Path(f"{prefix}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return path
