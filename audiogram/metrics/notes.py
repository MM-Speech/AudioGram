"""Validate reference or predicted events before scoring."""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def _number(row, name):
    value = row[name]
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def validate_notes(notes, *, offset=False, instrument=False):
    if not isinstance(notes, list):
        raise TypeError("Notes must be a JSON array")
    for n in notes:
        if not isinstance(n, dict):
            raise TypeError("Expected a note object")
        pitch = _number(n, "pitch")
        if int(pitch) != pitch or not 0 <= pitch <= 127 or _number(n, "onset") < 0:
            raise ValueError("Invalid MIDI pitch or negative onset")
        if offset and not _number(n, "offset") > n["onset"]:
            raise ValueError("Note offset must follow onset")
        if instrument and (not isinstance(n.get("instrument"), str) or not n["instrument"].strip()):
            raise ValueError("Note needs an instrument label")
    return notes


def _score(gold, predicted, predicate):
    if not gold:
        raise ValueError("Benchmark clips require at least one reference event")
    tp = 0
    if predicted:
        valid = np.array([[predicate(g, p) for p in predicted] for g in gold], dtype=np.int8)
        rows, cols = linear_sum_assignment(valid, maximize=True)
        tp = int(valid[rows, cols].sum())
    fp, fn = len(predicted) - tp, len(gold) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn)}


def note_score(gold, predicted, *, offset=False, instrument=False):
    validate_notes(gold, offset=offset, instrument=instrument)
    validate_notes(predicted, offset=offset, instrument=instrument)

    def matches(a, b):
        return (
            a["pitch"] == b["pitch"]
            and abs(a["onset"] - b["onset"]) <= 0.05 + 1e-9
            and (not instrument or a["instrument"] == b["instrument"])
            and (
                not offset
                or abs(a["offset"] - b["offset"]) <= max(0.05, 0.2 * (a["offset"] - a["onset"])) + 1e-9
            )
        )

    return _score(gold, predicted, matches)


# Map the frozen task vocabulary from General MIDI programs (zero based).
# Keep other programs as distinct labels so their notes still count as insertions.
PROGRAM_LABELS = {
    0: "piano",
    1: "piano",
    3: "piano",
    6: "piano",
    7: "piano",
    24: "acoustic guitar",
    25: "acoustic guitar",
    40: "violin",
    41: "viola",
    42: "cello",
    43: "double bass",
    56: "trumpet",
    57: "trombone",
    58: "tuba",
    60: "French horn",
    64: "saxophone",
    65: "saxophone",
    66: "saxophone",
    67: "saxophone",
    68: "oboe",
    70: "bassoon",
    71: "clarinet",
    73: "flute",
}


def decode_programs(notes):
    """Convert raw YourMT3+ events to the benchmark's instrument labels."""
    return [
        {
            **note,
            "instrument": "drums"
            if note["is_drum"]
            else PROGRAM_LABELS.get(note["program"], f"midi-program-{note['program']}"),
        }
        for note in notes
    ]


def adherence_evidence(gold, predicted):
    strict = note_score(gold, predicted, instrument=True, offset=True)
    pitch = note_score(gold, predicted)
    target = {note["instrument"] for note in gold}
    found = {note["instrument"] for note in predicted}
    covered = target & found
    return {
        "instrument_note_f1": strict,
        "pitch_onset_f1": pitch,
        "instrument_coverage": {
            "hits": len(covered),
            "target_count": len(target),
            "recall": len(covered) / len(target),
            "target": sorted(target),
            "detected": sorted(found),
            "matched": sorted(covered),
            "missing": sorted(target - found),
            "extra": sorted(found - target),
        },
    }
