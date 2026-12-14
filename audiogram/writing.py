"""Writing scores are computed per recording before averaging over the full task."""

import json
import math
from pathlib import Path
from statistics import fmean

from .render import candidate, write_json
from .tasks import COUNTS, code

# Mean unmatched and matched CLAP similarities on the calibration set.
CLAP_BOUNDS = (0.0856389563716948, 0.5929807433485985)


def scale(value, low=0, high=1):
    if not math.isfinite(value):
        raise ValueError("Expected a finite measurement")
    return min(1.0, max(0.0, (value - low) / (high - low)))


def score_case(case, metrics):
    """Convert raw measurements to points. Each axis contributes 50 points."""
    task = code(case)
    m = metrics
    if task in ("tts", "itts"):
        weights = (15, 15, 20) if task == "tts" else (10, 10, 15)
        quality = {
            k: w * scale(m[k], 0, 5) for k, w in zip(("dnsmos_bak", "nisqa_mos", "utmosv2"), weights)
        }
        adherence = {"accuracy": (50 if task == "tts" else 30) * scale(1 - m["error_rate"])}
        if task == "itts":
            from .metrics.controls import TIERS

            tier = m["control"]["tier"]
            if tier is None:
                return {"status": "needs_review", "score": None}
            quality["expressive"] = 15 * scale(m["score_expressive"])
            adherence["control"] = TIERS[tier]
    elif task == "svs":
        quality = {"ce": 25 * scale(m["ce"], 1, 10), "singmos": 25 * scale(m["singmos"], 1, 5)}
        adherence = {
            "lyrics": 20 * scale(1 - m["lyric_cer"]),
            "pitch": 20 * scale(m["raw_pitch_accuracy"]),
            "voice_gender": 10.0 * (case["input"]["voice_gender"] == m["voice_evidence"]["predicted"]),
        }
    elif task in ("tta", "ttm", "s2i"):
        quality = {"pq": 30 * scale(m["pq"], 1, 10)}
        if task == "tta":
            quality["pam"] = 20 * scale(m["pam"])
            adherence = {"clap": 15 * scale(m["clap_cosine"], *CLAP_BOUNDS)}
        else:
            quality["ce"] = 20 * scale(m["ce"], 1, 10)
            if task == "ttm":
                adherence = {"muq": 20 * scale(m["muq_cosine"])}
            else:
                adherence = {
                    "instrument_note": 20 * scale(m["instrument_note_f1"]["f1"]),
                    "pitch_onset": 15 * scale(m["pitch_onset_f1"]["f1"]),
                    "instrument_coverage": 15 * scale(m["instrument_coverage"]["recall"]),
                }
        if task in ("tta", "ttm"):
            checks = case["rubric"]["adherence"][1:]
            for item, p in zip(checks, m["probabilities"], strict=True):
                if not 0 <= p <= 1:
                    raise ValueError("Invalid checklist probability")
                adherence[item["key"]] = item["points"] * p
    else:
        raise ValueError(task)
    q, a = math.fsum(quality.values()), math.fsum(adherence.values())
    return {
        "status": "ok",
        "quality_50": q,
        "adherence_50": a,
        "components": quality | adherence,
        "score": q + a,
    }


def evaluate(cases, outputs, model, work, config=None):
    """Use trusted measurements from work. Only the render command runs submitted code."""
    from .metrics.controls import json_sha256

    task = code(cases[0])
    rows = []
    pending = []
    for case in cases:
        folder, receipt = candidate(case, outputs, model, work)
        status = receipt["status"]
        row = {"id": case["id"], "index": case["index"], "status": status, "score": None}
        rows.append(row)
        if status in ("invalid_output", "render_failed"):
            row.update(quality_50=0.0, adherence_50=0.0, score=0.0)
            if "reason" in receipt:
                row["reason"] = receipt["reason"]
        elif status == "ok":
            key = {
                "id": case["id"],
                "audio_sha256": receipt["audio_sha256"],
                "case_sha256": json_sha256(case),
            }
            path = folder / "metrics.json"
            cached = json.loads(path.read_bytes()) if path.is_file() else {}
            if cached.get("key") == key:
                row["metrics"] = cached["metrics"]
            pending.append((row, case, (folder / "audio.wav").resolve(), path, key))
    scorers = None
    if config is not None and pending:
        from .metrics.backend import AudioScorers

        config = Path(config)
        scorers = AudioScorers(task, json.loads(config.read_bytes()), config.parent)
        waves = [wav for row, _, wav, _, _ in pending if "metrics" not in row]
        if waves:
            scorers.prepare(waves)

    for row, case, wav, path, key in pending:
        metrics = row.get("metrics")
        if metrics is None:
            if scorers is None:
                row["status"] = "needs_measurement"
                continue
            metrics = scorers.measure(case, wav, key["audio_sha256"])
            write_json(path, {"key": key, "metrics": metrics})
        elif task == "itts" and scorers and "instruct_tts_reviews" in scorers.config:
            control = metrics["control"]
            review_key = case["id"], key["audio_sha256"], control["control_sha256"]
            if review_key in scorers.aps.reviews:
                metrics["control"] = scorers.aps.score(
                    case, wav, case["input"]["language"], key["audio_sha256"]
                )
                write_json(path, {"key": key, "metrics": metrics})
        row.update(score_case(case, metrics), metrics=metrics)
    expected = COUNTS[task]
    complete = len({r["id"] for r in rows}) == len(rows) == expected and all(
        r["score"] is not None for r in rows
    )
    means = {
        k: fmean(r[k] for r in rows) if complete else None
        for k in ("quality_50", "adherence_50", "score")
    }
    return {
        "complete": complete,
        "task_score": means.pop("score"),
        "metrics": means,
        "expected_cases": expected,
        "processed_cases": sum(r["score"] is not None for r in rows),
        "cases": rows,
    }
