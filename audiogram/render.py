"""The 16 kHz AudioGram renderer. Never import a candidate as a module."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .tasks import code, output_path, read_record, stem

RENDERER = "griffin-lim-128-v1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    Path(f.name).replace(path)


def limits(fields):
    if "duration_s" not in fields:
        return 200, 1500
    n = round(float(fields["duration_s"]) * 250) + 1
    if not 200 <= n <= 7501:
        raise ValueError("Duration must fit 200–7501 frames")
    return n, n


class InvalidProgram(ValueError):
    pass


def render(program, case, target):
    import numpy as np
    import soundfile as sf
    import torch

    low, high = limits(case["input"])
    timeout = 90 if code(case) in ("tta", "ttm", "s2i") else 25
    with tempfile.TemporaryDirectory() as tmp:
        grid = Path(tmp) / "grid.npy"
        cmd = [
            sys.executable,
            "-I",
            str(Path(__file__).with_name("_draw.py")),
            str(program.resolve()),
            str(grid),
            str(low),
            str(high),
        ]
        try:
            result = subprocess.run(
                cmd,
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=timeout,
                env={"PATH": os.defpath, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
        except subprocess.TimeoutExpired as e:
            raise InvalidProgram("Drawing timed out") from e
        if result.returncode:
            error = result.stderr.decode(errors="replace").strip().splitlines()
            if result.returncode < 0 or any(
                "ModuleNotFoundError:" in line or "MemoryError" in line for line in error
            ):
                raise RuntimeError("Drawing worker failed. Check dependencies and memory.")
            raise InvalidProgram(error[-1][:300] if error else "No valid drawing")
        db = np.load(grid, allow_pickle=False)

    magnitude = torch.as_tensor(10.0 ** (db / 20.0), dtype=torch.float32)
    window = torch.hann_window(400)
    length = (magnitude.shape[1] - 1) * 64
    phase = torch.rand(magnitude.shape, generator=torch.Generator().manual_seed(0)) * (2 * torch.pi)
    spectrum = torch.polar(magnitude, phase)

    def inverse(spec):
        return torch.istft(spec, 1024, 64, win_length=400, window=window, length=length)

    previous = 0.0
    for _ in range(128):
        estimate = torch.stft(
            inverse(spectrum),
            1024,
            64,
            win_length=400,
            window=window,
            pad_mode="constant",
            return_complex=True,
        )
        update = estimate - (0.99 / 1.99) * previous
        spectrum = magnitude * update / update.abs().clamp_min(1e-8)
        previous = estimate
    wave = inverse(spectrum).numpy()
    if not np.isfinite(wave).all() or np.max(np.abs(wave)) <= 1e-7:
        raise InvalidProgram("Invalid or silent waveform")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Magnitude reference 100, followed by the benchmark gain of 0.25.
    sf.write(target, np.clip(wave * 25.0, -0.999, 0.999), 16000, subtype="PCM_16")


def candidate(case, outputs, model, work, *, build=False):
    """An explicit failed attempt scores zero. Missing outputs remain incomplete."""
    path = output_path(outputs, model, case)
    folder = stem(work, model, case)
    if not path:
        return folder, {"status": "missing_output"}
    if path.suffix == ".json":
        return folder, {"status": read_record(path, model, case)["status"]}
    receipt = folder / "render.json"
    wav = folder / "audio.wav"
    identity = {
        "id": case["id"],
        "program": digest(path),
        "renderer": RENDERER,
        "frames": list(limits(case["input"])),
    }
    if receipt.exists():
        prior = json.loads(receipt.read_bytes())
        if all(prior.get(k) == v for k, v in identity.items()):
            if prior["status"] == "render_failed" and not build:
                return folder, prior
            if prior["status"] == "ok" and wav.exists() and digest(wav) == prior["audio_sha256"]:
                return folder, prior
    if not build:
        return folder, {"status": "needs_render"}
    try:
        render(path, case, wav)
        row = {**identity, "status": "ok", "audio_sha256": digest(wav)}
    except InvalidProgram as exc:
        row = {**identity, "status": "render_failed", "reason": str(exc)}
    write_json(receipt, row)
    return folder, row
