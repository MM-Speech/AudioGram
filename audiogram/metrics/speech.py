"""Waveform quality and language-specific transcription."""

import math
from functools import cached_property
from pathlib import Path

from .audio import ScorerUnavailable, read_at_rate

RATE = 16000


class SeedTTSASR:
    def __init__(self, audio):
        self.audio = audio
        self.device = audio.config.get("tts_asr_device", "cpu")

    @cached_property
    def whisper(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        source = self.audio.path("tts_whisper")
        try:
            processor = WhisperProcessor.from_pretrained(source, local_files_only=True)
            model = WhisperForConditionalGeneration.from_pretrained(source, local_files_only=True)
        except OSError as exc:
            raise ScorerUnavailable(f"Cannot load Whisper large-v3 from {source}: {exc}") from exc
        return processor, model.to(self.device).eval()

    @cached_property
    def paraformer(self):
        from funasr import AutoModel

        source = str(self.audio.path("tts_paraformer"))
        return AutoModel(model=source, device=self.device, disable_update=True)

    def transcript(self, wav, lang):
        import torch

        if lang == "zh":
            with torch.inference_mode():
                result = self.paraformer.generate(input=str(wav), batch_size_s=300)
            if (
                not result
                or not isinstance(result[0], dict)
                or not isinstance(result[0].get("text"), str)
            ):
                raise ScorerUnavailable("Paraformer returned no transcription record")
            return result[0]["text"].strip()

        wave = read_at_rate(wav, RATE)
        processor, model = self.whisper
        long_form = len(wave) > processor.feature_extractor.n_samples
        fields = processor(
            wave,
            sampling_rate=RATE,
            return_tensors="pt",
            return_attention_mask=True,
            truncation=not long_form,
            padding="longest" if long_form else "max_length",
        )
        with torch.inference_mode():
            ids = model.generate(
                fields.input_features.to(device=self.device, dtype=model.dtype),
                attention_mask=fields.attention_mask.to(self.device),
                language="en",
                task="transcribe",
                return_timestamps=long_form,
            )
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


NISQA_METRICS = (
    "nisqa_mos",
    "nisqa_noisiness",
    "nisqa_discontinuity",
    "nisqa_coloration",
    "nisqa_loudness",
)


def score_audio(wave, utmos, dns, nisqa, *, device):
    import numpy as np
    import torch

    if not len(wave) or not np.isfinite(wave).all() or not np.any(wave):
        raise ValueError("Expected a nonempty, finite, non-silent waveform")
    signal = torch.as_tensor(wave, dtype=torch.float32)
    with torch.inference_mode():
        dns_scores = dns(signal, RATE, personalized=False, num_threads=2)
        nisqa_scores = nisqa(signal, RATE).tolist()
        # UTMOSv2 selects crops using NumPy's random generator.
        np.random.seed(42)
        mos = utmos.predict(
            data=signal,
            sr=RATE,
            predict_dataset="sarulab",
            device=device,
            num_repetitions=1,
            remove_silent_section=False,
            verbose=False,
        ).item()
    scores = {
        "dnsmos_bak": float(dns_scores.reshape(-1, 4)[0, 2]),
        **dict(zip(NISQA_METRICS, nisqa_scores, strict=True)),
        "utmosv2": float(mos),
    }
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError("A quality estimator returned a non-finite value")
    return scores


def make_quality_scorer(dnsmos_dir, nisqa_dir, utmos_checkpoint, *, device="cpu"):
    import torchmetrics.functional.audio.dnsmos as dns
    import torchmetrics.functional.audio.nisqa as nisqa
    import utmosv2

    dns.DNSMOS_DIR = str(Path(dnsmos_dir).resolve())
    nisqa.NISQA_DIR = str(Path(nisqa_dir).resolve())
    model = utmosv2.create_model(
        checkpoint_path=utmos_checkpoint, config="fusion_stage3", fold=0, device="cpu"
    ).eval()

    def measure(path):
        return score_audio(
            read_at_rate(path, RATE),
            model,
            dns.deep_noise_suppression_mean_opinion_score,
            nisqa.non_intrusive_speech_quality_assessment,
            device=device,
        )

    return measure
