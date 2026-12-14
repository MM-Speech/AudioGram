"""Load the measurement models for one task on demand."""

import sys
from functools import cached_property
from pathlib import Path

import numpy as np

from .audio import RATE, ScorerUnavailable, read_at_rate
from .controls import APSScorer
from .rosvot import RosvotNotes
from .speech import SeedTTSASR, make_quality_scorer


class AudioScorers:
    def __init__(self, task, config, base):
        self.task = task
        self.config = config
        self.base = Path(base).resolve()
        self.asr = SeedTTSASR(self)
        self.aps = APSScorer(self, self.asr)
        self.expressive = {}

    def path(self, name):
        if name not in self.config:
            raise ScorerUnavailable(f"Scorer configuration requires {name}")
        path = self.base / self.config[name]
        if not path.exists():
            raise ScorerUnavailable(f"Missing {name}: {path}")
        return path

    def source(self, name):
        sys.path.insert(0, str(self.path(name)))

    @cached_property
    def quality(self):
        self.source("utmosv2_source")
        return make_quality_scorer(
            self.path("tts_dnsmos_dir"),
            self.path("tts_nisqa_dir"),
            self.path("tts_utmos_checkpoint"),
            device=self.config.get("tts_quality_device", "cpu"),
        )

    @cached_property
    def muq(self):
        from .muq import MuQSimilarity

        return MuQSimilarity(self.path("muq_checkpoint"), self.config.get("muq_device"))

    @cached_property
    def pam(self):
        from .audio_judge import PAMQuality

        self.source("pam_source")
        return PAMQuality(self.path("pam_checkpoint"))

    @cached_property
    def audio_judge(self):
        from .audio_judge import ChecklistJudge

        self.source("judge_source")
        return ChecklistJudge(
            self.path("judge_checkpoint"),
            dtype="bfloat16" if self.task == "tta" else "float32",
            device_map=self.config.get("judge_device_map", "auto"),
        )

    @cached_property
    def sound_clap(self):
        from .audio_judge import Clap

        return Clap(self.path("clap"))

    def clap(self, path, description):
        import torch

        scorer = self.sound_clap
        sr = 48000
        wave = read_at_rate(path, sr)
        scores, weights = [], []
        size = 10 * sr
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError("Expected finite, nonempty audio for CLAP")
        text = scorer.processor.tokenizer([description], padding=True, return_tensors="pt")
        for start in range(0, len(wave), size):
            chunk = wave[start : start + size]
            features = scorer.processor.feature_extractor(
                [np.pad(chunk, (0, size - len(chunk)))],
                sampling_rate=sr,
                return_tensors="pt",
            )
            with torch.inference_mode():
                features = scorer.model(**features, **text)
                cosine = torch.nn.functional.cosine_similarity(
                    features.audio_embeds, features.text_embeds
                ).item()
            scores.append(cosine)
            weights.append(len(chunk))
        return float(np.average(scores, weights=weights))

    @cached_property
    def aesthetic_predictor(self):
        from audiobox_aesthetics.infer import initialize_predictor

        checkpoint = self.path("aesthetics_checkpoint")
        if checkpoint.is_dir() or checkpoint.suffix == ".safetensors":
            import torch
            from audiobox_aesthetics.infer import (
                AXES_NAME,
                AesMultiOutput,
                AesPredictor,
                Normalize,
            )

            snapshot = checkpoint if checkpoint.is_dir() else checkpoint.parent
            if (
                not (snapshot / "config.json").is_file()
                or not (snapshot / "model.safetensors").is_file()
            ):
                raise ScorerUnavailable(f"Expected an AudioBox Hugging Face snapshot in {snapshot}")
            if checkpoint.is_file() and not checkpoint.samefile(snapshot / "model.safetensors"):
                raise ValueError("Configured AudioBox file does not match the snapshot weights")

            class LocalSnapshotPredictor(AesPredictor):
                def setup_model(self):
                    device = (
                        "cuda"
                        if torch.cuda.is_available()
                        else "mps"
                        if torch.backends.mps.is_available()
                        else "cpu"
                    )
                    self.device = torch.device(device)
                    self.model = (
                        AesMultiOutput.from_pretrained(str(snapshot), local_files_only=True)
                        .to(self.device)
                        .eval()
                    )
                    self.target_transform = {
                        axis: Normalize(**self.model.target_transform[axis]) for axis in AXES_NAME
                    }

            return LocalSnapshotPredictor(str(snapshot))
        return initialize_predictor(ckpt=str(checkpoint))

    def aesthetic(self, path):
        import torch

        wave = torch.as_tensor(read_at_rate(path, RATE), dtype=torch.float32)[None, :]
        row = self.aesthetic_predictor.forward([{"path": wave, "sample_rate": RATE}])[0]
        ce, pq = float(row["CE"]), float(row["PQ"])
        return {"ce": ce, "pq": pq}

    @cached_property
    def svs_rosvot(self):
        return RosvotNotes(self.path("svs_rosvot_repo"))

    @cached_property
    def svs_voice_gender(self):
        from .singing_gender import SingingGender

        return SingingGender(self.path("svs_gender_essentia"))

    @cached_property
    def svs_mos_model(self):
        from .singing_quality import load_model

        return load_model(
            self.path("svs_singmos_repo"),
            self.path("svs_singmos_weights"),
            self.path("svs_singmos_cache"),
        )

    def singmos(self, wave):
        import torch

        with torch.inference_mode():
            audio = torch.from_numpy(np.asarray(wave, dtype=np.float32))[None]
            return float(self.svs_mos_model(audio, torch.tensor([audio.shape[-1]])).item())

    @cached_property
    def instrument_model(self):
        from .yourmt3 import load_model

        return load_model(self.path("yourmt3_source"), self.path("yourmt3_model_dir"), "cpu", 4)

    def prepare(self, waves):
        """Run file-based models once for a batch of uncached recordings."""
        if self.task == "itts":
            from .deear import predict

            self.expressive = predict(self, waves)
            if set(self.expressive) != set(waves):
                raise ScorerUnavailable("Incomplete DeEAR results")
        elif self.task == "svs":
            self.svs_rosvot.transcribe(waves)

    def speech(self, case, wav, audio_hash):
        from ..text import error_counts, language

        fields = case["input"]
        lang = language(fields["language"])
        heard = self.asr.transcript(wav, lang)
        result = {**self.quality(wav), "transcript": heard, **error_counts(fields["text"], heard, lang)}
        if self.task == "itts":
            result.update(self.expressive[wav], control=self.aps.score(case, wav, lang, audio_hash))
        return result

    def checklist(self, case, wav):
        description = case["input"]["description"]
        result = self.aesthetic(wav)
        if self.task == "tta":
            result.update(pam=self.pam.score(wav), clap_cosine=self.clap(wav, description))
        else:
            result.update(muq_cosine=self.muq.cosine(wav, description))

        questions = []
        for item in case["rubric"]["adherence"][1:]:
            dimension = item.get("dimension") or ("目标声源" if item["key"] == "source" else "事件细节")
            questions.append({"dimension": dimension, "question": item["question"]})
        result["probabilities"] = self.audio_judge.probabilities(wav, questions)
        return result

    def instrument(self, case, wav):
        from .notes import adherence_evidence, decode_programs
        from .yourmt3 import transcribe

        prediction = decode_programs(transcribe(self.instrument_model, wav))
        scores = adherence_evidence(case["input"]["notes"], prediction)
        return {**self.aesthetic(wav), **scores, "notes": prediction}

    def singing(self, case, wav):
        from ..text import language
        from .audio import pitch_track
        from .rosvot import score_notes
        from .singing import lyric_errors, whisper_transcript

        fields = case["input"]
        lang = language(fields["language"])
        wave = read_at_rate(wav, RATE)
        transcript = whisper_transcript(*self.asr.whisper, wave, lang)
        lyric = lyric_errors(fields["lyrics"], transcript, lang)
        pitch = score_notes(fields["notes"], self.svs_rosvot.transcribe([wav])[0], len(wave))
        gender = self.svs_voice_gender.predict(wave, pitch_track(wave))
        return {
            "ce": self.aesthetic(wav)["ce"],
            "singmos": self.singmos(wave),
            "transcript": transcript,
            "lyric_cer": lyric["cer"],
            "raw_pitch_accuracy": pitch["rpa"],
            "pitch_evidence": pitch,
            "voice_evidence": gender,
        }

    def measure(self, case, wav, audio_hash):
        if self.task in ("tts", "itts"):
            return self.speech(case, wav, audio_hash)
        if self.task in ("tta", "ttm"):
            return self.checklist(case, wav)
        if self.task == "s2i":
            return self.instrument(case, wav)
        if self.task == "svs":
            return self.singing(case, wav)
        raise ValueError(self.task)
