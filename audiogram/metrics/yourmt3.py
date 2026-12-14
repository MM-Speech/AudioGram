"""YourMT3+ YPTF.MoE+Multi (noPS) transcription."""

import hashlib
import sys
from pathlib import Path

EXPERIMENT = "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
CHECKPOINT_SHA256 = "ae38e415c79efd5592dcb9b658cdb99ddb11d4c4e1eaa364cab04a052473fc25"
MODEL_ARGS = (
    f"{EXPERIMENT}@last.ckpt",
    "-p",
    "2024",
    "-tk",
    "mc13_full_plus_256",
    "-dec",
    "multi-t5",
    "-nl",
    "26",
    "-enc",
    "perceiver-tf",
    "-sqr",
    "1",
    "-ff",
    "moe",
    "-wf",
    "4",
    "-nmoe",
    "8",
    "-kmoe",
    "2",
    "-act",
    "silu",
    "-epe",
    "rope",
    "-rp",
    "1",
    "-ac",
    "spec",
    "-hop",
    "300",
    "-atc",
    "1",
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tuple_cache_layer(layer):
    """Bridge YourMT3's per-layer tuple API to the shared Transformers cache."""
    import torch
    from transformers import DynamicCache, EncoderDecoderCache

    class Layer(layer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, layer_idx=0)

        def forward(self, hidden_states, *, past_key_value=None, use_cache=False, **kwargs):
            cross = kwargs.get("key_value_states") is not None
            cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
            slot = cache.cross_attention_cache if cross else cache.self_attention_cache
            if past_key_value:
                slot.update(*past_key_value, layer_idx=0)
                cache.is_updated[0] = cross
            offset = cache.self_attention_cache.get_seq_length()
            pos = torch.arange(offset, offset + hidden_states.size(1), device=hidden_states.device)
            out = super().forward(
                hidden_states,
                **kwargs,
                use_cache=use_cache,
                cache_position=pos,
                past_key_values=cache if use_cache or past_key_value else None,
            )
            present = (slot.layers[0].keys, slot.layers[0].values) if use_cache else None
            return out[0], present, *out[1:]

    return Layer


def load_model(source, model_dir, device, threads):
    sys.path[:0] = [str(source / "amt" / "src"), str(source)]
    import torch
    from config.config import shared_cfg
    from model import t5mod
    from model_helper import load_model_checkpoint
    from transformers.models.t5.modeling_t5 import (
        T5LayerCrossAttention,
        T5LayerSelfAttention,
    )

    t5mod.T5LayerSelfAttention = tuple_cache_layer(T5LayerSelfAttention)
    t5mod.T5LayerCrossAttention = tuple_cache_layer(T5LayerCrossAttention)
    torch.set_num_threads(threads)
    log_dir = model_dir / "logs"
    checkpoint = log_dir / "2024" / EXPERIMENT / "checkpoints" / "last.ckpt"
    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint digest differs from the frozen official noPS weights")
    shared_cfg["WANDB"]["save_dir"] = str(log_dir)
    shared_cfg["WANDB"].pop("cache_dir", None)
    model = load_model_checkpoint([*MODEL_ARGS, "-pr", "32", "-w", "0"], device="cpu")
    return model.to(device).eval()


def transcribe(model, path):
    import soundfile as sf
    import torch
    import torchaudio
    from utils.audio import slice_padded_array
    from utils.event2note import merge_zipped_note_events_and_ties_to_notes
    from utils.note2event import mix_notes

    wav, rate = sf.read(path, dtype="float32", always_2d=True)
    target_rate = model.audio_cfg["sample_rate"]
    frames = model.audio_cfg["input_frames"]
    mono = torch.from_numpy(wav.mean(axis=1, keepdims=True).T.copy())
    mono = torchaudio.functional.resample(mono, rate, target_rate)
    slices = slice_padded_array(mono.numpy(), frames, frames)
    audio_segments = torch.from_numpy(slices.astype("float32")).unsqueeze(1).to(model.device)
    with torch.inference_mode():
        predictions, _ = model.inference_file(bsz=8, audio_segments=audio_segments)

    starts = [frames * i / target_rate for i in range(len(audio_segments))]
    channels = []
    for channel in range(model.task_manager.num_decoding_channels):
        tokens = [batch[:, channel, :] for batch in predictions]
        bundles, _, _ = model.task_manager.detokenize_list_batches(tokens, starts, return_events=True)
        notes, _ = merge_zipped_note_events_and_ties_to_notes(bundles)
        channels.append(notes)
    return [
        {
            "program": int(note.program),
            "is_drum": bool(note.is_drum),
            "pitch": int(note.pitch),
            "onset": float(note.onset),
            "offset": float(note.offset),
        }
        for note in mix_notes(channels)
    ]
