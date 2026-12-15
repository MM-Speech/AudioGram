<h1 align="center">AudioGram</h1>
<h3 align="center">Can Text-LLMs Directly Read and Write Audio?<br>A Cross-Domain Auditory Check-up for Frontier Models</h3>

<p align="center">
  Changhao Pan<sup>*</sup>, Xueyi Pu<sup>*</sup>, Yifu Chen<sup>*</sup>, Ruiqi Li, Yu Zhang, Tianxiang Li,<br>
  Chun Wang, Shengpeng Ji, Zhuan Zhou, Ke Lei, Zhou Zhao<sup>†</sup><br>
  <strong>Zhejiang University</strong><br>
  <sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://github.com/MM-Speech/AudioGram/blob/main/assets/AudioGram_v1.pdf"><img alt="Paper" src="https://img.shields.io/badge/Paper-PDF-b31b1b?logo=arxiv&logoColor=red"></a>
  <a href="https://david-pigeon.github.io/audiogram_proj_page/"><img alt="Project Page" src="https://img.shields.io/badge/%F0%9F%8C%90%20Project%20Page-Website-8A2BE2"></a>
  <a href="https://huggingface.co/datasets/DavidPigeon/AudioGram"><img alt="Hugging Face Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-blue"></a>
</p>

![AudioGram at a glance. Models write Python programs to synthesize sounds and read numerical spectrograms to understand them. The chart compares model performance across 12 tasks.](assets/teaser.png)

## 📢 News

- **[2026-12-14]** We released the [**benchmark**](https://huggingface.co/datasets/DavidPigeon/AudioGram/tree/main/audio_bench), [**evaluation code**](https://github.com/MM-Speech/AudioGram), together with our [**project page**](https://david-pigeon.github.io/audiogram_proj_page/).

## 🧩 Overview

**AudioGram** tests whether language models can read and write sound through text alone. It covers **12 tasks** across speech, environmental sounds, and music. All models use the same text interface without additional training.

- **[Writing](https://david-pigeon.github.io/audiogram_proj_page/#writing) · 300 cases.** Given an instruction, the model writes a Python program that draws a spectrogram. A fixed Griffin–Lim renderer turns it into audio. We score audio quality and instruction adherence separately.
- **[Reading](https://david-pigeon.github.io/audiogram_proj_page/#reading) · 318 cases.** Given a numerical spectrogram in CSV format, the model returns a transcript, an answer, sound events, or musical notes. We compare the response with human-verified annotations.

![AudioGram benchmark design, showing the Writing and Reading interfaces, task distribution and evaluation methods](assets/overview.png)

## 📊 Evaluation Results

Among **23 models**, GPT 6.3 Astra leads in both Writing (**61.92**) and Reading (**69.97**). All 23 models score higher on speech synthesis than on speech recognition. For music, the GPT, Gemini, and Claude models recover pitch and timing more accurately than they reproduce them from a score. Their mean pitch–onset F1 is 53.0% for transcription and 42.4% for synthesis.

Both tables use the [overall ranking](https://david-pigeon.github.io/audiogram_proj_page/#home) by mean score across all 12 tasks. Each **Avg.** covers the six tasks in its table. **Bold** marks the highest score in each column.

### Writing

[Listen to the outputs and inspect the generated code](https://david-pigeon.github.io/audiogram_proj_page/#writing)

| Rank | Model | Avg. | TTS | ITTS | TTA | TTM | S2I | SVS |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GPT 6.3 Astra | **61.92** | 64.49 | 62.52 | **66.07** | **61.24** | **51.07** | **66.14** |
| 2 | GPT 6.2 Astra | 56.71 | 58.82 | 56.43 | 60.03 | 59.21 | 46.17 | 59.60 |
| 3 | Gemini 4 Neon | 58.77 | 66.71 | **65.52** | 57.24 | ≈58.09 | 46.72 | 58.35 |
| 4 | Gemini 4 Argon | 54.46 | 63.37 | 63.04 | 53.20 | ≈52.23 | 41.35 | 53.56 |
| 5 | GPT 6.2 Sol | 57.14 | 63.18 | 63.46 | 54.09 | 56.05 | 47.69 | 58.35 |
| 6 | Gemini 4 Carbon | 50.48 | **67.31** | 30.03 | 61.14 | ≈57.16 | 47.28 | 39.98 |
| 7 | Gemini 4 Hydrogen | 53.01 | 61.24 | 55.55 | 53.26 | ≈51.98 | 43.28 | 52.73 |
| 8 | Claude Opus 5.5 | 51.73 | 61.95 | 56.11 | 45.30 | 55.67 | 44.63 | 46.71 |
| 9 | Qwen4 Max | 47.98 | 51.01 | 55.77 | 40.91 | ≈54.01 | 39.52 | 46.68 |
| 10 | GPT 6.1 Terra | 44.48 | 33.79 | 40.13 | 45.67 | 54.68 | 45.35 | 47.24 |
| 11 | Grok 4.7 | 43.00 | 34.39 | 41.12 | 45.43 | 55.39 | 39.74 | 41.93 |
| 12 | Seed 2.1 Pro | 39.92 | 39.07 | 44.09 | 39.87 | 44.90 | 33.66 | 37.91 |
| 13 | Kimi K3.1 Pro | 41.33 | 41.18 | 38.92 | 40.76 | 44.86 | 41.55 | 40.73 |
| 14 | MiniMax M4 | 41.87 | 43.61 | 50.56 | 41.05 | ≈44.41 | 33.53 | 38.04 |
| 15 | HY4 | 43.99 | 40.52 | 44.35 | 40.33 | 52.37 | 42.17 | 44.20 |
| 16 | DeepSeek V4.1 Flash | 40.51 | 32.44 | 33.87 | 43.94 | 52.95 | 40.19 | 39.68 |
| 17 | DeepSeek V4 Pro | 38.43 | 27.62 | 35.81 | 43.11 | 48.74 | 36.64 | 38.64 |
| 18 | GLM 5.4 | 39.48 | 29.52 | 34.09 | 40.04 | 52.22 | 39.30 | 41.68 |
| 19 | Claude Sonnet 5.5 | 41.91 | 38.91 | 45.25 | 41.81 | 52.91 | 34.40 | 38.21 |
| 20 | Claude Haiku 5.5 | 37.78 | 25.07 | 31.80 | 40.31 | 52.89 | 38.59 | 38.02 |
| 21 | GPT 6 Luna | 36.12 | 19.41 | 28.39 | 43.70 | 50.58 | 36.43 | 38.23 |
| 22 | GLM 5.3 Flash | 33.74 | 27.15 | 31.46 | 32.98 | 40.14 | 35.11 | 35.59 |
| 23 | Step 5 | 26.80 | 28.64 | 26.52 | 28.57 | 27.61 | 30.44 | 19.04 |

≈ marks text-to-music scores estimated from aggregate metrics. For these entries, MuQ similarity was clipped after averaging.

### Reading

[Compare model predictions with the reference annotations](https://david-pigeon.github.io/audiogram_proj_page/#reading)

| Rank | Model | Avg. | ASR | SQA | SEC | SED | AQA | MT |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GPT 6.3 Astra | **69.97** | **34.87** | 73.53 | **94.00** | 67.88 | 65.39 | **84.17** |
| 2 | GPT 6.2 Astra | 59.80 | 6.24 | 58.82 | 88.00 | 56.25 | 67.47 | 82.03 |
| 3 | Gemini 4 Neon | 55.46 | 1.37 | **82.35** | 89.00 | 58.97 | 51.31 | 49.73 |
| 4 | Gemini 4 Argon | 56.05 | 0.00 | 70.59 | 86.83 | 49.06 | 61.09 | 68.76 |
| 5 | GPT 6.2 Sol | 50.61 | 3.85 | 55.88 | 75.00 | 39.53 | 57.13 | 72.28 |
| 6 | Gemini 4 Carbon | 53.61 | 0.99 | 79.41 | 84.33 | **70.89** | 47.22 | 38.82 |
| 7 | Gemini 4 Hydrogen | 50.28 | 0.00 | 64.71 | 80.83 | 48.84 | 46.76 | 60.57 |
| 8 | Claude Opus 5.5 | 45.13 | 0.00 | 41.18 | 67.83 | 24.41 | **69.97** | 67.41 |
| 9 | Qwen4 Max | 36.04 | 0.80 | 50.00 | 67.00 | 27.32 | 47.82 | 23.28 |
| 10 | GPT 6.1 Terra | 37.15 | 0.00 | 23.53 | 66.83 | 34.97 | 45.99 | 51.60 |
| 11 | Grok 4.7 | 36.89 | 1.65 | 29.41 | 55.83 | 24.87 | 49.26 | 60.34 |
| 12 | Seed 2.1 Pro | 35.20 | 2.75 | 35.29 | 69.00 | 19.38 | 43.65 | 41.15 |
| 13 | Kimi K3.1 Pro | 32.80 | 0.99 | 38.24 | 52.17 | 24.44 | 51.94 | 29.02 |
| 14 | MiniMax M4 | 31.02 | 0.85 | 35.29 | 67.00 | 21.18 | 37.27 | 24.52 |
| 15 | HY4 | 27.57 | 0.30 | 29.41 | 60.00 | 16.67 | 36.03 | 23.01 |
| 16 | DeepSeek V4.1 Flash | 29.95 | 0.00 | 26.47 | 56.17 | 24.36 | 48.03 | 24.65 |
| 17 | DeepSeek V4 Pro | 30.51 | 1.97 | 17.65 | 49.50 | 20.65 | 57.94 | 35.36 |
| 18 | GLM 5.4 | 21.46 | 0.00 | 8.82 | 43.33 | 11.39 | 39.69 | 25.51 |
| 19 | Claude Sonnet 5.5 | 17.25 | 0.00 | 8.82 | 11.67 | 20.22 | 28.37 | 34.39 |
| 20 | Claude Haiku 5.5 | 19.99 | 0.00 | 17.65 | 34.33 | 14.17 | 42.06 | 11.74 |
| 21 | GPT 6 Luna | 21.46 | 0.34 | 17.65 | 33.67 | 23.68 | 38.46 | 14.96 |
| 22 | GLM 5.3 Flash | 22.80 | 1.88 | 20.59 | 39.67 | 11.94 | 42.16 | 20.55 |
| 23 | Step 5 | 20.36 | 0.68 | 26.47 | 30.67 | 13.04 | 35.78 | 15.51 |

## 🚀 Usage

### 1. Install and prepare the data

Use Python 3.11 on Linux x86-64. All tasks share one environment. Install the package from the repository root.

```sh
python -m pip install -e .
```

Download the [dataset](https://huggingface.co/datasets/DavidPigeon/AudioGram) into `data/`. The `--data` argument points to the directory containing both `audio_bench/` and `outputs/`.

```text
data/
├── audio_bench/
│   ├── asr/
│   │   ├── manifest.jsonl
│   │   ├── audio/asr#001.wav
│   │   ├── image/asr#001.png
│   │   └── text/asr#001.csv
│   ├── tts/
│   │   ├── manifest.jsonl
│   │   └── gt_audio/gt#tts#001.wav
│   └── ...
└── outputs/
    ├── asr/gpt-6.3-astra/asr#gpt-6.3-astra#001.json
    ├── tts/gpt-6.3-astra/tts#gpt-6.3-astra#001.py
    └── ...
```

### 2. Reproduce Reading scores

Inspect the first ASR request and score all six Reading tasks using the released responses.

```sh
audiogram prompt --data data --task asr --index 001
audiogram score --data data --model gpt-6.3-astra --task reading --out reports/reading.json
```

The report includes per-case results and task scores. A missing submission leaves its task score unset. A direction average requires all six task scores.

### 3. Evaluate your own model

Supply a function `generate` that accepts the system and user messages and returns the final assistant text. The [task interface](audiogram/tasks.py) assembles the input and saves the response in the dataset layout. Reference answers and audio stay out of the prompt.

```python
from audiogram import load_cases, messages, save_response

def run_task(generate, task="asr"):
    for case in load_cases("data", task):
        reply = generate(messages("data", case))
        save_response("outputs", "my-model", case, reply)
```

After calling `run_task(generate)`, score the saved ASR predictions.

```sh
audiogram score --data data --outputs outputs --model my-model --task asr --out reports/asr.json
```

Use a lowercase task code from the tables above, such as `itts` or `sed`. The `score` command also accepts `writing`, `reading`, and `all`.

### 4. Render and score Writing outputs

**Run `render` in a disposable sandbox.** It executes model-generated Python. Disable networking, remove credentials, mount the dataset read-only, and provide a writable `work/` directory.

```sh
audiogram render --data data --model gpt-6.3-astra --task tts
```

Set the paths in [scorers.json](scorers.json) to the trusted upstream code and weights for the selected task. Run scoring with the same `work/` directory.

```sh
audiogram score --data data --model gpt-6.3-astra --task tts --config scorers.json --out reports/tts.json
```

Paths in the configuration are relative to the file. Without `--config`, scoring uses cached measurements only. Choose a fresh `--work` directory when changing scorer weights.

<details>
<summary>Writing models, weights and listening reviews</summary>

| Tasks | Required assets |
| --- | --- |
| TTS, InstructTTS | Whisper large-v3, Paraformer-zh, DNSMOS, NISQA and UTMOSv2 (`cc2700d`, fusion stage 3 fold 0) |
| InstructTTS | ECAPA, DeEAR Base and XGBoost fusion |
| TTA, TTM, S2I, SVS | AudioBox Aesthetics |
| TTA, TTM | AnyAudio-Judge 30B |
| TTA | CLAP and PAM |
| TTM | MuQ-MuLan-large with sibling `MuQ-large-msd-iter` and `xlm-roberta-base` directories |
| S2I | YourMT3 source `5e66c1e` and weights `e45ebd7` with the original `logs/2024/` layout |
| SVS | Whisper large-v3, SingMOS-Pro v1.1.2 with its S3PRL cache, Essentia Discogs gender models and ROSVOT `3c8332b` with the [inference patch](audiogram/metrics/rosvot-inference.patch) |

For InstructTTS cases marked `needs_review`, listen to the candidate against the reported criterion. Copy `id`, `metrics.control.candidate_sha256` and `metrics.control.control_sha256` into each flat JSONL record. Add a `tier` of `full`, `partial` or `none` and a brief `reason`. Set `instruct_tts_reviews` to the JSONL path in the configuration and rerun scoring.

</details>

## ✍️ Citation

If you use AudioGram in your research, please cite our paper.

```bibtex
@article{pan2026audiogram,
  title={{Can Text-LLMs Directly Read and Write Audio?
          A Cross-Domain Auditory Check-up for Frontier Models}},
  author={Pan, Changhao and Pu, Xueyi and Chen, Yifu and Li, Ruiqi and
          Zhang, Yu and Li, Tianxiang and Wang, Chun and Ji, Shengpeng and
          Zhou, Zhuan and Lei, Ke and Zhao, Zhou},
  journal={},
  year={2026}
}
```

## 📬 Contact

For questions about the benchmark or evaluation code, please [open an issue](https://github.com/MM-Speech/AudioGram/issues).
