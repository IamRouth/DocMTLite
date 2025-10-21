# DocMTLite — Bengali ↔ English (Free, GPU/CPU) with Multi‑Level Memory

**DocMTAgent-style** document translation pipeline using only **free & open‑source** models.
Supports **MarianMT** (fast, CPU-friendly) and **LLM Memory** backend (prompted with Proper Noun Records, Bilingual Summary, Long‑Term Memory, Short‑Term Memory).

<p align="center">
⚡️ CPU‑friendly defaults • 🧠 Multi‑level memory prompts • 🎯 BLEU / CHRF / METEOR
</p>

---

## Table of Contents
- [Features](#features)
- [Models](#models)
- [Install](#install)
- [Quickstart](#quickstart)
- [Backends](#backends)
  - [MarianMT](#marianmt-backend-fast)
  - [LLM Memory](#llm-memory-backend-docmtagent-style)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Memory Components](#memory-components)
- [Project Layout](#project-layout)
- [License](#license)

---

## Features
- **Segmentation**: sentence split → chunk packing with configurable overlap
- **Context-aware**: overlaps + *multi-level memory* prompting (DocMTAgent style)
- **Translation Memory**: sentence-level exact/fuzzy reuse (RapidFuzz)
- **Glossary**: per-direction term enforcement
- **Bidirectional**: `bn-en` and `en-bn`
- **Evaluation**: BLEU, CHRF (sacreBLEU), METEOR (NLTK)
- **Hardware**: CPU or GPU (CUDA). Quantization (8‑bit/4‑bit) for large LLMs.

## Models
- **MarianMT (recommended for CPU):**
  - `Helsinki-NLP/opus-mt-bn-en`
  - `Helsinki-NLP/opus-mt-en-bn`
- **LLM Memory (GPU recommended):** choose a Bangla‑capable instruction model, e.g.:
  - `Qwen/Qwen2-1.5B-Instruct` (small, multilingual)
  - `BanglaLLM/bangla-llama-13b-instruct-v0.1` (larger; may require 8‑bit/4‑bit)
  - `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (very small; weaker but light)
- Also compatible with **NLLB‑200** for purely MT-style (swap in via config if desired).

> All of the above are free/open‑source model families on Hugging Face.

## Install
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

If using GPU + quantization (optional):
- Ensure **CUDA** drivers installed.
- `bitsandbytes` is auto-installed (Linux only) for 8‑bit/4‑bit loading.

## Quickstart
Translate Bengali → English with **LLM Memory** backend:
```bash
# Set backend and device in config.yaml, or override by editing file
python main.py --direction bn-en --src examples/sample_bn.txt --out examples/sample_bn.en.llm.txt
```

Translate English → Bengali with **Marian** backend:
```bash
# In config.yaml set backend: marian
python main.py --direction en-bn --src examples/sample_en.txt --out examples/sample_en.bn.marian.txt
```

Convenience scripts:
```bash
bash scripts/run_bn2en.sh      # Uses current config.yaml
bash scripts/run_en2bn.sh
```

## Backends

### MarianMT Backend (fast)
- Set in `config.yaml`:
  ```yaml
  backend: marian
  device: cpu   # or cuda
  ```
- Suitable for bulk translation without heavy prompts.

### LLM Memory Backend (DocMTAgent-style)
- Set in `config.yaml`:
  ```yaml
  backend: llm_memory
  device: cuda
  llm_memory_model: "Qwen/Qwen2-1.5B-Instruct"
  quantization:
    load_in_8bit: true   # reduce VRAM
    load_in_4bit: false  # set true if needed
  ```
- The translator constructs prompts with:
  - **Proper Noun Records**
  - **Bilingual Summary** (rolling)
  - **Long‑Term Memory** (recent recurring pairs)
  - **Short‑Term Memory** (immediate context)

## Configuration
See [`config.yaml`](./config.yaml). Key fields:
- `backend`: `marian` or `llm_memory`
- `device`: `cpu` / `cuda`
- `marian_models`, `llm_memory_model`
- `quantization`: `load_in_8bit`, `load_in_4bit`
- `generation`: `max_new_tokens`, `temperature`, `num_beams`, `do_sample`
- `segmentation`: `max_chars`, `overlap_sentences`
- `memory`: sentence-level TM (RapidFuzz)
- `mlm`: memory windows and summary limits
- `glossary`: per-direction term enforcement

## Evaluation
Prepare references and hypotheses as **one sentence per line** files:
```bash
python evaluate.py --ref ref.txt --hyp hyp.txt
# Outputs BLEU / CHRF / METEOR
```

## Memory Components
Implemented in [`memory_prompting.py`](./memory_prompting.py):
- `MemoryManager`: maintains Proper Noun Records, Bilingual Summary, Long‑Term Memory, Short‑Term Memory.
- `build_translation_prompt(...)`: assembles a DelTA/DocMTAgent‑style prompt.
- Integrated in [`translate.py`](./translate.py) when `backend=llm_memory`.

> Notes: Proper noun detection is heuristic (quotes & capitalization). You can pre‑seed a glossary in `config.yaml` to force exact mappings for names/terms.

## Project Layout
```
DocMTLite/
  config.yaml
  requirements.txt
  utils.py
  preprocessing.py
  memory.py
  memory_prompting.py
  models.py
  translate.py
  evaluate.py
  main.py
  scripts/
    run_bn2en.sh
    run_en2bn.sh
  examples/
    sample_bn.txt
    sample_en.txt
  README.md
```

## License
MIT for this template. Refer to each model's license on Hugging Face.
