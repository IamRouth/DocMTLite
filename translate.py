\
import argparse
from typing import List, Dict, Any
from tqdm import tqdm

from utils import load_config, read_text, write_text, normalize_direction
from preprocessing import sentence_split, build_segments, merge_translated_segments
from memory import TranslationMemory
from models import MarianTranslator, LLMMemoryTranslator
from memory_prompting import MemoryManager, build_translation_prompt

def apply_glossary(texts: List[str], glossary: Dict[str, str]) -> List[str]:
    if not glossary:
        return texts
    out = []
    for t in texts:
        for k, v in glossary.items():
            t = t.replace(k, v)
        out.append(t)
    return out

def pipeline_translate(
    text: str,
    direction: str,
    cfg: Dict[str, Any],
) -> str:
    direction = normalize_direction(direction)
    seg_cfg = cfg["segmentation"]
    mem_cfg = cfg.get("memory", {})
    gen_cfg = cfg["generation"]
    io_cfg  = cfg.get("io", {})
    glossary_dir = cfg.get("glossary", {}).get(direction, {})
    device = cfg.get("device", "cuda")

    backend = cfg.get("backend", "marian")

    # Choose backend
    if backend == "marian":
        model_name = cfg["marian_models"][direction]
        translator = MarianTranslator(model_name, device=device)
        use_memory_prompting = False
    elif backend in ["llm_memory"]:
        model_name = cfg["llm_memory_model"]
        q = cfg.get("quantization", {})
        translator = LLMMemoryTranslator(
            model_name,
            device=device,
            load_in_8bit=q.get("load_in_8bit", True),
            load_in_4bit=q.get("load_in_4bit", False),
        )
        use_memory_prompting = True
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    # Language for sentence split
    src_lang = "bn" if direction == "bn-en" else "en"
    sentences = sentence_split(text, src_lang)
    segments = build_segments(
        sentences,
        max_chars=seg_cfg.get("max_chars", 900),
        overlap_sentences=seg_cfg.get("overlap_sentences", 1),
    )

    # sentence-level memory (reuse exact/fuzzy translations)
    tm = TranslationMemory(
        fuzzy_threshold=mem_cfg.get("fuzzy_threshold", 92),
        max_items=mem_cfg.get("max_items", 20000)
    ) if mem_cfg.get("enable", True) else None

    # multi-level memory manager
    mlm_cfg = cfg.get("mlm", {})
    mm = MemoryManager(
        short_term_window=mlm_cfg.get("short_term_window", 5),
        long_term_window=mlm_cfg.get("long_term_window", 50),
        max_summary_chars=mlm_cfg.get("max_summary_chars", 1200),
        proper_noun_min_len=mlm_cfg.get("proper_noun_min_len", 2),
    )

    translated_segments: List[List[str]] = []
    overlap_n = seg_cfg.get("overlap_sentences", 1)

    for seg in tqdm(segments, desc="Translating", ncols=80):
        # Only translate "core" sentences; overlap is context only
        core = seg[overlap_n:] if overlap_n > 0 else seg

        translated_core = []
        for s in core:
            # Try TM reuse
            hit = tm.lookup_exact(s) if tm else None
            if not hit and tm:
                hit = tm.lookup_fuzzy(s)
            if hit:
                translated_core.append(hit)
                # Update MLM (we assume hit is a previous translation)
                mm.update_pairs(s, hit)
                mm.update_summaries(s, hit)
                continue

            if use_memory_prompting:
                snapshot = mm.snapshot()
                prompt = build_translation_prompt(s, direction, snapshot)
                out = translator.translate_batch([prompt], direction, gen_cfg)[0]
                out = apply_glossary([out], glossary_dir)[0]
                translated_core.append(out)
                # Update all memories
                if tm:
                    tm.add(s, out)
                mm.update_pairs(s, out)
                mm.update_summaries(s, out)
                mm.detect_and_update_proper_nouns(s, out, direction)
            else:
                # Marian path: we can translate sentence-by-sentence (or batch later if needed)
                out = translator.translate_batch([s], direction, gen_cfg)[0]
                out = apply_glossary([out], glossary_dir)[0]
                translated_core.append(out)
                if tm:
                    tm.add(s, out)

        # prepend overlap (copy untranslated overlap for alignment; dropped at merge)
        translated_seg = (seg[:overlap_n] if overlap_n > 0 else []) + translated_core
        translated_segments.append(translated_seg)

    out = merge_translated_segments(
        segments,
        translated_segments,
        overlap_sentences=overlap_n,
        joiner=io_cfg.get("output_line_break", " ")
    )
    return out

def main():
    ap = argparse.ArgumentParser(description="Bengali ↔ English book translator with multi-level memory.")
    ap.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    ap.add_argument("--direction", required=True, help="bn-en or en-bn")
    ap.add_argument("--src", required=True, help="Input text file")
    ap.add_argument("--out", required=True, help="Output text file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    text = read_text(args.src)
    out = pipeline_translate(text, args.direction, cfg)
    write_text(args.out, out)
    print(f"Saved translation to {args.out}")

if __name__ == "__main__":
    main()
