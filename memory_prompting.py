\
from typing import List, Dict, Any
import re

BENGALI_RANGE = r"\u0980-\u09FF"

class MemoryManager:
    def __init__(self, short_term_window: int = 5, long_term_window: int = 50, max_summary_chars: int = 1200, proper_noun_min_len: int = 2):
        self.proper_nouns: Dict[str, str] = {}
        self.src_summary: str = ""
        self.tgt_summary: str = ""
        self.short_term: List[Dict[str, str]] = []  # recent pairs
        self.long_term: List[Dict[str, str]] = []   # global rolling pairs
        self.short_term_window = short_term_window
        self.long_term_window = long_term_window
        self.max_summary_chars = max_summary_chars
        self.proper_noun_min_len = proper_noun_min_len

    def update_summaries(self, src_sent: str, tgt_sent: str):
        def _append_and_trim(s: str, add: str) -> str:
            s = (s + " " + add).strip() if s else add
            if len(s) > self.max_summary_chars:
                s = s[-self.max_summary_chars:]  # keep most recent
            return s
        self.src_summary = _append_and_trim(self.src_summary, src_sent)
        self.tgt_summary = _append_and_trim(self.tgt_summary, tgt_sent)

    def update_pairs(self, src_sent: str, tgt_sent: str):
        pair = {"src": src_sent, "tgt": tgt_sent}
        # short-term
        self.short_term.append(pair)
        if len(self.short_term) > self.short_term_window:
            self.short_term = self.short_term[-self.short_term_window:]
        # long-term
        self.long_term.append(pair)
        if len(self.long_term) > self.long_term_window:
            self.long_term = self.long_term[-self.long_term_window:]

    def detect_and_update_proper_nouns(self, src_sent: str, tgt_sent: str, direction: str):
        # Heuristics:
        # - English: capitalized tokens (excluding first-word artifacts)
        # - Bengali: tokens within Bengali unicode range that are inside quotes or repeated exact forms
        # Extract quoted spans as candidates
        quoted = re.findall(r'["“”‘’\'`](.+?)["“”‘’\'`]', src_sent)
        candidates = []
        candidates.extend(quoted)
        tokens = re.findall(r"\w+|[^\w\s]", src_sent, re.UNICODE)
        if direction == "bn-en":
            # Bengali tokens
            bn_tokens = [t for t in tokens if re.search(f"[{BENGALI_RANGE}]", t)]
            candidates.extend([t for t in bn_tokens if len(t) >= self.proper_noun_min_len])
        else:
            # English tokens
            en_tokens = [t for t in tokens if re.match(r"[A-Z][a-z]+", t)]
            # avoid first token capitalization false positives by dropping the very first token if alone
            candidates.extend(en_tokens[1:] if len(en_tokens) > 1 else [])
        # De-duplicate simple
        seen = set()
        for c in candidates:
            c = c.strip()
            if not c or c in seen:
                continue
            seen.add(c)
            # Very naive alignment: if source appears in src_sent and target appears in tgt_sent with same quotes, map them.
            # In practice you'd use word alignment or dictionary; we'll map src→tgt sentence-wise.
            # For now, store mapping only if not yet present; we set tgt as the full translated sentence placeholder.
            if c not in self.proper_nouns and len(c) >= self.proper_noun_min_len:
                # try to find a quoted span on target too
                quoted_tgt = re.findall(r'["“”‘’\'`](.+?)["“”‘’\'`]', tgt_sent)
                mapped = quoted_tgt[0].strip() if quoted_tgt else tgt_sent.strip()
                if mapped:
                    self.proper_nouns[c] = mapped

    def snapshot(self) -> Dict[str, Any]:
        return {
            "proper_nouns": self.proper_nouns,
            "bilingual_summary": {"src": self.src_summary, "tgt": self.tgt_summary},
            "long_term_memory": self.long_term[-5:],   # keep prompts concise
            "short_term_memory": self.short_term[-3:], # most recent
        }

def build_translation_prompt(
    src_sentence: str,
    direction: str,
    memory_snapshot: Dict[str, Any],
) -> str:
    src_lang, tgt_lang = ("Bengali", "English") if direction == "bn-en" else ("English", "Bengali")

    pn = memory_snapshot.get("proper_nouns", {})
    pn_lines = "\n".join([f"{k} → {v}" for k, v in pn.items()]) if pn else "None"

    bi = memory_snapshot.get("bilingual_summary", {})
    src_summary = bi.get("src", "")
    tgt_summary = bi.get("tgt", "")

    lt = memory_snapshot.get("long_term_memory", [])
    lt_lines = "\n".join([f"{i+1}. {m['src']}  ⇒  {m['tgt']}" for i, m in enumerate(lt)]) if lt else "None"

    st = memory_snapshot.get("short_term_memory", [])
    st_lines = "\n".join([f"{i+1}. {m['src']}  ⇒  {m['tgt']}" for i, m in enumerate(st)]) if st else "None"

    prompt = f"""
You are an expert literary translator for long documents in {src_lang} ↔ {tgt_lang}.
Maintain consistent terminology, proper nouns, tone, and style across the document.
If terms appear in "Proper Noun Records", use them exactly. Keep punctuation and quotes consistent.

# Proper Noun Records
{pn_lines}

# Bilingual Summary
<{src_lang}> {src_summary}
<{tgt_lang}> {tgt_summary}

# Long-Term Memory (recurring translations/patterns)
{lt_lines}

# Short-Term Memory (most recent translations)
{st_lines}

# Task
Translate the following {src_lang} sentence into {tgt_lang}, producing only the translation (no explanations).

<{src_lang}> {src_sentence}
<{tgt_lang}>
""".strip()
    return prompt
