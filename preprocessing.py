\
import re
from typing import List, Tuple

BN_SENT_PUNCT = r"।|\?|\!|\.|\n"
EN_SENT_PUNCT = r"\.|\?|\!|\n"

def _bn_sentence_split(text: str) -> List[str]:
    # Split on Bengali danda (।) and standard punctuation
    parts = re.split(f"({BN_SENT_PUNCT})", text)
    merged = []
    buf = ""
    for p in parts:
        if re.fullmatch(BN_SENT_PUNCT, p or ""):
            buf += p
            if buf.strip():
                merged.append(buf.strip())
            buf = ""
        else:
            buf += p or ""
    if buf.strip():
        merged.append(buf.strip())
    # Clean empty
    merged = [s.strip() for s in merged if s and s.strip()]
    return merged

def _en_sentence_split(text: str) -> List[str]:
    parts = re.split(f"({EN_SENT_PUNCT})", text)
    merged = []
    buf = ""
    for p in parts:
        if re.fullmatch(EN_SENT_PUNCT, p or ""):
            buf += p
            if buf.strip():
                merged.append(buf.strip())
            buf = ""
        else:
            buf += p or ""
    if buf.strip():
        merged.append(buf.strip())
    merged = [s.strip() for s in merged if s and s.strip()]
    return merged

def sentence_split(text: str, lang: str) -> List[str]:
    lang = lang.lower()
    if lang in ["bn","bengali","bangla"]:
        return _bn_sentence_split(text)
    return _en_sentence_split(text)

def build_segments(sentences: List[str], max_chars: int, overlap_sentences: int = 1) -> List[List[str]]:
    """
    Pack sentences into segments not exceeding ~max_chars. Add a small overlap for context.
    """
    segments = []
    i = 0
    while i < len(sentences):
        j = i
        length = 0
        current = []
        while j < len(sentences):
            s = sentences[j]
            if length + len(s) > max_chars and current:
                break
            current.append(s)
            length += len(s) + 1
            j += 1
        # prepend overlap sentences from previous segment (context-only, not retranslated)
        if overlap_sentences > 0 and segments:
            ctx = segments[-1][-overlap_sentences:]
            current = ctx + current
        segments.append(current)
        i = j
    return segments

def merge_translated_segments(segments: List[List[str]], translated_segments: List[List[str]], overlap_sentences: int, joiner: str = " ") -> str:
    """
    Merge translated segments, removing overlaps to avoid duplication.
    """
    out_sentences = []
    for idx, seg in enumerate(translated_segments):
        if overlap_sentences > 0 and idx > 0:
            seg = seg[overlap_sentences:]
        out_sentences.extend(seg)
    return joiner.join(out_sentences)
