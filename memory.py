\
from typing import Dict, Optional
from rapidfuzz import process, fuzz

class TranslationMemory:
    def __init__(self, fuzzy_threshold: int = 92, max_items: int = 20000):
        self.store: Dict[str, str] = {}
        self.fuzzy_threshold = fuzzy_threshold
        self.max_items = max_items

    def add(self, src: str, tgt: str):
        if len(self.store) >= self.max_items:
            # simple eviction: pop an arbitrary item
            self.store.pop(next(iter(self.store)))
        self.store[src] = tgt

    def lookup_exact(self, src: str) -> Optional[str]:
        return self.store.get(src)

    def lookup_fuzzy(self, src: str) -> Optional[str]:
        if not self.store:
            return None
        match = process.extractOne(src, self.store.keys(), scorer=fuzz.token_set_ratio)
        if match and match[1] >= self.fuzzy_threshold:
            return self.store[match[0]]
        return None
