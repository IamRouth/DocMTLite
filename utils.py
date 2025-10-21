\
import os
import yaml
from typing import Dict, Any, List

def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def chunks(lst: List[str], n: int) -> List[List[str]]:
    return [lst[i:i+n] for i in range(0, len(lst), n)]

def normalize_direction(direction: str) -> str:
    d = direction.lower().strip()
    if d in ["bn-en","bn2en","bengali-english","bengali->english","bengali_to_english"]:
        return "bn-en"
    if d in ["en-bn","en2bn","english-bengali","english->bengali","english_to_bengali"]:
        return "en-bn"
    raise ValueError(f"Unknown direction: {direction}")
