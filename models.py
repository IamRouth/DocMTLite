\
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
import torch

def get_device(device_str: str = "cuda") -> torch.device:
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

class BaseTranslator:
    def translate_batch(self, texts: List[str], direction: str, generation_cfg: Dict[str, Any]) -> List[str]:
        raise NotImplementedError

class MarianTranslator(BaseTranslator):
    def __init__(self, model_name: str, device: str = "cpu"):
        self.device = get_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def translate_batch(self, texts: List[str], direction: str, generation_cfg: Dict[str, Any]) -> List[str]:
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        gen_kwargs = dict(
            max_new_tokens=generation_cfg.get("max_new_tokens", 256),
            num_beams=generation_cfg.get("num_beams", 4),
            do_sample=generation_cfg.get("do_sample", False),
            temperature=generation_cfg.get("temperature", 0.2),
            top_p=generation_cfg.get("top_p", 0.95),
        )
        output_ids = self.model.generate(**inputs, **gen_kwargs)
        outs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        return [o.strip() for o in outs]

class LLMMemoryTranslator(BaseTranslator):
    """
    Prompt-based translator that expects a full prompt per input (DocMTAgent-style memory prompt).
    """
    def __init__(self, model_name: str, device: str = "cuda", load_in_8bit: bool = True, load_in_4bit: bool = False):
        self.device = get_device(device)
        quant_args = {}
        # Try to use bitsandbytes quantization if requested and available
        if self.device.type == "cuda":
            if load_in_4bit:
                quant_args.update(dict(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
            elif load_in_8bit:
                quant_args.update(dict(load_in_8bit=True))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            device_map="auto" if self.device.type == "cuda" else None,
            **quant_args
        )
        if self.device.type == "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def translate_batch(self, texts: List[str], direction: str, generation_cfg: Dict[str, Any]) -> List[str]:
        outs = []
        for t in texts:
            inputs = self.tokenizer(t, return_tensors="pt").to(self.device)
            gen_kwargs = dict(
                max_new_tokens=generation_cfg.get("max_new_tokens", 256),
                do_sample=generation_cfg.get("do_sample", False),
                num_beams=generation_cfg.get("num_beams", 1),
                temperature=generation_cfg.get("temperature", 0.2),
                top_p=generation_cfg.get("top_p", 0.95),
                eos_token_id=self.tokenizer.eos_token_id,
            )
            out_ids = self.model.generate(**inputs, **gen_kwargs)
            text = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)
            # Return everything after the last '<English>' or '<Bengali>' tag if present
            if " <English>" in text or "<English>" in text:
                last = text.split("<English>")[-1].strip()
            elif " <Bengali>" in text or "<Bengali>" in text:
                last = text.split("<Bengali>")[-1].strip()
            else:
                # Heuristic: take the suffix after the prompt
                last = text[len(self.tokenizer.decode(inputs["input_ids"][0])):].strip()
            outs.append(last)
        return outs
