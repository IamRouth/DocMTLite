\
import argparse
from typing import List
import sacrebleu
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize

def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [l.strip() for l in f.readlines() if l.strip()]

def compute_bleu(refs: List[str], hyps: List[str]) -> float:
    # sacrebleu expects detokenized strings; we pass as-is
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    return float(bleu.score)

def compute_chrf(refs: List[str], hyps: List[str]) -> float:
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    return float(chrf.score)

def compute_meteor(refs: List[str], hyps: List[str]) -> float:
    # Average sentence-level METEOR using NLTK
    scores = []
    for r, h in zip(refs, hyps):
        scores.append(meteor_score([word_tokenize(r)], word_tokenize(h)))
    return 100.0 * sum(scores) / len(scores) if scores else 0.0

def main():
    ap = argparse.ArgumentParser(description="Compute BLEU / METEOR / CHRF")
    ap.add_argument("--ref", required=True, help="Reference txt file")
    ap.add_argument("--hyp", required=True, help="Hypothesis/translation txt file")
    args = ap.parse_args()

    refs = read_lines(args.ref)
    hyps = read_lines(args.hyp)

    # Align length
    n = min(len(refs), len(hyps))
    refs, hyps = refs[:n], hyps[:n]

    bleu = compute_bleu(refs, hyps)
    chrf = compute_chrf(refs, hyps)
    meteor = compute_meteor(refs, hyps)

    print(f"BLEU  : {bleu:.2f}")
    print(f"CHRF  : {chrf:.2f}")
    print(f"METEOR: {meteor:.2f}")

if __name__ == "__main__":
    main()
