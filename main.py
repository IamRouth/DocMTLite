\
import argparse
from utils import load_config, read_text, write_text
from translate import pipeline_translate

def main():
    ap = argparse.ArgumentParser(description="DocMT-like Bengali ↔ English translation (CPU-friendly).")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--direction", required=True, help="bn-en or en-bn")
    ap.add_argument("--src", required=True, help="Input text file")
    ap.add_argument("--out", required=True, help="Output text file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    txt = read_text(args.src)
    out = pipeline_translate(txt, args.direction, cfg)
    write_text(args.out, out)
    print(f"Wrote: {args.out}")

if __name__ == "__main__":
    main()
