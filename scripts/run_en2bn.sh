#!/usr/bin/env bash
set -e
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('wordnet', quiet=True)"
python main.py --direction en-bn --src examples/sample_en.txt --out examples/sample_en.bn.txt
