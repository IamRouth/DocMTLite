#!/usr/bin/env bash
set -e
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('wordnet', quiet=True)"
python main.py --direction bn-en --src examples/sample_bn.txt --out examples/sample_bn.en.txt
