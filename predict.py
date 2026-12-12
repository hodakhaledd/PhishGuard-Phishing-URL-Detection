"""Check one URL from the terminal: python predict.py "https://example.com" """

import json
import sys
from pathlib import Path

from serving import Ensemble, Predictor, score_url

if len(sys.argv) != 2:
    sys.exit('Usage: python predict.py "https://example.com"')

release = Path(__file__).resolve().parent / "release"
manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
parts = manifest["components"]
model = Ensemble([Predictor(c["name"], release / c["file"]) for c in parts],
                 [c["weight"] for c in parts])

score = score_url(model, sys.argv[1].strip())
verdict = "Likely phishing" if score >= manifest["threshold"] else "Likely legitimate"
print(f"{verdict} (score {score:.1%})")
