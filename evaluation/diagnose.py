"""Find out what is pulling the kappa down, using the results you already have (no model calls).

Run it from the same folder you run calibrate.py from:
    python diagnose.py          # all pairs
    python diagnose.py dev      # dev only
"""
import json
import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix

OUT = Path("calibration_out")
CLASSES = ["supported", "contradicted", "not_supported"]

split = sys.argv[1] if len(sys.argv) > 1 else None
pairs = json.loads((OUT / "pairs.json").read_text(encoding="utf-8"))
results = json.loads((OUT / "results_v3.json").read_text(encoding="utf-8"))
in_split = [p for p in pairs if not split or p["split"] == split]
done = [p for p in in_split if p["id"] in results]


# 1. How much of the sample actually ran? (429 rate-limit failures are silently left out of the score)
print(f"Scored {len(done)} of {len(in_split)} pairs")
print("Human labels sampled:", dict(Counter(p["human"] for p in in_split)))
print("Human labels scored: ", dict(Counter(p["human"] for p in done)))


# 2. What did the Verifier say at the claim level?
claim_labels = Counter(c["label"] for p in done for c in results[p["id"]]["claims"])
print("\nClaim labels:", dict(claim_labels))
print("Avg claims per sentence:", round(sum(len(results[p["id"]]["claims"]) for p in done) / max(len(done), 1), 2))


# 3. Different ways to turn claim labels into one sentence label
def strict(claims):          # what calibrate.py does now
    labels = [c["label"] for c in claims]
    if "distorted" in labels:
        return "contradicted"
    return "supported" if labels and all(l == "supported" for l in labels) else "not_supported"


def background_ok(claims):   # background claims don't count against the sentence
    labels = [c["label"] for c in claims if c["label"] != "background"]
    if "distorted" in labels:
        return "contradicted"
    return "supported" if labels and all(l == "supported" for l in labels) else "not_supported"


def major_only(claims):      # like your hallucination flag: only major problems count
    if any(c["label"] == "distorted" and c["severity"] == "major" for c in claims):
        return "contradicted"
    bad = any(c["label"] == "unsupported" and c["severity"] == "major" for c in claims)
    return "supported" if any(c["label"] == "supported" for c in claims) and not bad else "not_supported"


def majority(claims):        # most claims supported
    labels = [c["label"] for c in claims]
    if "distorted" in labels:
        return "contradicted"
    return "supported" if labels.count("supported") > len(labels) / 2 else "not_supported"


human = [p["human"] for p in done]
to_bin = lambda l: "supported" if l == "supported" else "not"
print("\nRule            3-class  binary")
for name, rule in [("strict (now)", strict), ("background_ok", background_ok),
                   ("major_only", major_only), ("majority", majority)]:
    model = [rule(results[p["id"]]["claims"]) for p in done]
    k3 = cohen_kappa_score(human, model, labels=CLASSES)
    k2 = cohen_kappa_score([to_bin(h) for h in human], [to_bin(m) for m in model])
    print(f"{name:<15} {k3:7.3f}  {k2:6.3f}")

model = [strict(results[p["id"]]["claims"]) for p in done]
print("\nConfusion matrix for strict (rows = human, cols = verifier):", CLASSES)
print(confusion_matrix(human, model, labels=CLASSES))


# 4. Is the abstract usable? Short files are usually title-only or missing.
short = [p for p in done if len((OUT / "abstracts" / f"{p['pmid']}.txt").read_text(encoding="utf-8")) < 400]
print(f"\nPairs with an abstract file under 400 characters: {len(short)}",
      dict(Counter(p["human"] for p in short)))
