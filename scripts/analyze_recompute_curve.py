"""Summarise benchmark-results/recompute-curve.json: damage and exact greedy match per recompute strategy."""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmark-results" / "recompute-curve.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    damage = defaultdict(list)
    exact = defaultdict(list)
    by_pos = defaultdict(lambda: defaultdict(list))
    for rec in data["records"]:
        native = rec["native"]
        comps = native["comparisons"]
        gens = native.get("generations", {})
        clean_text = gens.get("gen_clean", {}).get("text")
        for label in rec["variants"]:
            c = comps[label]
            d = 1.0 - float(c["cosine_similarity"])
            damage[label].append(d)
            by_pos[label][rec["position"]].append(d)
            g = gens.get(f"gen_{label}", {}).get("text")
            if clean_text is not None and g is not None:
                exact[label].append(g == clean_text)

    order = sorted(damage, key=lambda s: (s.split("_")[0] != "head", int(s.split("_")[1])))
    n_chunks = data["n_chunks"]
    print(f"{path.name}: {len(data['records'])} cases, model {Path(data['model']).name}, suffix in {n_chunks} chunks")
    print("| strategy | suffix recomputed | mean damage (1-cos) | median | max | exact greedy | early | middle | late |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label in order:
        s, j = label.split("_")
        v = damage[label]
        ex = exact.get(label, [])
        pos = [st.mean(by_pos[label][p]) if by_pos[label][p] else float("nan") for p in ("early", "middle", "late")]
        print(f"| {s} | {int(j) / n_chunks:.1%} | {st.mean(v):.5f} | {st.median(v):.5f} | {max(v):.5f} | "
              f"{sum(ex)}/{len(ex)} | {pos[0]:.5f} | {pos[1]:.5f} | {pos[2]:.5f} |")


if __name__ == "__main__":
    main()
