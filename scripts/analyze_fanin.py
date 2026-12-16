"""Summarise kv-fanin.json: damage, greedy identity, answer correctness and prefill saved per variant."""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ["stitched", "stitched_rc_last", "stitched_rc_all_but_first", "no_results"]


def correct(kind: str, text: str) -> bool:
    t = text.lower()
    if kind == "path":
        return "auth/cookie.ts" in t
    return "lax" in t and "none" in t


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmark-results" / "kv-fanin.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    dmg, same, ok = defaultdict(list), defaultdict(list), defaultdict(list)
    by_slot = defaultdict(lambda: defaultdict(list))
    saved = []
    for rec in data["records"]:
        nat = rec["native"]
        gens = nat["generations"]
        clean = gens["gen_clean"]["text"]
        ok["clean"].append(correct(rec["query_kind"], clean))
        evals = [o for o in nat["ops"] if o.get("op") == "eval" and o.get("seq") == 0]
        lens = {o["segment"]: o["p1"] - o["p0"] for o in evals}
        saved.append((lens["r0"] + lens["r1"] + lens["r2"]) / (lens["r0"] + lens["r1"] + lens["r2"] + lens["query"]))
        for v in VARIANTS:
            d = 1.0 - float(nat["comparisons"][v]["cosine_similarity"])
            dmg[v].append(d)
            by_slot[v][rec["slot"]].append(d)
            g = gens[f"gen_{v}"]["text"]
            same[v].append(g == clean)
            ok[v].append(correct(rec["query_kind"], g))
    n = len(data["records"])
    print(f"{path.name}: {n} cases, model {Path(data['model']).name}; orchestrator prefill avoided by stitching: {st.mean(saved):.1%} of its tokens")
    print(f"clean answer correct: {sum(ok['clean'])}/{n}")
    print("| variant | mean damage (1-cos) | max | greedy == clean | answer correct | damage, relevant result in slot 0 / 1 / 2 |")
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    for v in VARIANTS:
        slots = " / ".join(f"{st.mean(by_slot[v][s]):.4f}" for s in (0, 1, 2))
        print(f"| {v} | {st.mean(dmg[v]):.5f} | {max(dmg[v]):.5f} | {sum(same[v])}/{n} | {sum(ok[v])}/{n} | {slots} |")


if __name__ == "__main__":
    main()
