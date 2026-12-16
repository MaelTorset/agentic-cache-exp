"""Summarise seam-repair.json: damage, greedy identity and answer correctness per repair size."""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

VARIANTS = ["no_repair", "seam_1", "seam_2", "seam_3", "full_suffix"]


def main() -> None:
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    recs = data["records"]
    rows = {v: {"d": [], "same": 0, "ok": 0, "toks": []} for v in VARIANTS}
    ok_clean = 0
    for r in recs:
        nat = r["native"]
        gens = nat["generations"]
        clean = gens["gen_clean"]["text"]
        ok_clean += "auth/cookie.ts" in clean
        seam_toks = {o["segment"]: o["tokens"] for o in nat["ops"] if o.get("op") == "eval" and o.get("seq") == 2}
        suffix_toks = sum(o["tokens"] for o in nat["ops"] if o.get("op") == "eval" and o.get("seq") == 0
                          and o.get("segment") in ("seam_a", "seam_b", "seam_c", "rest"))
        for i, v in enumerate(VARIANTS):
            rows[v]["d"].append(1.0 - float(nat["comparisons"][v]["cosine_similarity"]))
            t = gens[f"gen_{v}"]["text"]
            rows[v]["same"] += t == clean
            rows[v]["ok"] += "auth/cookie.ts" in t
            k = {"no_repair": 0, "seam_1": 1, "seam_2": 2, "seam_3": 3}.get(v)
            if k is not None:
                rows[v]["toks"].append(sum(seam_toks[s] for s in ("seam_a", "seam_b", "seam_c")[:k]))
            else:
                rows[v]["toks"].append(suffix_toks)
    n = len(recs)
    print(f"{Path(sys.argv[1]).name}: {n} cases, model {Path(data['model']).name}; clean answer correct {ok_clean}/{n}")
    print("| repair | tokens recomputed (mean) | mean damage (1-cos) | median | damage removed | greedy == clean | answer correct |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    base = st.mean(rows["no_repair"]["d"])
    for v in VARIANTS:
        d = rows[v]["d"]
        print(f"| {v} | {st.mean(rows[v]['toks']):.1f} | {st.mean(d):.5f} | {st.median(d):.5f} | {1 - st.mean(d) / base:.0%} | "
              f"{rows[v]['same']}/{n} | {rows[v]['ok']}/{n} |")


if __name__ == "__main__":
    main()
