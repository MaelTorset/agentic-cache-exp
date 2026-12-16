"""Summarise context-edit.json: prefill avoided, answer correctness and drafter acceptance per repair."""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

VARIANTS = ["no_repair", "seam_header", "next_block"]


def correct(rec: dict, text: str) -> bool:
    body = text.split("END")[0]
    if rec["qkind"] == "heading":
        return rec["heading_last"] in body
    nums = {int(n) for n in re.findall(r"tool[ _]result[ _](\d+)", body)}
    has = lambda k: rec["paths"][k] in body or k in nums
    kept = [k for k in range(len(rec["paths"])) if k != rec["clear"]]
    return all(has(k) for k in kept) and not has(rec["clear"])


def main() -> None:
    for arg in sys.argv[1:]:
        data = json.loads(Path(arg).read_text(encoding="utf-8"))
        ok, same, acc, dmg, pre = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for r in data["records"]:
            i, nxt = r["clear"], r["clear"] + 1
            toks = {(o["seq"], o["segment"]): o["tokens"] for o in r["ops"]}
            after_hole = sum(t for (s, seg), t in toks.items() if s == 0 and (seg == f"m{i}" or seg == "question"
                             or (seg[0] in "hd" and seg[1:].isdigit() and int(seg[1:]) > i)))
            q, m, h, d = toks[(0, "question")], toks[(0, f"m{i}")], toks[(0, f"h{nxt}")], toks[(0, f"d{nxt}")]
            pre["clean"].append(after_hole)
            pre["no_repair"].append(m + q)
            pre["seam_header"].append(m + h + q)
            pre["next_block"].append(m + h + d + q)
            gens = r["generations"]
            ok["clean"].append(correct(r, gens["gen_clean"]))
            for v in VARIANTS:
                ok[v].append(correct(r, gens[f"gen_{v}"]))
                same[v].append(gens[f"gen_{v}"] == gens["gen_clean"])
                m_ = r["verifications"][v]
                acc[v].append(m_.count("1") / len(m_) if m_ else 1.0)
                dmg[v].append(1 - r["comparisons"][v]["cosine_similarity"])
        n = len(data["records"])
        print(f"\n{Path(arg).name}: {n} cases, {Path(data['model']).name}")
        print("| variant | tokens prefilled (mean) | answer correct | same text as clean | per-token acceptance | damage (1-cos) |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        print(f"| clean (today) | {st.mean(pre['clean']):.0f} | {sum(ok['clean'])}/{n} | - | - | - |")
        for v in VARIANTS:
            print(f"| {v} | {st.mean(pre[v]):.0f} | {sum(ok[v])}/{n} | {sum(same[v])}/{n} | {st.mean(acc[v]):.1%} | {st.mean(dmg[v]):.5f} |")


if __name__ == "__main__":
    main()
