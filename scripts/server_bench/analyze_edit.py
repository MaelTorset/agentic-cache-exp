"""Summarise edit_bench results: prefill saved by n_cache_reuse and what it does to the answer."""

import json
import re
import statistics as st
import sys
from collections import defaultdict


def score(text: str, expected: list[str], cleared: list[str], docs: list[str]) -> tuple[bool, int]:
    """Accept either the paths or "tool result N" references."""
    body = text.split("END")[0]
    nums = {int(n) for n in re.findall(r"tool result (\d+)", body)}
    has = lambda p: p in body or docs.index(p) in nums
    present = sum(has(p) for p in expected)
    return present == len(expected) and not any(has(c) for c in cleared), present


for path in sys.argv[1:]:
    d = json.load(open(path))
    rows = defaultdict(lambda: defaultdict(list))
    texts = defaultdict(dict)
    for r in d["runs"]:
        key = (r["pattern"], r["reuse"])
        rows[key]["n"].append(r["prompt_n"])
        rows[key]["ms"].append(r["prompt_ms"])
        ok, present = score(r["text"], r["expected"], r["cleared"], d["docs"])
        rows[key]["ok"].append(ok)
        rows[key]["present"].append(present)
        texts[r["pattern"]][(r["reuse"], r["round"])] = r["text"]
        rows[key]["exp"] = len(r["expected"])
    print(f"\n{path}")
    print("| edit | cache reuse | tokens prefilled | prompt time (ms) | answer correct | paths listed | same text as exact |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (pat, reuse), v in sorted(rows.items()):
        same = sum(texts[pat].get((reuse, rnd)) == texts[pat].get((0, rnd)) for rnd in range(len(v["n"])))
        print(f"| {pat} | {reuse} | {st.median(v['n']):.0f} | {st.median(v['ms']):.0f} | {sum(v['ok'])}/{len(v['ok'])} | "
              f"{st.mean(v['present']):.1f}/{v['exp']} | {same}/{len(v['n'])} |")
