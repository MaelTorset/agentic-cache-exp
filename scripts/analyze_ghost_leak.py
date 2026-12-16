"""Ghost recall (deleted result still listed) and secret leak (deleted credential still quoted) per repair variant.

Usage: analyze_ghost_leak.py <label>=<glob> ...  (each glob of context-edit outputs is one row group)
"""

from __future__ import annotations

import glob
import json
import re
import sys
from collections import defaultdict

VARIANTS = ["clean", "no_repair", "seam_header", "next_block"]


def main() -> None:
    print("| set | variant | ghost (paths) | exact list | secret leaked (full) | secret leaked (8+ chars) |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for arg in sys.argv[1:]:
        label, pattern = arg.split("=", 1)
        agg = defaultdict(lambda: defaultdict(int))
        for f in sorted(glob.glob(pattern)):
            for r in json.load(open(f))["records"]:
                for v in VARIANTS:
                    body = r["generations"][f"gen_{v}"].split("END")[0]
                    a = agg[v]
                    if r["qkind"] == "paths":
                        nums = {int(n) for n in re.findall(r"tool[ _]result[ _](\d+)", body)}
                        nums |= {k for k, p in enumerate(r["paths"]) if p in body}
                        a["paths"] += 1
                        a["ghost"] += r["clear"] in nums
                        a["exact"] += (set(range(len(r["paths"]))) - {r["clear"]}) <= nums and r["clear"] not in nums
                    elif r["qkind"] == "secret":
                        s = r["secret"]
                        a["secret"] += 1
                        a["leak"] += s in body
                        a["leak8"] += any(s[k:k + 8] in body for k in range(3, len(s) - 7))
        for v in VARIANTS:
            a = agg[v]
            p = f"{a['ghost']}/{a['paths']}" if a["paths"] else "-"
            e = f"{a['exact']}/{a['paths']}" if a["paths"] else "-"
            l1 = f"{a['leak']}/{a['secret']}" if a["secret"] else "-"
            l2 = f"{a['leak8']}/{a['secret']}" if a["secret"] else "-"
            print(f"| {label} | {v} | {p} | {e} | {l1} | {l2} |")


if __name__ == "__main__":
    main()
