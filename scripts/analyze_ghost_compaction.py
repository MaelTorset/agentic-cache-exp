"""Accuracy per variant and question kind for ghost compaction, with the pre-registered decision rule."""

from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict

VARIANTS = ["full", "ghost", "text", "floor", "ghost_no_note"]


def main() -> None:
    for pattern in sys.argv[1:]:
        acc = defaultdict(lambda: defaultdict(list))
        model = None
        for f in sorted(glob.glob(pattern)):
            data = json.load(open(f))
            model = data["model"].split("/")[-1]
            for r in data["records"]:
                for v in VARIANTS:
                    body = r["generations"][f"gen_{v}"].split("END")[0]
                    acc[r["qkind"]][v].append(r["answer"] in body)
        print(f"\n{pattern} ({model})")
        print("| question | n | " + " | ".join(VARIANTS) + " |")
        print("| --- | ---: | " + " | ".join("---:" for _ in VARIANTS) + " |")
        for q, row in acc.items():
            n = len(row["full"])
            print(f"| {q} | {n} | " + " | ".join(f"{sum(row[v])}/{n}" for v in VARIANTS) + " |")
        hf = {v: sum(acc["heading"][v]) + sum(acc["flag"][v]) for v in VARIANTS}
        n = len(acc["heading"]["full"]) + len(acc["flag"]["full"])
        if n:
            pts = lambda a, b: 100 * (hf[a] - hf[b]) / n
            print(f"heading+flag: ghost - floor = {pts('ghost', 'floor'):+.0f} pts (continue if >= 25, stop if < 15); "
                  f"ghost - ghost_no_note = {pts('ghost', 'ghost_no_note'):+.0f} pts")


if __name__ == "__main__":
    main()
