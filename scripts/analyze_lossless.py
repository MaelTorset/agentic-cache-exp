"""Per-token acceptance of a stale KV drafter and simulated greedy speculative decoding throughput."""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def spec_steps(matches: str, k: int) -> float:
    """Tokens produced per verification round with draft length k (accepted drafts + 1 verifier token)."""
    i, rounds = 0, 0
    n = len(matches)
    while i < n:
        acc = 0
        while acc < k and i + acc < n and matches[i + acc] == "1":
            acc += 1
        i += acc + 1
        rounds += 1
    return n / rounds if rounds else 0.0


def main() -> None:
    for arg in sys.argv[1:]:
        data = json.loads(Path(arg).read_text(encoding="utf-8"))
        acc, first, s4, s8, cos = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        for r in data["records"]:
            for label, m in r["verifications"].items():
                if not m:
                    continue
                acc[label].append(m.count("1") / len(m))
                first[label].append(m.index("0") if "0" in m else len(m))
                s4[label].append(spec_steps(m, 4))
                s8[label].append(spec_steps(m, 8))
                cos[label].append(1 - r["comparisons"].get(label, 1.0))
        print(f"\n{Path(arg).name}: {len(data['records'])} cases, {Path(data['model']).name}")
        print("| variant | per-token acceptance | first mismatch (tokens, median) | tokens per verify, k=4 | k=8 | damage (1-cos) |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for label in acc:
            print(f"| {label} | {st.mean(acc[label]):.1%} | {st.median(first[label]):.0f} | {st.mean(s4[label]):.2f} | "
                  f"{st.mean(s8[label]):.2f} | {st.mean(cos[label]):.5f} |")


if __name__ == "__main__":
    main()
