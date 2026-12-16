"""Seam repair: after a KV splice, recompute only the first few tokens after the hole, in place.

The recompute curve showed that re-evaluating the suffix chunk next to the hole removes most of the
damage, while re-evaluating the chunk next to the query does almost nothing. This asks how small that
repair can get. llama.cpp cannot re-evaluate tokens in the middle of a sequence without truncating it,
so the repair is done out of place:

1. scratch seq = spliced state truncated at the hole, then the seam tokens evaluated at their positions
2. target seq = spliced state with only the seam cells removed, then the fresh seam cells copied in

The stale rest of the suffix is kept untouched. Seam segments are cumulative: ~4, ~16, ~64 characters.

- seq 0 clean, seq 1 spliced (no repair), seq 2 scratch, seqs 3..5 repaired with 1..3 seam segments
- seq 6 additionally drops and re-evaluates the whole suffix (exact anchor, must match clean)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_cache_lab.span_ablation_cases import build_cases  # noqa: E402

CUTS = (4, 16, 64)
SEAMS = ["seam_a", "seam_b", "seam_c"]
VARIANTS = ["no_repair", "seam_1", "seam_2", "seam_3", "full_suffix"]


def build_plan(case: dict, gen: int) -> dict:
    s = case["suffix"]
    pieces = [s[:CUTS[0]], s[CUTS[0]:CUTS[1]], s[CUTS[1]:CUTS[2]], s[CUTS[2]:]]
    segs = [{"id": "prefix", "text": case["prefix"], "add_bos": True}, {"id": "span", "text": case["span"]}]
    segs += [{"id": sid, "text": t} for sid, t in zip(SEAMS + ["rest"], pieces)]
    segs.append({"id": "query", "text": case["query"]})
    chain = ["prefix"] + SEAMS + ["rest"]

    def ev(seq, seg, after=None, **kw):
        op = {"op": "eval", "seq": seq, "segment": seg}
        op.update({"pos": 0} if after is None else {"start_after_segment": after})
        op.update(kw)
        return op

    ops = [ev(0, "prefix")] + [ev(0, chain[i], chain[i - 1]) for i in range(1, len(chain))] + [ev(0, "query", "rest", logits=True)]
    ops += [ev(1, "prefix"), ev(1, "span", "prefix"), ev(1, "seam_a", "span")]
    ops += [ev(1, chain[i], chain[i - 1]) for i in range(2, len(chain))]
    ops += [{"op": "remove", "seq": 1, "segment": "span"},
            {"op": "shift", "seq": 1, "start_after_segment": "span", "p1": -1, "delta_segment": "span", "direction": "negative"}]
    # scratch: truncate at the hole, recompute the three seam segments at their final positions
    ops += [{"op": "copy", "from": 1, "to": 2}, {"op": "remove", "seq": 2, "from_segment": "seam_a"}]
    ops += [ev(2, SEAMS[i], chain[i]) for i in range(3)]
    for k, seq in zip((1, 2, 3), (3, 4, 5)):
        ops.append({"op": "copy", "from": 1, "to": seq})
        ops += [{"op": "remove", "seq": seq, "segment": SEAMS[i]} for i in range(k)]
        ops.append({"op": "copy", "from": 2, "to": seq, "first_segment": "seam_a", "last_segment": SEAMS[k - 1]})
    ops += [{"op": "copy", "from": 1, "to": 6}, {"op": "remove", "seq": 6, "from_segment": "seam_a"}]
    ops += [ev(6, chain[i], chain[i - 1]) for i in range(1, len(chain))]
    for seq in (1, 3, 4, 5, 6):
        ops.append(ev(seq, "query", "rest", logits=True))
    for seq, label in zip((1, 3, 4, 5, 6), VARIANTS):
        ops.append({"op": "compare", "left": 0, "right": seq, "label": label})
    if gen > 0:
        for seq, label in zip((0, 1, 3, 4, 5, 6), ["clean"] + VARIANTS):
            ops.append({"op": "generate", "seq": seq, "label": f"gen_{label}", "max_tokens": gen})
    return {"config": {"top_k": 20, "suppress_logs": True}, "metadata": {"mode": "seam_repair", "case_id": case["id"]},
            "segments": segs, "ops": ops}


def main() -> None:
    model = os.environ["ACL_MODEL_PATH"]
    runner = Path(os.environ.get("ACL_NATIVE_RUNNER", str(ROOT / "build" / "native-probes" / "semantic-kv-runner")))
    gen = int(os.environ.get("ACL_GENERATE_TOKENS", "48"))
    out = Path(os.environ.get("ACL_OUTPUT", str(ROOT / "benchmark-results" / "seam-repair.json")))
    only = os.environ.get("ACL_ONLY")
    cases = [c for c in build_cases(ROOT / "examples" / "fixtures" / "shopbug-repo") if not only or only in c["id"]]
    records, t_all = [], time.time()
    for k, case in enumerate(cases, 1):
        plan_path = out.with_suffix(f".plan-{k}.json")
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(build_plan(case, gen)), encoding="utf-8")
        cmd = [str(runner), "-m", model, "--plan", str(plan_path), "--ctx", "32768", "--batch", "4096",
               "--threads", "8", "--seqs", "7", "--ngl", os.environ.get("ACL_NGL", "99"), "--kv-unified"]
        t0 = time.time()
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"runner failed on {case['id']}: {done.stdout[-500:]} {done.stderr[-1500:]}")
        plan_path.unlink()
        records.append({"case": case["id"], "kind": case["span_kind"], "position": case["span_position"],
                        "length": case["span_length"], "native": json.loads(done.stdout)})
        print(f"[{k}/{len(cases)}] {case['id']} {time.time() - t0:.1f}s", flush=True)
    out.write_text(json.dumps({"model": model, "cuts": CUTS, "records": records,
                               "seconds": round(time.time() - t_all, 1)}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
