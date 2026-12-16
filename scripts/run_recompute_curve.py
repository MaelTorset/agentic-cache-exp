"""Selective recompute after a KV splice: how much of the contaminated suffix must be re-evaluated?

Follow-up to 2026-07-23-kv-splice-shift-only-probe ("Next: trace the recompute-ratio curve")
and 2026-07-25-attention-does-not-predict-splice-damage (damage follows the amount of context
computed after the span).

Same 36 cases as the span ablation. The suffix is cut into N_CHUNKS text segments. For each case
one runner invocation builds:

- seq 0 ``clean``: prefix, suffix chunks, query (the span never existed)
- seq 1 ``base``: prefix, span, suffix chunks; span removed and survivors shifted left
- seqs 2..: copies of ``base`` that re-evaluate the first j chunks (``head``, next to the hole)
  or the last j chunks (``tail``, next to the query), then evaluate the query

Re-evaluating a chunk at its own positions gives it a KV computed without the span, given that
the chunks before it are clean too. ``head`` with j = N_CHUNKS is a full suffix recompute and must
match ``clean`` exactly: that is the sanity check of the whole setup.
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

N_CHUNKS = 8
STEPS = (0, 1, 2, 4, 8)  # chunks re-evaluated: 0%, 12.5%, 25%, 50%, 100%


def split_text(text: str, n: int) -> list[str]:
    """Cut text into n pieces at line or sentence boundaries, roughly equal in size."""
    target = len(text) / n
    pieces, start = [], 0
    for i in range(1, n):
        cut = int(round(i * target))
        nl = text.find("\n", cut)
        dot = text.find(". ", cut)
        cands = [c for c in (nl, dot) if c != -1]
        cut = (min(cands) + 1) if cands else cut
        cut = max(cut, start + 1)
        pieces.append(text[start:cut])
        start = cut
    pieces.append(text[start:])
    return [p for p in pieces if p]


def build_plan(case: dict, generate_tokens: int, top_k: int = 20) -> tuple[dict, list[str], int]:
    chunks = split_text(case["suffix"], N_CHUNKS)
    n = len(chunks)
    cids = [f"suffix_{i}" for i in range(n)]
    segments = [{"id": "prefix", "text": case["prefix"], "add_bos": True}, {"id": "span", "text": case["span"]}]
    segments += [{"id": cid, "text": t} for cid, t in zip(cids, chunks)]
    segments.append({"id": "query", "text": case["query"]})

    def after(i: int) -> str:
        return "prefix" if i == 0 else cids[i - 1]

    ops: list[dict] = [{"op": "eval", "seq": 0, "segment": "prefix", "pos": 0}]
    for i, cid in enumerate(cids):
        ops.append({"op": "eval", "seq": 0, "segment": cid, "start_after_segment": after(i)})
    ops.append({"op": "eval", "seq": 0, "segment": "query", "start_after_segment": cids[-1], "logits": True})

    ops += [
        {"op": "eval", "seq": 1, "segment": "prefix", "pos": 0},
        {"op": "eval", "seq": 1, "segment": "span", "start_after_segment": "prefix"},
        {"op": "eval", "seq": 1, "segment": cids[0], "start_after_segment": "span"},
    ]
    for i in range(1, n):
        ops.append({"op": "eval", "seq": 1, "segment": cids[i], "start_after_segment": cids[i - 1]})
    ops += [
        {"op": "remove", "seq": 1, "segment": "span"},
        {"op": "shift", "seq": 1, "start_after_segment": "span", "p1": -1, "delta_segment": "span", "direction": "negative"},
    ]

    variants: list[str] = []
    seq = 2
    for strategy in ("head", "tail"):
        for j in STEPS:
            if strategy == "tail" and j in (0, n):
                continue  # identical to head 0 / head n
            jj = min(j, n)
            label = f"{strategy}_{j}"
            if strategy == "head":
                # rebuild the suffix: clean re-eval of the first jj chunks, then the stale KV of the rest
                ops.append({"op": "copy", "from": 1, "to": seq})
                if jj > 0:
                    ops.append({"op": "remove", "seq": seq, "from_segment": cids[0]})
                    for i in range(jj):
                        ops.append({"op": "eval", "seq": seq, "segment": cids[i], "start_after_segment": after(i)})
                    if jj < n:
                        ops.append({"op": "copy", "from": 1, "to": seq, "first_segment": cids[jj], "last_segment": cids[-1]})
            else:
                # drop the last jj chunks and re-evaluate them at the end of the sequence
                ops.append({"op": "copy", "from": 1, "to": seq})
                ops.append({"op": "remove", "seq": seq, "from_segment": cids[n - jj]})
                for i in range(n - jj, n):
                    ops.append({"op": "eval", "seq": seq, "segment": cids[i], "start_after_segment": after(i)})
            ops.append({"op": "eval", "seq": seq, "segment": "query", "start_after_segment": cids[-1], "logits": True})
            ops.append({"op": "compare", "left": 0, "right": seq, "label": label})
            if generate_tokens > 0:
                ops.append({"op": "generate", "seq": seq, "label": f"gen_{label}", "max_tokens": generate_tokens})
            variants.append(label)
            seq += 1
    if generate_tokens > 0:
        ops.append({"op": "generate", "seq": 0, "label": "gen_clean", "max_tokens": generate_tokens})

    plan = {
        "config": {"top_k": top_k, "suppress_logs": True},
        "metadata": {"mode": "recompute_curve", "case_id": case["id"], "n_chunks": n},
        "segments": segments,
        "ops": ops,
    }
    return plan, variants, seq


def main() -> None:
    model = os.environ["ACL_MODEL_PATH"]
    runner = Path(os.environ.get("ACL_NATIVE_RUNNER", str(ROOT / "build" / "native-probes" / "semantic-kv-runner")))
    ctx = os.environ.get("ACL_CTX", "32768")
    batch = os.environ.get("ACL_BATCH", "4096")
    threads = os.environ.get("ACL_THREADS", "8")
    gen = int(os.environ.get("ACL_GENERATE_TOKENS", "48"))
    out = Path(os.environ.get("ACL_OUTPUT", str(ROOT / "benchmark-results" / "recompute-curve.json")))
    only = os.environ.get("ACL_ONLY")

    cases = build_cases(ROOT / "examples" / "fixtures" / "shopbug-repo")
    if only:
        cases = [c for c in cases if only in c["id"]]
    records = []
    t_all = time.time()
    for k, case in enumerate(cases, 1):
        plan, variants, n_seqs = build_plan(case, gen)
        plan_path = out.with_suffix(f".plan-{case['id']}.json")
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        cmd = [str(runner), "-m", model, "--plan", str(plan_path), "--ctx", ctx, "--batch", batch, "--threads", threads, "--seqs", str(n_seqs), "--ngl", os.environ.get("ACL_NGL", "99"), "--kv-unified"]
        t0 = time.time()
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"runner failed on {case['id']}: {done.stderr[-2000:]}")
        native = json.loads(done.stdout)
        plan_path.unlink()
        records.append({"case": case["id"], "kind": case["span_kind"], "position": case["span_position"], "length": case["span_length"],
                        "variants": variants, "native": native, "seconds": round(time.time() - t0, 2)})
        print(f"[{k}/{len(cases)}] {case['id']} {time.time() - t0:.1f}s", flush=True)
    out.write_text(json.dumps({"model": model, "n_chunks": N_CHUNKS, "steps": STEPS, "records": records,
                               "seconds": round(time.time() - t_all, 1)}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
