"""KV fan-in: can an orchestrator merge its sub-agents' KV branches instead of re-prefilling their results?

Fork/join over the KV cache. Every sub-agent branches from the orchestrator's prefix and leaves its
result in its own sequence (prefix + result_i, computed without seeing the other results). The
orchestrator then needs prefix + result_1 + ... + result_k + query.

- seq 0 ``clean``: prefix, r0, r1, r2, query evaluated in order (today: re-prefill every result)
- seqs 1..3 branches: prefix + r_i at the position right after the prefix
- seq 4 ``stitched``: r_i KV copied out of each branch, RoPE-shifted to its final slot, no recompute
- seq 5 ``stitched_rc_last``: stitched, then the last result re-evaluated on top of the merge
- seq 6 ``stitched_rc_all_but_first``: stitched, r1 and r2 re-evaluated (r0 was computed in place anyway)
- seq 7 ``no_results``: prefix + query only, to check the results matter at all

Only the query is evaluated on ``stitched``: the merge costs zero prefill.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_cache_lab.span_ablation_cases import DEAD_FILES, FILLER_SENTENCE, QUERY, RELEVANT_FILES, TASK_FRAMING  # noqa: E402

FIXTURE = ROOT / "examples" / "fixtures" / "shopbug-repo"
QUERIES = {
    "path": QUERY,
    "value": "\nWhat SameSite value does buildSessionCookie currently set in development, and what should it be? Answer in one sentence.",
}
VARIANTS = ["stitched", "stitched_rc_last", "stitched_rc_all_but_first", "no_results"]


def result_text(i: int, path: str) -> str:
    body = (FIXTURE / path).read_text(encoding="utf-8")
    return f"\n[sub-agent {i + 1} result: read {path}]\n{body}"


def build_cases() -> list[dict]:
    cases = []
    for rel in RELEVANT_FILES:
        for dead_pair in itertools.combinations(DEAD_FILES, 2):
            for slot in range(3):
                files = list(dead_pair)
                files.insert(slot, rel)
                for qname, q in QUERIES.items():
                    rel_id = Path(rel).stem
                    cases.append({
                        "id": f"{rel_id}@{slot}__{'+'.join(Path(f).stem for f in dead_pair)}__{qname}",
                        "relevant": rel, "slot": slot, "query_kind": qname, "files": files,
                        "prefix": TASK_FRAMING + FILLER_SENTENCE * 3,
                        "results": [result_text(i, f) for i, f in enumerate(files)],
                        "query": q,
                    })
    return cases


def build_plan(case: dict, gen: int) -> dict:
    r = ["r0", "r1", "r2"]
    segs = [{"id": "prefix", "text": case["prefix"], "add_bos": True}]
    segs += [{"id": rid, "text": t} for rid, t in zip(r, case["results"])]
    segs.append({"id": "query", "text": case["query"]})
    ev = lambda seq, seg, after=None: ({"op": "eval", "seq": seq, "segment": seg, "pos": 0} if after is None
                                        else {"op": "eval", "seq": seq, "segment": seg, "start_after_segment": after})
    ops = [ev(0, "prefix"), ev(0, "r0", "prefix"), ev(0, "r1", "r0"), ev(0, "r2", "r1"), dict(ev(0, "query", "r2"), logits=True)]

    # orchestrator prefix once, each sub-agent forks from it
    ops.append(ev(1, "prefix"))
    for b in (2, 3):
        ops.append({"op": "copy", "from": 1, "to": b})
    for b, rid in zip((1, 2, 3), r):
        ops.append(ev(b, rid, "prefix"))

    # join: move r1 behind r0, r2 behind r0+r1, inside their own branches, then copy them out
    ops.append({"op": "shift", "seq": 2, "start_after_segment": "prefix", "p1": -1, "delta_seq": 1, "delta_segment": "r0", "direction": "positive"})
    ops.append({"op": "shift", "seq": 3, "start_after_segment": "prefix", "p1": -1, "delta_seq": 1, "delta_segment": "r0", "direction": "positive"})
    ops.append({"op": "shift", "seq": 3, "start_after_segment": "prefix", "p1": -1, "delta_seq": 2, "delta_segment": "r1", "direction": "positive"})
    ops.append({"op": "copy", "from": 1, "to": 4})
    ops.append({"op": "copy", "from": 2, "to": 4, "first_segment": "r1", "last_segment": "r1"})
    ops.append({"op": "copy", "from": 3, "to": 4, "first_segment": "r2", "last_segment": "r2"})

    ops.append({"op": "copy", "from": 4, "to": 5})
    ops += [{"op": "remove", "seq": 5, "from_segment": "r2"}, ev(5, "r2", "r1")]
    ops.append({"op": "copy", "from": 4, "to": 6})
    ops += [{"op": "remove", "seq": 6, "from_segment": "r1"}, ev(6, "r1", "r0"), ev(6, "r2", "r1")]
    ops.append({"op": "copy", "from": 1, "to": 7})
    ops.append({"op": "remove", "seq": 7, "from_segment": "r0"})
    ops.append(dict(ev(7, "query", "prefix"), logits=True))

    for seq, label in zip((4, 5, 6), VARIANTS[:3]):
        ops.append(dict(ev(seq, "query", "r2"), logits=True))
    for seq, label in zip((4, 5, 6, 7), VARIANTS):
        ops.append({"op": "compare", "left": 0, "right": seq, "label": label})
    if gen > 0:
        for seq, label in zip((0, 4, 5, 6, 7), ["clean"] + VARIANTS):
            ops.append({"op": "generate", "seq": seq, "label": f"gen_{label}", "max_tokens": gen})
    return {"config": {"top_k": 20, "suppress_logs": True},
            "metadata": {"mode": "kv_fanin", "case_id": case["id"]}, "segments": segs, "ops": ops}


def main() -> None:
    model = os.environ["ACL_MODEL_PATH"]
    runner = Path(os.environ.get("ACL_NATIVE_RUNNER", str(ROOT / "build" / "native-probes" / "semantic-kv-runner")))
    gen = int(os.environ.get("ACL_GENERATE_TOKENS", "48"))
    out = Path(os.environ.get("ACL_OUTPUT", str(ROOT / "benchmark-results" / "kv-fanin.json")))
    only = os.environ.get("ACL_ONLY")
    cases = [c for c in build_cases() if not only or only in c["id"]]
    records, t_all = [], time.time()
    for k, case in enumerate(cases, 1):
        plan_path = out.with_suffix(f".plan-{k}.json")
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(build_plan(case, gen)), encoding="utf-8")
        cmd = [str(runner), "-m", model, "--plan", str(plan_path), "--ctx", "32768", "--batch", "4096",
               "--threads", "8", "--seqs", "8", "--ngl", os.environ.get("ACL_NGL", "99"), "--kv-unified"]
        t0 = time.time()
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"runner failed on {case['id']}: {done.stdout[-500:]} {done.stderr[-1500:]}")
        plan_path.unlink()
        records.append({k2: case[k2] for k2 in ("id", "relevant", "slot", "query_kind", "files")} | {"native": json.loads(done.stdout)})
        print(f"[{k}/{len(cases)}] {case['id']} {time.time() - t0:.1f}s", flush=True)
    out.write_text(json.dumps({"model": model, "records": records, "seconds": round(time.time() - t_all, 1)}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
