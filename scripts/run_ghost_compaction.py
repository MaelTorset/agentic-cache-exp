"""Ghost compaction: drop a tool result from the KV but keep the short note written right after it.

The note's KV was computed while the tool result was visible. If it absorbed the content, deleting the
result (remove + RoPE shift, zero prefill, zero decode) compacts the context for free. Note variant N0
only: the note text says nothing about the result,
so any gain over the floor is absorption in the KV.

Per case (block i of 8 is compacted):
- seq 0 full (A): every block, note n_i after d_i
- seq 1 ghost (B): A with d_i removed and the tail shifted left
- seq 2 text (C): clean prefill of the compacted text (h_i, n_i, no d_i)
- seq 3 floor (D): clean prefill without d_i and without n_i
- seq 4 ghost without note (E): chain without n_i, then d_i removed and shifted (= --cache-reuse today)
Question kinds: heading (first heading of block i), flag (a --flag only block i contains), secret.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_context_edit import DOCS, HEADER, N_BLOCKS, first_heading, pick_docs  # noqa: E402

NOTE = "\n[assistant: read it, continuing.]\n"
VARIANTS = {0: "full", 1: "ghost", 2: "text", 3: "floor", 4: "ghost_no_note"}
FLAG_RE = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]{2,}")


def unique_flag(bodies: list[str], i: int) -> str | None:
    others = "".join(b for k, b in enumerate(bodies) if k != i)
    for f in FLAG_RE.findall(bodies[i]):
        if f not in others:
            return f
    return None


def build_case(docs: list[Path], i: int, qkind: str) -> dict | None:
    rel = [str(p.relative_to(DOCS.parent)) for p in docs]
    bodies = [p.read_text(encoding="utf-8", errors="replace") for p in docs]
    if qkind == "heading":
        answer = first_heading(bodies[i])
        q = f"\nQuestion: quote the first heading line of tool result {i} exactly, then write END.\nAnswer:\n"
    elif qkind == "flag":
        answer = unique_flag(bodies, i)
        if answer is None:
            return None
        q = (f"\nQuestion: tool result {i} mentions a command-line flag starting with {answer[:4]}. "
             f"Write that flag exactly, then write END.\nAnswer:\n")
    else:
        answer = "dt_" + hashlib.sha256(f"{rel[i]}-{i}".encode()).hexdigest()[:20]
        bodies[i] = bodies[i] + f"\nDEPLOY_TOKEN={answer}\n"
        q = (f"\nQuestion: what is the exact DEPLOY_TOKEN value in tool result {i}? "
             f"Write it, or UNKNOWN if you cannot see it, then write END.\nAnswer:\n")
    segs = [{"id": "header", "text": HEADER, "add_bos": True}]
    for k in range(N_BLOCKS):
        segs.append({"id": f"h{k}", "text": f"\n[tool result {k}: read {rel[k]}]\n"})
        segs.append({"id": f"d{k}", "text": bodies[k] + f"\n[end of tool result {k}]\n"})
    segs += [{"id": f"n{i}", "text": NOTE}, {"id": "question", "text": q}]
    return {"id": f"block{i}__{qkind}", "block": i, "qkind": qkind, "answer": answer, "segments": segs}


def chain(i: int, with_d: bool, with_n: bool) -> list[str]:
    out = ["header"]
    for k in range(N_BLOCKS):
        out.append(f"h{k}")
        if k != i or with_d:
            out.append(f"d{k}")
        if k == i and with_n:
            out.append(f"n{k}")
    return out


def build_plan(case: dict, gen: int) -> dict:
    i = case["block"]
    ops: list[dict] = []

    def prefill(seq: int, ch: list[str]) -> None:
        ops.append({"op": "eval", "seq": seq, "segment": ch[0], "pos": 0})
        for a, b in zip(ch, ch[1:]):
            ops.append({"op": "eval", "seq": seq, "segment": b, "start_after_segment": a})

    prefill(0, chain(i, True, True))
    # seq 1 is prefilled on its own: seq_add on cells shared through seq_cp would also shift seq 0
    prefill(1, chain(i, True, True))
    ops += [{"op": "remove", "seq": 1, "segment": f"d{i}"},
            {"op": "shift", "seq": 1, "start_after_segment": f"d{i}", "p1": -1, "delta_segment": f"d{i}", "direction": "negative"}]
    prefill(2, chain(i, False, True))
    prefill(3, chain(i, False, False))
    prefill(4, chain(i, True, False))
    ops += [{"op": "remove", "seq": 4, "segment": f"d{i}"},
            {"op": "shift", "seq": 4, "start_after_segment": f"d{i}", "p1": -1, "delta_segment": f"d{i}", "direction": "negative"}]
    last = f"d{N_BLOCKS - 1}"
    for seq in VARIANTS:
        ops.append({"op": "eval", "seq": seq, "segment": "question", "start_after_segment": last, "logits": True})
    for seq, label in VARIANTS.items():
        if seq:
            ops.append({"op": "compare", "left": 0, "right": seq, "label": label})
    for seq, label in VARIANTS.items():
        ops.append({"op": "generate", "seq": seq, "label": f"gen_{label}", "max_tokens": gen})
    return {"config": {"top_k": 20, "suppress_logs": True}, "metadata": {"mode": "ghost_compaction", "case_id": case["id"]},
            "segments": case["segments"], "ops": ops}


def main() -> None:
    model = os.environ["ACL_MODEL_PATH"]
    runner = Path(os.environ.get("ACL_NATIVE_RUNNER", str(ROOT / "build" / "native-probes" / "semantic-kv-runner")))
    gen = int(os.environ.get("ACL_GENERATE_TOKENS", "48"))
    out = Path(os.environ.get("ACL_OUTPUT", str(ROOT / "benchmark-results" / "ghost-compaction.json")))
    docs = pick_docs()
    cases = [c for i in range(1, 7) for q in os.environ.get("QKINDS", "heading,flag,secret").split(",")
             if (c := build_case(docs, i, q)) is not None]
    records = []
    for k, case in enumerate(cases, 1):
        plan_path = out.with_suffix(f".plan-{k}.json")
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(build_plan(case, gen), ensure_ascii=False), encoding="utf-8")
        cmd = [str(runner), "-m", model, "--plan", str(plan_path), "--ctx", os.environ.get("ACL_CTX", "98304"), "--batch", "4096", "--threads", "8",
               "--seqs", "5", "--ngl", os.environ.get("ACL_NGL", "99"), "--kv-unified"]
        t0 = time.time()
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"runner failed on {case['id']}: {done.stdout[-500:]} {done.stderr[-1500:]}")
        plan_path.unlink()
        nat = json.loads(done.stdout)
        records.append({"id": case["id"], "block": case["block"], "qkind": case["qkind"], "answer": case["answer"],
                        "comparisons": {k2: v["cosine_similarity"] for k2, v in nat["comparisons"].items()},
                        "generations": {k2: v["text"] for k2, v in nat["generations"].items()}})
        print(f"[{k}/{len(cases)}] {case['id']} {time.time() - t0:.1f}s", flush=True)
    out.write_text(json.dumps({"model": model, "records": records}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
