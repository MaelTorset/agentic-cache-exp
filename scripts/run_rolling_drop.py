"""Rolling drop of the oldest tool results (AKV-style observation masking at the KV level).

The m oldest blocks (h_0, d_0 ... h_{m-1}, d_{m-1}) are removed from the KV and the rest is shifted left,
with no recompute (what AKV and --cache-reuse do), or with the header line of the first remaining block
recomputed (the 16-token repair measured on single deletions). Shifts always happen before any copy,
because seq_add on cells shared through seq_cp also moves the source under --kv-unified.

- seq 0 clean: prefill without the dropped blocks
- seq 1 dropped, no repair; seq 3 dropped + header repair (seq 2 scratch)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_context_edit import DOCS, HEADER, N_BLOCKS, pick_docs  # noqa: E402

Q = ("\nQuestion: list the paths of the tool results above, one per line, in order, then write END.\nAnswer:\n")


def build(docs: list[Path], m: int, gen: int) -> dict:
    rel = [str(p.relative_to(DOCS.parent)) for p in docs]
    segs = [{"id": "header", "text": HEADER, "add_bos": True}]
    for k in range(N_BLOCKS):
        segs.append({"id": f"h{k}", "text": f"\n[tool result {k}: read {rel[k]}]\n"})
        segs.append({"id": f"d{k}", "text": docs[k].read_text(encoding="utf-8", errors="replace") + f"\n[end of tool result {k}]\n"})
    segs.append({"id": "question", "text": Q})
    full = ["header"] + [s for k in range(N_BLOCKS) for s in (f"h{k}", f"d{k}")]
    kept = ["header"] + [s for k in range(m, N_BLOCKS) for s in (f"h{k}", f"d{k}")]
    ops: list[dict] = []

    def prefill(seq: int, ch: list[str]) -> None:
        ops.append({"op": "eval", "seq": seq, "segment": ch[0], "pos": 0})
        ops.extend({"op": "eval", "seq": seq, "segment": b, "start_after_segment": a} for a, b in zip(ch, ch[1:]))

    def drop(seq: int) -> None:
        for k in range(m):
            for s in (f"h{k}", f"d{k}"):
                ops.append({"op": "remove", "seq": seq, "segment": s})
        for k in range(m):
            for s in (f"h{k}", f"d{k}"):
                ops.append({"op": "shift", "seq": seq, "start_after_segment": "header", "p1": -1,
                            "delta_segment": s, "direction": "negative"})

    prefill(0, kept)
    prefill(1, full)
    drop(1)
    prefill(3, full)
    drop(3)
    ops += [{"op": "copy", "from": 3, "to": 2}, {"op": "remove", "seq": 2, "from_segment": f"h{m}"},
            {"op": "eval", "seq": 2, "segment": f"h{m}", "start_after_segment": "header"},
            {"op": "remove", "seq": 3, "segment": f"h{m}"},
            {"op": "copy", "from": 2, "to": 3, "first_segment": f"h{m}", "last_segment": f"h{m}"}]
    for seq in (0, 1, 3):
        ops.append({"op": "eval", "seq": seq, "segment": "question", "start_after_segment": f"d{N_BLOCKS - 1}", "logits": True})
    ops += [{"op": "compare", "left": 0, "right": 1, "label": "no_repair"}, {"op": "compare", "left": 0, "right": 3, "label": "header_repair"}]
    for seq, label in ((0, "clean"), (1, "no_repair"), (3, "header_repair")):
        ops.append({"op": "generate", "seq": seq, "label": f"gen_{label}", "max_tokens": gen})
    return {"config": {"top_k": 20, "suppress_logs": True}, "metadata": {"mode": "rolling_drop", "m": m},
            "segments": segs, "ops": ops, "_paths": rel}


def main() -> None:
    model = os.environ["ACL_MODEL_PATH"]
    runner = os.environ.get("ACL_NATIVE_RUNNER", str(ROOT / "build" / "native-probes" / "semantic-kv-runner"))
    out = Path(os.environ["ACL_OUTPUT"])
    records = []
    for off in (0, 4, 9):
        os.environ["DOC_OFFSET"] = str(off)
        docs = pick_docs()
        for m in (1, 2, 4, 6):
            plan = build(docs, m, 96)
            paths = plan.pop("_paths")
            pp = out.with_suffix(f".plan-{off}-{m}.json")
            pp.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
            t0 = time.time()
            done = subprocess.run([runner, "-m", model, "--plan", str(pp), "--ctx", os.environ.get("ACL_CTX", "65536"),
                                   "--batch", "8192", "--threads", "8", "--seqs", "4", "--ngl", "99", "--kv-unified"],
                                  capture_output=True, text=True)
            pp.unlink()
            if done.returncode != 0:
                print(f"FAIL off{off} m{m}: {done.stdout[-300:]}", flush=True)
                continue
            nat = json.loads(done.stdout)
            records.append({"off": off, "m": m, "paths": paths,
                            "comparisons": {k: v["cosine_similarity"] for k, v in nat["comparisons"].items()},
                            "generations": {k: v["text"] for k, v in nat["generations"].items()}})
            print(f"off{off} m{m} {time.time() - t0:.1f}s", flush=True)
    out.write_text(json.dumps({"model": model, "records": records}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
