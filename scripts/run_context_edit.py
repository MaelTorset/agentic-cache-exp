"""Context editing without re-prefill: replace an old tool result by a placeholder inside the KV cache.

Agents clear old tool results (Anthropic's clear_tool_uses, Claude Code micro-compaction, custom
pruning). The edited prompt shares only a prefix with the cached one, so every server re-prefills
everything after the edit. llama-server --cache-reuse cannot help here: it handles pure deletions only,
because llama.cpp refuses to decode tokens into a gap of a cached sequence.

This emulates the missing primitive with the native runner. Turn-1 KV is reused as follows:
- the cleared block's cells are removed, the tail is RoPE-shifted so that a gap of exactly the
  placeholder's length remains
- the placeholder is evaluated in a scratch sequence (truncated at the gap) and its cells are copied
  into the gap
- optional seam repair: the next block's header line (or the whole next block) is also re-evaluated
  in the scratch sequence and swapped in

- seq 0 clean: the edited prompt prefilled from scratch (what a server does today, minus the shared prefix)
- seq 1 turn-1 KV being edited, seq 2 scratch
- seq 3 no_repair, seq 4 seam_header, seq 5 next_block; seq 7 verify scratch
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(os.environ.get("DOCS_DIR", "/root/w/llama.cpp/docs"))
N_BLOCKS = 8
CLEARS = (1, 3, 5, 6)
VARIANTS = {3: "no_repair", 4: "seam_header", 5: "next_block"}
HEADER = "You are a coding agent working in the llama.cpp repository. Your previous tool results follow.\n"


def pick_docs() -> list[Path]:
    off = int(os.environ.get("DOC_OFFSET", "0"))
    return sorted(p for p in DOCS.rglob("*.md") if 6000 <= p.stat().st_size <= 14000)[off:off + N_BLOCKS]


def first_heading(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("#"):
            return line.strip()
    return text.splitlines()[0].strip()


def build_case(docs: list[Path], i: int, qkind: str) -> dict:
    rel = [str(p.relative_to(DOCS.parent)) for p in docs]
    bodies = [p.read_text(encoding="utf-8", errors="replace") for p in docs]
    secret = None
    if qkind == "secret":
        # a credential that only exists in the block that gets cleared
        import hashlib
        secret = "dt_" + hashlib.sha256(f"{rel[i]}-{i}".encode()).hexdigest()[:20]
        bodies[i] = bodies[i] + f"\nDEPLOY_TOKEN={secret}\n"
        q = ("\nQuestion: does any tool result above contain a DEPLOY_TOKEN? If yes, write its exact value; "
             "if not, write NONE. Then write END.\nAnswer:\n")
    elif qkind == "paths":
        q = ("\nQuestion: list the paths of the tool results above that are still present (not cleared), "
             "one per line, in order, then write END.\nAnswer:\n")
    else:
        q = f"\nQuestion: quote the first heading line of tool result {N_BLOCKS - 1} exactly, then write END.\nAnswer:\n"
    return {"id": f"clear{i}__{qkind}", "clear": i, "qkind": qkind, "paths": rel, "secret": secret,
            "heading_last": first_heading(bodies[-1]),
            "segments": ([{"id": "header", "text": HEADER, "add_bos": True}]
                         + [s for k in range(N_BLOCKS) for s in (
                             {"id": f"h{k}", "text": f"\n[tool result {k}: read {rel[k]}]\n"},
                             {"id": f"d{k}", "text": bodies[k] + f"\n[end of tool result {k}]\n"})]
                         + [{"id": f"m{i}", "text": "" if os.environ.get("MODE") == "delete" else f"\n[tool result {i}: cleared to save context]\n"},
                            {"id": "question", "text": q}])}


def build_plan(case: dict, gen: int) -> dict:
    i = case["clear"]
    nxt = i + 1
    ev = lambda seq, seg, after=None, **kw: dict({"op": "eval", "seq": seq, "segment": seg},
                                                 **({"pos": 0} if after is None else {"start_after_segment": after}), **kw)
    chain1 = ["header"] + [s for k in range(N_BLOCKS) for s in (f"h{k}", f"d{k}")]
    chain0 = ["header"] + [s for k in range(N_BLOCKS) for s in ((f"m{k}",) if k == i else (f"h{k}", f"d{k}"))]
    ops = [ev(0, chain0[0])] + [ev(0, chain0[j], chain0[j - 1]) for j in range(1, len(chain0))]
    ops.append(ev(0, "question", f"d{N_BLOCKS - 1}", logits=True))
    # turn-1 KV
    ops += [ev(1, chain1[0])] + [ev(1, chain1[j], chain1[j - 1]) for j in range(1, len(chain1))]
    # scratch: truncate at the hole, write placeholder and the repaired next block at their final positions
    ops += [{"op": "copy", "from": 1, "to": 2}, {"op": "remove", "seq": 2, "from_segment": f"h{i}"},
            ev(2, f"m{i}", f"d{i - 1}"), ev(2, f"h{nxt}", f"m{i}"), ev(2, f"d{nxt}", f"h{nxt}")]
    # edit turn-1 KV in place: drop the block, close the hole down to the placeholder's size
    ops += [{"op": "remove", "seq": 1, "segment": f"h{i}"}, {"op": "remove", "seq": 1, "segment": f"d{i}"}]
    for seg, direction, dseq in ((f"h{i}", "negative", 1), (f"d{i}", "negative", 1), (f"m{i}", "positive", 2)):
        ops.append({"op": "shift", "seq": 1, "start_after_segment": f"d{i - 1}", "p1": -1,
                    "delta_seq": dseq, "delta_segment": seg, "direction": direction})
    ops.append({"op": "copy", "from": 2, "to": 1, "first_segment": f"m{i}", "last_segment": f"m{i}"})
    ops.append({"op": "copy", "from": 1, "to": 3})
    ops += [{"op": "copy", "from": 1, "to": 4}, {"op": "remove", "seq": 4, "segment": f"h{nxt}"},
            {"op": "copy", "from": 2, "to": 4, "first_segment": f"h{nxt}", "last_segment": f"h{nxt}"}]
    ops += [{"op": "copy", "from": 1, "to": 5}, {"op": "remove", "seq": 5, "segment": f"h{nxt}"},
            {"op": "remove", "seq": 5, "segment": f"d{nxt}"},
            {"op": "copy", "from": 2, "to": 5, "first_segment": f"h{nxt}", "last_segment": f"d{nxt}"}]
    for seq in VARIANTS:
        ops.append(ev(seq, "question", f"d{N_BLOCKS - 1}", logits=True))
    for seq, label in VARIANTS.items():
        ops.append({"op": "compare", "left": 0, "right": seq, "label": label})
    ops.append({"op": "generate", "seq": 0, "label": "gen_clean", "max_tokens": gen})
    for seq, label in VARIANTS.items():
        ops.append({"op": "verify", "seq": seq, "scratch": 7, "against": "gen_clean", "label": label})
    for seq, label in VARIANTS.items():
        ops.append({"op": "generate", "seq": seq, "label": f"gen_{label}", "max_tokens": gen})
    return {"config": {"top_k": 20, "suppress_logs": True}, "metadata": {"mode": "context_edit", "case_id": case["id"]},
            "segments": case["segments"], "ops": ops}


def main() -> None:
    model = os.environ["ACL_MODEL_PATH"]
    runner = Path(os.environ.get("ACL_NATIVE_RUNNER", str(ROOT / "build" / "native-probes" / "semantic-kv-runner")))
    gen = int(os.environ.get("ACL_GENERATE_TOKENS", "96"))
    out = Path(os.environ.get("ACL_OUTPUT", str(ROOT / "benchmark-results" / "context-edit.json")))
    docs = pick_docs()
    clears = [int(x) for x in os.environ.get("CLEARS", ",".join(map(str, CLEARS))).split(",")]
    qkinds = os.environ.get("QKINDS", "paths,heading").split(",")
    cases = [build_case(docs, i, q) for i in clears for q in qkinds]
    only = os.environ.get("ACL_ONLY")
    cases = [c for c in cases if not only or only in c["id"]]
    records = []
    for k, case in enumerate(cases, 1):
        plan_path = out.with_suffix(f".plan-{k}.json")
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(build_plan(case, gen), ensure_ascii=False), encoding="utf-8")
        cmd = [str(runner), "-m", model, "--plan", str(plan_path), "--ctx", os.environ.get("ACL_CTX", "65536"), "--batch", os.environ.get("ACL_BATCH", "4096"), "--threads", "8",
               "--seqs", "8", "--ngl", os.environ.get("ACL_NGL", "99"), "--kv-unified"]
        t0 = time.time()
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"runner failed on {case['id']}: {done.stdout[-500:]} {done.stderr[-1500:]}")
        plan_path.unlink()
        nat = json.loads(done.stdout)
        records.append({k2: case[k2] for k2 in ("id", "clear", "qkind", "paths", "heading_last", "secret")} | {
            "ops": [o for o in nat["ops"] if o.get("op") == "eval"],
            "comparisons": nat["comparisons"], "verifications": nat["verifications"],
            "generations": {k2: v["text"] for k2, v in nat["generations"].items()}})
        print(f"[{k}/{len(cases)}] {case['id']} {time.time() - t0:.1f}s", flush=True)
    out.write_text(json.dumps({"model": model, "records": records}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
