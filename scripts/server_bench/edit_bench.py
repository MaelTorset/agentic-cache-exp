"""Agent context editing on llama-server: what does --cache-reuse buy, and what does it cost in output?

Scenario: an agent holds 8 tool results in context (llama.cpp docs files). On the next turn it clears
one or more old tool results (like Anthropic's clear_tool_uses context editing, or any agent pruning
its context) and asks a question. Without cache reuse, llama-server re-prefills everything after the
first cleared result. With n_cache_reuse, it shifts the KV of the matching chunks after the hole.

For each clearing pattern: warm the slot with the full turn-1 prompt, then send the edited turn-2
prompt with n_cache_reuse = 0 (exact reference) and = REUSE, re-warming in between. Records prompt
tokens evaluated, prompt time, and the greedy answer.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

URL = os.environ.get("URL", "http://127.0.0.1:8099")
DOCS = Path(os.environ.get("DOCS_DIR", "/root/w/llama.cpp/docs"))
REUSE = int(os.environ.get("REUSE", "256"))
ROUNDS = int(os.environ.get("ROUNDS", "2"))
N_PREDICT = int(os.environ.get("N_PREDICT", "96"))

PATTERNS = {"clear_1": [1], "clear_4": [4], "clear_6": [6], "clear_1_3_5": [1, 3, 5]}


def pick_docs(n: int = 8) -> list[Path]:
    files = sorted(p for p in DOCS.rglob("*.md") if 6000 <= p.stat().st_size <= 14000)
    return files[:n]


def block(i: int, path: Path) -> str:
    rel = path.relative_to(DOCS.parent)
    return f"\n[tool result {i}: read {rel}]\n{path.read_text(encoding='utf-8', errors='replace')}\n[end of tool result {i}]\n"


def cleared(i: int) -> str:
    return f"\n[tool result {i}: cleared to save context]\n"


HEADER = "You are a coding agent working in the llama.cpp repository. Your previous tool results follow.\n"
QUESTION = ("\nQuestion: list the paths of the tool results above that are still present (not cleared), "
            "one per line, in order, then write END.\nAnswer:\n")


def post(payload: dict) -> dict:
    req = urllib.request.Request(URL + "/completion", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def run(prompt: str, reuse: int, n_predict: int) -> dict:
    t0 = time.time()
    out = post({"prompt": prompt, "n_predict": n_predict, "temperature": 0, "cache_prompt": True, "id_slot": 0,
                "n_cache_reuse": reuse, "samplers": ["top_k"], "top_k": 1})
    tm = out.get("timings", {})
    return {"prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "cache_n": tm.get("cache_n"),
            "wall_s": round(time.time() - t0, 3), "text": out.get("content", "")}


def main() -> None:
    docs = pick_docs()
    blocks = [block(i, p) for i, p in enumerate(docs)]
    paths = [str(p.relative_to(DOCS.parent)) for p in docs]
    turn1 = HEADER + "".join(blocks) + QUESTION
    results = {"docs": paths, "reuse": REUSE, "runs": []}
    for name, clear in PATTERNS.items():
        mode = os.environ.get("MODE", "marker")  # marker: replace with a placeholder, delete: drop the block
        turn2 = HEADER + "".join((cleared(i) if mode == "marker" else "") if i in clear else b for i, b in enumerate(blocks)) + QUESTION
        expected = [p for i, p in enumerate(paths) if i not in clear]
        for rnd in range(ROUNDS):
            for reuse in (0, REUSE):
                run(turn1, 0, 1)  # warm the slot with the turn-1 context
                r = run(turn2, reuse, N_PREDICT)
                r.update({"pattern": name, "round": rnd, "reuse": reuse, "expected": expected,
                          "cleared": [paths[i] for i in clear]})
                results["runs"].append(r)
                print(json.dumps({k: r[k] for k in ("pattern", "round", "reuse", "prompt_n", "prompt_ms", "cache_n")}), flush=True)
    Path(os.environ.get("OUT", "/root/results/edit_bench.json")).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
