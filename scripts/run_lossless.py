"""Lossless KV editing: how good is an edited (stale) KV cache as a speculative drafter for the clean one?

If the stale cache (span removed, or sub-agent branches stitched) drafts tokens and the clean cache only
verifies them, the output is exactly the clean output, by construction. What matters is the per-token
acceptance rate under teacher forcing, which the runner's ``verify`` op measures.

Two families, same cases as the earlier experiments:
- ``splice``: run_recompute_curve plans (span removed + shift, with head/tail recompute variants)
- ``fanin``: run_fanin plans (stitched sub-agent branches and repairs)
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
sys.path.insert(0, str(ROOT / "src"))

import run_fanin  # noqa: E402
import run_recompute_curve  # noqa: E402
from agentic_cache_lab.span_ablation_cases import build_cases  # noqa: E402


def splice_plan(case: dict, gen: int) -> tuple[dict, int]:
    plan, variants, n_seqs = run_recompute_curve.build_plan(case, 0)
    plan["ops"].append({"op": "generate", "seq": 0, "label": "gen_clean", "max_tokens": gen})
    for i, label in enumerate(variants):
        plan["ops"].append({"op": "verify", "seq": 2 + i, "scratch": n_seqs, "against": "gen_clean", "label": label})
    return plan, n_seqs + 1


def fanin_plan(case: dict, gen: int) -> tuple[dict, int]:
    plan = run_fanin.build_plan(case, 0)
    plan["ops"].append({"op": "generate", "seq": 0, "label": "gen_clean", "max_tokens": gen})
    for seq, label in zip((4, 5, 6, 7), run_fanin.VARIANTS):
        plan["ops"].append({"op": "verify", "seq": seq, "scratch": 8, "against": "gen_clean", "label": label})
    return plan, 9


def main() -> None:
    model = os.environ["ACL_MODEL_PATH"]
    runner = Path(os.environ.get("ACL_NATIVE_RUNNER", str(ROOT / "build" / "native-probes" / "semantic-kv-runner")))
    gen = int(os.environ.get("ACL_GENERATE_TOKENS", "64"))
    family = os.environ.get("ACL_FAMILY", "splice")
    out = Path(os.environ.get("ACL_OUTPUT", str(ROOT / "benchmark-results" / f"lossless-{family}.json")))
    only = os.environ.get("ACL_ONLY")
    if family == "splice":
        cases, build = build_cases(ROOT / "examples" / "fixtures" / "shopbug-repo"), splice_plan
    else:
        cases, build = run_fanin.build_cases(), fanin_plan
    cases = [c for c in cases if not only or only in c["id"]]
    records, t_all = [], time.time()
    for k, case in enumerate(cases, 1):
        plan, n_seqs = build(case, gen)
        plan_path = out.with_suffix(f".plan-{k}.json")
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        cmd = [str(runner), "-m", model, "--plan", str(plan_path), "--ctx", "32768", "--batch", "4096", "--threads", "8",
               "--seqs", str(n_seqs), "--ngl", os.environ.get("ACL_NGL", "99"), "--kv-unified"]
        t0 = time.time()
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"runner failed on {case['id']}: {done.stdout[-500:]} {done.stderr[-1500:]}")
        plan_path.unlink()
        nat = json.loads(done.stdout)
        records.append({"case": case["id"], "verifications": nat["verifications"], "clean": nat["generations"]["gen_clean"]["text"],
                        "comparisons": {k2: v["cosine_similarity"] for k2, v in nat["comparisons"].items()}})
        print(f"[{k}/{len(cases)}] {case['id']} {time.time() - t0:.1f}s", flush=True)
    out.write_text(json.dumps({"model": model, "family": family, "records": records,
                               "seconds": round(time.time() - t_all, 1)}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
