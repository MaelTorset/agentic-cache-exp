#!/usr/bin/env python3
"""Shared-prefix sub-agent benchmark against a running llama-server.

usage: bench.py --url http://127.0.0.1:8099 --mode concurrent|staggered|ideal --n 4 --prefix-tokens 20000 --out result.json
"""
import argparse, json, threading, time, urllib.request, pathlib

import os
DOCS = sorted(pathlib.Path(os.environ.get("DOCS_DIR", str(pathlib.Path.home() / "oss/llama-srv/docs"))).rglob("*.md"))


def post(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def tokenize(url, text):
    return post(url, "/tokenize", {"content": text})["tokens"]


def build_prefix(url, n_tokens):
    # deterministic "system prompt + tools" text from the llama.cpp docs
    text = "You are a coding sub-agent. Tool reference and project documentation follow.\n\n"
    for p in DOCS:
        text += p.read_text(errors="ignore") + "\n\n"
        if len(text) > n_tokens * 6:
            break
    toks = tokenize(url, text)
    assert len(toks) >= n_tokens, f"not enough doc text: {len(toks)} tokens"
    return toks[:n_tokens]


def suffix(url, i):
    task = f"\n\n### Task {i}\nYou are sub-agent number {i}. " + " ".join(
        f"Step {j}: inspect component {i}-{j}, list its inputs, outputs and failure modes, and report them." for j in range(12))
    return tokenize(url, task)


def complete(url, tokens, slot=None, n_predict=8):
    body = {"prompt": tokens, "n_predict": n_predict, "cache_prompt": True, "temperature": 0, "stream": True}
    if slot is not None:
        body["id_slot"] = slot
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, timings = None, {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            d = json.loads(line[5:])
            if first is None and d.get("content"):
                first = time.perf_counter()
            if d.get("stop"):
                timings = d.get("timings", {})
                if first is None:
                    first = time.perf_counter()
    return t0, first, timings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--mode", required=True, choices=["concurrent", "staggered", "ideal"])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--prefix-tokens", type=int, default=20000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    prefix = build_prefix(a.url, a.prefix_tokens)
    sufs = [suffix(a.url, i) for i in range(a.n)]
    res = []
    start = time.perf_counter()

    if a.mode == "ideal":
        # one slot: the first request prefills P+s0, the others reuse the cached prefix and prefill only their suffix
        for i in range(a.n):
            t0, first, tm = complete(a.url, prefix + sufs[i], slot=0)
            res.append({"i": i, "t0": t0 - start, "ttft": first - t0, "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms")})
        # ideal shared server: prefix once + every suffix; ttft_all = first full prefill + the other suffix prefills
        ideal_all = res[0]["prompt_ms"] / 1000 + sum(r["prompt_ms"] for r in res[1:]) / 1000
        out = {"mode": a.mode, "n": a.n, "prefix_tokens": len(prefix), "requests": res, "ttft_all_s": ideal_all}
    else:
        threads, lock = [], threading.Lock()

        def run(i):
            t0, first, tm = complete(a.url, prefix + sufs[i], slot=i)
            with lock:
                res.append({"i": i, "t0": t0 - start, "first": first - start, "ttft": first - t0, "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms")})

        for i in range(a.n):
            th = threading.Thread(target=run, args=(i,))
            th.start()
            threads.append(th)
            if a.mode == "staggered":
                # next sub-agent starts once the previous one has begun decoding
                while True:
                    with lock:
                        if any(r["i"] == i for r in res):
                            break
                    time.sleep(0.05)
        for th in threads:
            th.join()
        out = {"mode": a.mode, "n": a.n, "prefix_tokens": len(prefix), "requests": sorted(res, key=lambda r: r["i"]),
               "ttft_all_s": max(r["first"] for r in res)}

    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "requests"}))
    for r in out["requests"]:
        print(r)


if __name__ == "__main__":
    main()
