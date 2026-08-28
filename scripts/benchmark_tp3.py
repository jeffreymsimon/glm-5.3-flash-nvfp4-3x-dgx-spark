#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Concurrency sweep for a TP=3 GLM-5.3-Flash deployment.

Measures aggregate throughput at several concurrency levels and reports both
the aggregate (what the cluster delivers) and the per-stream rate (what one
caller experiences).

Safety/measurement rules:
  * Run against the HEAD NODE ONLY.
  * By default, refuse to benchmark if vLLM reports running/waiting requests.
    Use --allow-busy only when intentionally measuring a loaded service.
  * Thinking is OFF by default so each run measures a comparable decode path.
  * Validate TP3 correctness before and after every tuning sweep.

Usage:
    benchmark_tp3.py [--host HOST:PORT] [--model NAME] [--max-tokens N]
                     [--concurrency 1,2,4,8,16,24,32] [--runs N]
                     [--thinking] [--allow-busy] [--json OUT]
"""
import argparse
import datetime as dt
import json
import re
import statistics
import threading
import time
import urllib.request


def fetch_model_id(base):
    """Ask the server what it is serving, so the caller need not hardcode it."""
    with urllib.request.urlopen(f"{base}/v1/models", timeout=20) as r:
        return json.load(r)["data"][0]["id"]


def endpoint_load(base):
    """Return current vLLM running/waiting request counts when metrics expose them."""
    try:
        with urllib.request.urlopen(f"{base}/metrics", timeout=10) as r:
            text = r.read().decode("utf-8", errors="replace")
    except Exception:  # metrics availability should not make the benchmark unusable
        return None

    def metric(name):
        # Accept both current vLLM names and prefixed variants.
        matches = re.findall(
            rf"^(?:vllm:)?{re.escape(name)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)$",
            text,
            flags=re.MULTILINE,
        )
        return sum(float(x) for x in matches) if matches else 0.0

    return {
        "running": metric("num_requests_running"),
        "waiting": metric("num_requests_waiting"),
    }


def assert_idle(base, allow_busy):
    load = endpoint_load(base)
    if load is None:
        print("warning  : /metrics unavailable; cannot prove endpoint is idle", flush=True)
        return None
    busy = load["running"] > 0 or load["waiting"] > 0
    if busy and not allow_busy:
        raise SystemExit(
            "refusing benchmark: endpoint is busy "
            f"(running={load['running']:.0f}, waiting={load['waiting']:.0f}); "
            "stop other traffic or pass --allow-busy intentionally"
        )
    return load


def one_request(base, model, prompt, max_tokens, thinking, out, idx):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if not thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=600))
        usage = d.get("usage", {})
        out.append({
            "i": idx,
            "latency_s": time.time() - t0,
            "completion_tokens": usage.get("completion_tokens", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
        })
    except Exception as exc:  # report individual failures; don't crash the sweep
        out.append({"i": idx, "latency_s": -1, "completion_tokens": 0,
                    "prompt_tokens": 0, "error": str(exc)})


def run_level(base, model, prompt, max_tokens, thinking, n):
    """Fire n requests at once and time the whole batch."""
    results = []
    threads = [threading.Thread(target=one_request,
                                args=(base, model, prompt, max_tokens,
                                      thinking, results, i))
               for i in range(n)]
    w0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - w0

    ok = [r for r in results if r["latency_s"] > 0]
    if not ok:
        return {"concurrency": n, "ok": 0, "of": n, "failed": True,
                "requests": results}

    total_out = sum(r["completion_tokens"] for r in ok)
    mean_latency = statistics.mean(r["latency_s"] for r in ok)
    return {
        "concurrency": n,
        "ok": len(ok),
        "of": n,
        "wall_s": round(wall, 2),
        "output_tokens": total_out,
        "aggregate_tok_s": round(total_out / wall, 1),
        "per_stream_tok_s": round(total_out / len(ok) / mean_latency, 1),
        "mean_latency_s": round(mean_latency, 2),
        "requests": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1:8888",
                    help="head node HOST:PORT (workers serve nothing)")
    ap.add_argument("--model", default=None,
                    help="model id; discovered from /v1/models if omitted")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--concurrency", default="1,2,4,8,16,24,32",
                    help="comma-separated levels; defaults extend beyond the old max-num-seqs=8 ceiling")
    ap.add_argument("--runs", type=int, default=3,
                    help="repeats per level; >1 so an outlier is visible")
    ap.add_argument("--thinking", action="store_true",
                    help="leave reasoning ON (default is off for repeatability)")
    ap.add_argument("--allow-busy", action="store_true",
                    help="benchmark even if /metrics reports other requests")
    ap.add_argument("--prompt",
                    default="Write a Python function that merges two sorted "
                            "lists. Explain briefly.")
    ap.add_argument("--json", default=None, help="write raw results here")
    args = ap.parse_args()

    base = f"http://{args.host}"
    before_load = assert_idle(base, args.allow_busy)
    model = args.model or fetch_model_id(base)
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    if not levels or any(x < 1 for x in levels):
        raise SystemExit("--concurrency must contain positive integers")

    started_at = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()

    print(f"target   : {base}", flush=True)
    print(f"model    : {model}", flush=True)
    print(f"tokens   : {args.max_tokens} per completion, temperature 0", flush=True)
    print(f"thinking : {'ON' if args.thinking else 'off'}", flush=True)
    print(f"runs     : {args.runs} per level", flush=True)
    if before_load is not None:
        print(f"load     : running={before_load['running']:.0f} waiting={before_load['waiting']:.0f}\n", flush=True)
    else:
        print(flush=True)

    all_results = []
    for n in levels:
        per_level = []
        for _ in range(args.runs):
            r = run_level(base, model, args.prompt, args.max_tokens,
                          args.thinking, n)
            all_results.append(r)
            if r.get("failed"):
                print(f"cc={n:<3} ALL REQUESTS FAILED", flush=True)
                continue
            per_level.append(r["aggregate_tok_s"])
            print(f"cc={n:<3} wall={r['wall_s']:6.2f}s  ok={r['ok']}/{r['of']}  "
                  f"aggregate={r['aggregate_tok_s']:6.1f} tok/s  "
                  f"per-stream={r['per_stream_tok_s']:5.1f} tok/s", flush=True)
        if len(per_level) > 1:
            median = statistics.median(per_level)
            spread = (max(per_level) - min(per_level)) / median if median else 0.0
            flag = "   <-- wide spread, check for other traffic" if spread > 0.25 else ""
            print(f"      median={median:6.1f} tok/s  spread={spread * 100:.0f}%{flag}", flush=True)
        print(flush=True)

    after_load = endpoint_load(base)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"target": base, "model": model,
                       "max_tokens": args.max_tokens,
                       "thinking": args.thinking,
                       "prompt": args.prompt,
                       "concurrency": levels,
                       "runs": args.runs,
                       "allow_busy": args.allow_busy,
                       "endpoint_load_before": before_load,
                       "endpoint_load_after": after_load,
                       "started_at": started_at,
                       "finished_at": dt.datetime.now(dt.UTC).replace(
                           microsecond=0).isoformat(),
                       "results": all_results},
                      fh, indent=2)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
