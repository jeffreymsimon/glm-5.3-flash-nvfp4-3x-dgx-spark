# TP=3 performance tuning plan

This branch deliberately separates **safe, high-confidence tuning** from
**experimental runtime changes**. The correctness target is unchanged: every
profile must pass `scripts/validate_tp3.sh` before and after a throughput run.
A faster profile that fails any validation probe is a failed profile.

## What changed now

### Safe test default: `MAX_NUM_SEQS=16`

The validated baseline used `MAX_NUM_SEQS=8`. At client concurrency 16 it
still produced about 115 tok/s aggregate, but those requests executed in two
scheduler waves. The 3-Spark layout has materially more per-rank memory
headroom than the 2-Spark layout, so the first controlled test is to allow 16
active sequences while holding the rest of the validated runtime constant:

- `GPU_MEM_UTIL=0.80`
- `KV_CACHE_DTYPE=fp8_e4m3`
- `MTP_TOKENS=4`
- `MOE_BACKEND=marlin`
- eager execution enabled
- `RAY_memory_usage_threshold=0.99`

No claim is made that 16 is the final optimum. It is the next A/B point.

### Benchmark safety

`scripts/benchmark_tp3.py` now defaults to concurrency
`1,2,4,8,16,24,32` and checks `/metrics` before starting. It refuses to run
when vLLM reports running or waiting requests unless `--allow-busy` is passed
explicitly.

### CUDA graphs: experimental only

The stock launcher has two eager controls: `ENFORCE_EAGER=1`, and the Marlin
branch also appends `--enforce-eager` unconditionally. Therefore simply
setting `ENFORCE_EAGER=0` does **not** test CUDA graphs with Marlin.

`scripts/start_perf.sh` fixes that only in a temporary copy of the launcher
when `PERF_CUDA_GRAPHS=1`. The repository's `start.sh` is not modified on
disk and the normal path remains eager. This graph path is intentionally not
the default because GLM-5.3 + Marlin + TP3 + GB10 graph stability has not yet
been established on this stack.

## Test 1 — safe scheduler A/B

Start from the same model, prompt, MTP setting and otherwise-idle cluster used
for the original baseline.

```bash
# Known baseline
MAX_NUM_SEQS=8 ./start.sh restart
scripts/validate_tp3.sh 127.0.0.1:8888
scripts/benchmark_tp3.py --concurrency 1,2,4,8,16,24,32 --runs 3 \
  --json results/perf-seqs8.json
scripts/validate_tp3.sh 127.0.0.1:8888

# First tuning candidate
MAX_NUM_SEQS=16 ./start.sh restart
scripts/validate_tp3.sh 127.0.0.1:8888
scripts/benchmark_tp3.py --concurrency 1,2,4,8,16,24,32 --runs 3 \
  --json results/perf-seqs16.json
scripts/validate_tp3.sh 127.0.0.1:8888
```

If 16 is stable and aggregate throughput is still climbing at cc16, continue
with `MAX_NUM_SEQS=24` and then `32`, one boot and one result artifact per
setting. Do not raise `GPU_MEM_UTIL` at the same time; otherwise the result
cannot be attributed to scheduler capacity.

Stop increasing `MAX_NUM_SEQS` when any of these occurs:

- aggregate tok/s no longer improves materially;
- per-stream latency becomes unacceptable for the intended agent workload;
- Ray/vLLM reports memory pressure, actor death, or allocation failure;
- any TP3 validation probe changes or fails.

## Test 2 — memory budget only after scheduler saturation

Once the best `MAX_NUM_SEQS` is known, hold it fixed and test memory budget in
small steps:

```text
GPU_MEM_UTIL = 0.80 -> 0.82 -> 0.84 -> 0.86
```

A higher memory budget is useful only if it enables more useful concurrency or
context without Ray/UMA instability. It is not expected to be a major
single-stream decode optimization by itself. Keep
`RAY_memory_usage_threshold=0.99` and watch host free memory/swap as well as
vLLM's own allocation logs.

## Test 3 — MTP sweep

After scheduler and memory settings are fixed, compare:

```text
MTP_TOKENS = 0, 2, 4, 6, 8
```

MTP-4 is the known-good baseline. More draft tokens are not automatically
faster; acceptance and verification cost determine the optimum.

## Test 4 — experimental CUDA graphs

Only after a clean eager baseline on the same branch:

```bash
# Normal eager control
MAX_NUM_SEQS=16 bash scripts/start_perf.sh restart
scripts/validate_tp3.sh 127.0.0.1:8888
scripts/benchmark_tp3.py --runs 3 --json results/perf-eager.json
scripts/validate_tp3.sh 127.0.0.1:8888

# Experimental graph candidate
PERF_CUDA_GRAPHS=1 MAX_NUM_SEQS=16 bash scripts/start_perf.sh restart
scripts/validate_tp3.sh 127.0.0.1:8888
scripts/benchmark_tp3.py --runs 3 --json results/perf-cudagraph.json
scripts/validate_tp3.sh 127.0.0.1:8888
```

On any boot failure, rank death, graph-capture error, numerical change, or
validation failure, stop the experiment and return to normal `./start.sh`.
Do not combine CUDA graphs with a simultaneous GPU-utilization or MTP change.

## Not being transplanted yet

The GLM-5.2 AQLM cold-expert streaming path is checkpoint/runtime-specific and
is not a safe drop-in optimization for GLM-5.3 Flash NVFP4. Likewise, fusion
passes are not enabled here until the graph A/B establishes a stable base.
Those may be worthwhile later, but they should not be mixed into the first
round of measurements.
