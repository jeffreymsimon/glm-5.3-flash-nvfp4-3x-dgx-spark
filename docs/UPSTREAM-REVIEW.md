# Upstream review — EXL3 2×Spark recipe vs. this TP=3 NVFP4 build

**Status: REVIEW ONLY.** Nothing in this document has been applied to the running
cluster, to `start.sh`, or to any config. Every item below is a *candidate* with the
evidence for and against it. Items are ordered by expected value, and each states what
would have to be measured before adopting it.

Reviewed 2026-08-28 against upstream
[`MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks)
@ `pushed 2026-08-28T23:19Z` (103 stars) and the nine `perf-*` branches on the
`jeffreymsimon` fork.

---

## 0. First, the thing that is not a tuning question

**The cluster is down as of this review**, and has been since **20:09:32Z today**.
This is unrelated to anything upstream and should be settled before any A/B work:

- Head container `glm53-flash-head` **exited 0** at 20:09:39Z. Workers 1 and 2 are
  still `Up`, holding ~8 GiB — i.e. running containers with dead ranks.
- `:8888` refuses connections (`curl` rc=7).
- Root cause is **not** GPU or model. From the head log:
  `raylet … node <rank-1 IP> … marked dead because the detector has missed too many
  heartbeats`, then `RayWorkerProc rank=[1] died unexpectedly, shutting down executor`
  → `EngineDeadError`. The raylet's own reason: *"GCS failed to check the health of
  this node for 5 times. This is likely because the machine or raylet has become
  overloaded."*
- The rank-1 node shows **no OOM kill** in `dmesg` at that time and is healthy now
  (load 0.88, 112 GiB available). The NVRM out-of-memory lines in `dmesg` are from
  22:00 / 01:12 / 11:14 — **not** the 20:09 window, so they are not the trigger.

⇒ This looks like a **Ray GCS heartbeat timeout**, not a hardware fault. Relevant knob
is `RAY_health_check_failure_threshold` / `RAY_health_check_timeout_ms` (we already set
`RAY_memory_usage_threshold=0.99` for the *other* Ray killer). Worth capturing as its
own ticket rather than folding into perf work.

### 0b. Two real defects in `scripts/glm53-decode-watchdog`

**(a) `ctr_for()` returns empty for every rank — evidence capture is dead.**

```sh
ctr_for() {  # container name for rank index $1
  set -- $CONTAINERS; shift "$1" 2>/dev/null || { echo ""; return; }
  echo "${1:-}"
}
```

`set -- $CONTAINERS` **overwrites `$1`** with the first container name, so `shift "$1"`
shifts by the *string* `glm53-flash-head`, not by the rank index. It always fails.
Reproduced on the host:

```
ctr_for 0 = []
ctr_for 1 = []
```

Consequence: `sudo docker logs "" --since 30m` errors, and every run logs
`WARNING: could not capture head container log` / `4 capture step(s) failed —
evidence incomplete`. **The watchdog has never successfully captured evidence.**
Fix is to capture the index before `set --`:

```sh
ctr_for() { local i="$1"; set -- $CONTAINERS; shift "$i" 2>/dev/null || { echo ""; return; }; echo "${1:-}"; }
```

**(b) No alert de-duplication — it fired 38 times.**

`CONFIRMED WEDGE` appears **38 times** in today's journal, from 20:15Z onward, one per
5-minute timer tick, each posting to ntfy. A single outage produced 38 pages. The
script has no "already alerted for this incident" state, though it already keeps a
state dir (`/var/lib/glm53-watchdog`). Suggest alert-once-per-incident with a
re-arm on recovery, or exponential backoff.

**(c) Minor:** the unit comment says *"Exit non-zero so systemd records the failure and
**OnFailure alerting** fires"*, but `glm53-watchdog.service` has **no `OnFailure=`
directive**. Alerting works only because `GLM53_ALERT_CMD` is set. The comment
describes a mechanism that isn't wired. (ntfy itself is fine — verified HTTP 200 from
the head node, so the 38 alerts were almost certainly delivered.)

**Design note, not a defect:** the watchdog deliberately **does not restart** the
cluster ("The cluster was left running so the captured state stays reproducible").
That is a defensible choice, but it means a wedge is a *page*, never a *self-heal* —
worth being explicit about, because the DSv4-era expectation was recovery.

---

## 1. ⚠️ The URL reviewed is a DIFFERENT repo from the one our docs cite

`docs/gb10-local-llm-serving.md` cites `MiaAI-Lab/GLM-5.3-Flash-**NVFP4**-Dual-DGX-Spark`
(the TP=2 NVFP4 recipe this build was ported from). The URL supplied for review is
`MiaAI-Lab/GLM-5.3-Flash-**EXL3**-2x-DGX-Sparks` — a **different quantization family**
(ExLlamaV3 TR3 4bpw, ~164 GiB, 120 shards) with a different image, different attention
path, and different speculator.

This matters because **most of the upstream README does not transfer directly.** Items
below are tagged accordingly.

---

## 2. Candidates worth measuring, highest value first

### 2.1 ★★★ `--enable-prefix-caching` — we do not set it at all

**Transfers: YES.** This is orthogonal to EXL3 vs NVFP4; it is a scheduler/allocator
feature.

Verified absent from our stack (grep over `start.sh`, `config/`, `scripts/` returns
nothing; positive control on `enable-auto-tool-choice` returns 1, so the search works).

Upstream's measured multi-turn effect, temp 0, real chat history:

| Turn | Hits | Prompt tok | TTFT |
|---|---:|---:|---:|
| ~7.7k cold | 0 | 7696 | 9.7 s |
| ~7.7k follow-up | **7168** | 7717 | **1.17 s** |
| ~16k cold | 0 | 15994 | 17.7 s |
| ~16k follow-up | **14336** | 16015 | **2.18 s** |

A ~7.7k follow-up reuses **93%** of the prompt. **For our workload this is the single
biggest candidate on the list** — Mercury and Atlas are multi-turn agents with large
system prompts + MCP tool schemas (our own docs measure a ~22.7k-token baseline *per
turn*), which is exactly the shape prefix caching pays off on. An 8× TTFT improvement
on follow-up turns would be far more user-visible than the +tok/s the `perf-*` branches
are chasing.

⚠️ **Caveats before enabling:**
- Upstream needed an overlay patch (`patch_hybrid_prefix_hit.py`) because stock vLLM's
  `HybridKVCacheCoordinator` mis-flags **every** group as EAGLE on GLM (the
  `is_eagle_group` annotator is DeepseekV4-only). Whether *we* hit that depends on our
  MTP speculator vs their DFlash2 — **must be tested, not assumed.**
- Their hit granularity is block-aligned to 3584. **Our `BLOCK_SIZE=2304`** differs, so
  alignment behaviour will differ.
- Upstream warns explicitly: do **not** raise `--max-num-batched-tokens` to "fix" APC.

**Test:** enable, run a cold+follow-up pair at ~8k and ~16k, compare TTFT and the
reported hit counts. Correctness gate: `validate_tp3.sh` before and after.

### 2.2 ★★ MTP `k` is worth sweeping — but their headline number is not our number

**Transfers: PARTIALLY.** Upstream's 62.9 tok/s single-stream comes from **DFlash2
k=7**, a different speculator on a different checkpoint. Their own lab number for
**MTP k=2 is ~24.6 tok/s** — *below* our measured ~36-37. So the EXL3 headline is not
evidence that our stack is slow.

What does transfer is their per-position accept data, which shows *why* `k` matters and
that it is workload-dependent:

- Structured per-pos accept: 0.98 / 0.98 / 0.94 / 0.94 / 0.91 / 0.83 / 0.83
- Prose per-pos accept: 0.75 / 0.58 / 0.41 / 0.28 / 0.16 / 0.09 / 0.06

⇒ **Accept collapses on prose by position 4-5.** Our `MTP_TOKENS=4` is plausibly
already near the useful ceiling for prose, and a higher `k` may only help structured /
code output. The fork's `perf-mtp-sweep` (0,2,4,6,8) is the right experiment; this data
suggests **reporting it split by prompt type**, not as one aggregate.

### 2.3 ★★ Their attention-backend warning is a trap worth recording

**Transfers: AS A WARNING.** Upstream: pinning `TRITON_ATTN` for the draft model
dropped structured throughput ~62.9 → **~29 tok/s** and accept 0.918 → 0.31, with
**position 0 still healthy** and later positions collapsing.

That failure shape — *"pos0 fine, later positions dead"* — is exactly what a naive
smoke test would pass. Worth adding to `TROUBLESHOOTING.md` as a known signature even
though we don't currently pin a draft backend.

### 2.4 ★ `MAX_NUM_SEQS` raise — agrees with the fork, but sequence it after 2.1

The fork's `perf-safe-tuning` raises the test default 8 → 16. Sound reasoning
(3-Spark layout has more headroom than the 2-Spark one it was ported from, and at cc16
our 115 tok/s aggregate was executing in two scheduler waves).

⚠️ But note the interaction: **prefix caching changes the memory picture**, so if 2.1
is adopted, the `MAX_NUM_SEQS` sweep should be re-run *after* it, not before. Doing
scheduler capacity first and APC second would invalidate the first result.

### 2.5 ★ Context length: upstream argues *against* lowering it

**Transfers: AS A CAUTION.** Upstream runs `MAX_MODEL_LEN=1000000`; we default to
`262144`. Their explicit warning: *"Do not drop `MAX_MODEL_LEN` to 256k to 'free' slots
— logged tokens ≈ concurrency × that cap, and the hybrid floor then shrinks the pool."*
Their occupancy data supports it: 36k → 16%, 256k → ~25%, 300k → 26% — a large
**length-independent floor** (mamba + draft window) plus MLA pages that scale.

⇒ If we ever consider trimming context to buy concurrency, this is evidence it may not
work. Not an action item; a recorded counter-argument. (Our 262144 is also what the
Mercury/Atlas consumer configs were migrated to, so changing it is a multi-consumer
change, not a serve-local one.)

### 2.6 — Does NOT transfer

| Upstream item | Why not |
|---|---|
| `fp8_ds_mla` packed KV, `FLASHINFER_MLA_SPARSE_SM120` | Their overlay exists to make **EXL3** weights work with sparse MLA; we run NVFP4 + Marlin. Their own README: *"Do not pass `--moe-backend marlin`"* — the direct inverse of our config. |
| DFlash2 k=7 speculator | Different draft checkpoint (`incoai/GLM-5.3-Flash-DFlash2`) + three GLM-specific hooks (EAGLE3 aux capture, padded slot-share, `is_causal:false`) their image has and ours lacks. |
| Padded slot-share allocator | Only meaningful with DFlash2's 5 SWA draft layers. We have no draft layers to slot-share. |
| KLD quality table | Scores **weights**, not the serving overlay — and scores *their* EXL3 4bpw, not our NVFP4 checkpoint. Notably it rates NVFP4 (0.0605) ~2.5× worse than EXL3 4bpw (0.0246) on that panel; that's a checkpoint-selection argument for another day, not a config change. |

---

## 3. Review of the `jeffreymsimon` fork's proposed improvements

**8 of the 9 `perf-*` branches are empty.** `perf-block-size`, `perf-cuda-graphs`,
`perf-fusion-passes`, `perf-memory-headroom`, `perf-moe-backends`, `perf-mtp-sweep`,
`perf-nccl-collectives`, `perf-ray-runtime` all report `ahead_by: 0` — they point at
the same commit as `main`. Only **`perf-safe-tuning`** carries content (4 commits,
4 files). If the other eight were meant to hold work, it did not get pushed.

### What `perf-safe-tuning` gets right

- **Method is disciplined**: one variable at a time, `validate_tp3.sh` before *and*
  after every run, explicit stop conditions, one artifact per setting.
- **`benchmark_tp3.py` refuses a busy endpoint** unless `--allow-busy` — this directly
  prevents the "benchmark on a box you didn't verify idle is a floor, not a ceiling"
  error our own RDMA notes were burned by.
- **The CUDA-graph wrapper is genuinely well built.** It never mutates `start.sh` on
  disk, works on a temp copy in the same directory (so `SCRIPT_DIR` still resolves),
  and the Python patch **counts its anchor and refuses if `!= 1`** rather than blindly
  replacing. That is the correct shape for a reversible patch.
- **It correctly diagnoses a real double-eager bug.** `start.sh` forces eager *twice* —
  once at line 575 via `ENFORCE_EAGER`, and again unconditionally inside the Marlin
  branch at line 581 (`--moe-backend marlin --enforce-eager`). So `ENFORCE_EAGER=0`
  alone would **not** test CUDA graphs. Verified against our `start.sh`: both sites
  exist exactly as described, and the patch's anchor block matches byte-for-byte.

### Issues found in `perf-safe-tuning`

**(a) `start_perf.sh` exports `MOE_BACKEND`, but the anchor it patches reads `MOE_MODE`.**
These are two different variables in `start.sh`: `MOE_BACKEND` (line 141, the user-facing
knob) is translated into a local `mode`, which is passed into the container as
`MOE_MODE` (line 758). The guard

```sh
[ "$MOE_BACKEND" = "marlin" ] || { echo "…supports the Marlin A/B only"; exit 2; }
```

is checking the outer knob while the patched line keys off the inner one. It happens to
work for the default path (`MOE_BACKEND=marlin` → `mode=marlin` → `MOE_MODE=marlin`),
but **`MOE_BACKEND=auto` silently falls to `mode=native`** and would pass a guard it
shouldn't — the script would then patch a Marlin block that never executes and report
an "experimental CUDA-graph profile" that is really a native-kernel boot. Guard should
test the resolved mode, or explicitly reject `auto`.

**(b) The default `GPU_MEM_UTIL=0.80` in `start_perf.sh` is asserted, not inherited.**
If `start.sh`'s default ever changes, the perf wrapper will silently pin the old value
and the A/B will be against a stale baseline. Prefer leaving it unset and letting
`start.sh` own the default.

**(c) The doc's baseline claim needs a re-measure, not a citation.** It repeats
"~115 tok/s aggregate at cc16" from the original validation run. That run predates the
current boot; given the cluster has since died on a Ray heartbeat, the baseline should
be re-established on a fresh boot before it anchors a sweep.

---

## 4. Suggested sequencing (if any of this is later approved)

1. Fix the watchdog `ctr_for` bug + alert dedup (independent of everything else).
2. Investigate the Ray GCS heartbeat death; get a clean, stable boot.
3. Re-measure the baseline on that boot.
4. **Test `--enable-prefix-caching`** — highest expected value for our agent workload.
5. Re-run the `MAX_NUM_SEQS` sweep *after* 4, since APC changes the memory picture.
6. MTP `k` sweep, reported split by structured vs prose.
7. CUDA-graph A/B last (it is the least established on this stack), with the
   `MOE_BACKEND`/`MOE_MODE` guard fixed first.

---
