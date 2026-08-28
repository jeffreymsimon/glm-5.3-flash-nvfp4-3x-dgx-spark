#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Reversible performance-test wrapper for the TP=3 launcher.
#
# Default path is intentionally conservative: it changes scheduler capacity
# only (MAX_NUM_SEQS=16) while retaining the validated Marlin + eager + FP8 KV
# + MTP-4 runtime. Set PERF_CUDA_GRAPHS=1 only for the separate experimental
# graph A/B; that path removes the launcher's unconditional Marlin
# --enforce-eager insertion without modifying start.sh on disk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." >/dev/null 2>&1 && pwd)"
BASE="$ROOT/start.sh"
[ -f "$BASE" ] || { echo "start.sh not found at $BASE" >&2; exit 1; }

export MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"
export MTP_TOKENS="${MTP_TOKENS:-4}"
export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_e4m3}"
export MOE_BACKEND="${MOE_BACKEND:-marlin}"
export RAY_memory_usage_threshold="${RAY_memory_usage_threshold:-0.99}"

if [ "${PERF_CUDA_GRAPHS:-0}" != "1" ]; then
    export ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
    echo "[perf] safe profile: seqs=$MAX_NUM_SEQS gpu-util=$GPU_MEM_UTIL mtp=$MTP_TOKENS kv=$KV_CACHE_DTYPE moe=$MOE_BACKEND eager=$ENFORCE_EAGER"
    exec "$BASE" "$@"
fi

# CUDA graphs are deliberately opt-in. The stock launcher forces eager twice:
# once via ENFORCE_EAGER and again inside the Marlin branch. Patch only the
# second behavior into a temporary same-directory launcher so SCRIPT_DIR still
# resolves to the repository root. start.sh itself is never modified.
[ "$MOE_BACKEND" = "marlin" ] || {
    echo "[perf] PERF_CUDA_GRAPHS=1 currently supports the Marlin A/B only" >&2
    exit 2
}
export ENFORCE_EAGER=0

TMP="$(mktemp "$ROOT/.start-perf.XXXXXX.sh")"
cleanup() { rm -f "$TMP"; }
trap cleanup EXIT INT TERM
cp "$BASE" "$TMP"
chmod +x "$TMP"

python3 - "$TMP" <<'PY'
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
old = '''if [ "${MOE_MODE:-native}" = "marlin" ]; then
    ARGS+=(--moe-backend marlin --enforce-eager)
    say "MoE backend: marlin (enforce-eager)"
else
    say "MoE backend: native NVFP4 kernels"
fi'''
new = '''if [ "${MOE_MODE:-native}" = "marlin" ]; then
    ARGS+=(--moe-backend marlin)
    say "MoE backend: marlin (CUDA-graph experiment; no forced --enforce-eager)"
else
    say "MoE backend: native NVFP4 kernels"
fi'''
count = s.count(old)
if count != 1:
    raise SystemExit(f"refusing experimental patch: expected exactly one Marlin eager block, found {count}")
p.write_text(s.replace(old, new))
PY

echo "[perf] EXPERIMENTAL CUDA-graph profile: seqs=$MAX_NUM_SEQS gpu-util=$GPU_MEM_UTIL mtp=$MTP_TOKENS kv=$KV_CACHE_DTYPE moe=$MOE_BACKEND eager=0"
echo "[perf] validate with scripts/validate_tp3.sh before and after benchmarking; revert to normal start.sh on any boot/correctness failure"

"$TMP" "$@"
