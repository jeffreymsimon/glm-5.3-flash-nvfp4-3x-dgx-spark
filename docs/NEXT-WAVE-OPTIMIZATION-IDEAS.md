# GLM-5.3-Flash TP3 on DGX Spark: Next-Wave Optimization Ideas

## Purpose

This document separates the optimization ideas that are worth researching from the low-risk A/B branches that can be tested immediately. The stable control remains `main`: TP=3, the validated padding patch, FP8 KV, MTP-4, Marlin, `GPU_MEM_UTIL=0.80`, `MAX_NUM_SEQS=8`, and eager execution.

The rule for every experiment is simple: change one variable family at a time, run the same benchmark battery, and require `scripts/validate_tp3.sh` to pass before and after. A faster configuration that changes output correctness is a failed experiment.

## Important architecture boundary: DSpark is not a GLM feature

DSpark is DeepSeek's speculative decoding system for DeepSeek-V4-family checkpoints. GLM-5.3-Flash does not carry a DSpark draft module and this repository contains no DSpark path. Therefore a literal “DSpark v1 to DSpark v2” upgrade is not applicable to this model.

What *is* transferable from newer DeepSeek/DGX-Spark work is the runtime engineering: newer vLLM, FlashInfer SM121 kernels, CUDA graph support, KV-cache formats, MoE backends, launch discipline, and benchmarking methodology. Those should be evaluated without pretending the model architectures are interchangeable.

## Runtime modernization: vLLM / FlashInfer / SM121

A dedicated `upgrade-vllm-sm121` branch should track a newer vLLM stack independently from all tuning branches. This is potentially the highest-upside long-term track, but also the easiest way to invalidate the existing TP3 patch because GLM-5.3 support is new and upstream code is changing rapidly.

The upgrade should be treated as a port rather than a package bump:

1. pin an exact container digest or commit;
2. inventory the 14 current patch anchors against the new source tree;
3. re-derive every padding site instead of mechanically applying old hunks;
4. run the arithmetic/padding unit tests;
5. boot TP3 with the stable serving profile;
6. run the full live correctness suite, including multimodal and NaN canaries;
7. only then benchmark performance;
8. compare kernel selection, graph behavior, MoE backend, KV-cache implementation, memory use, TTFT, decode and aggregate throughput to `main`.

A moving nightly may be useful for exploration but should never become the production pin. The desired end state is a reproducible image containing a known-good vLLM commit, Torch/CUDA versions, FlashInfer commit, NCCL version and any local overlay.

## Second-wave experiments

### Text-only serving profile

GLM-5.3-Flash is multimodal and the current TP3 recipe replicates the vision encoder because 16 vision heads cannot be divided by three. A text-only agent profile may be able to avoid part or all of that replicated memory and initialization work. The main questions are whether the current model implementation permits the encoder to be omitted safely and whether recovered memory materially increases KV capacity or scheduler concurrency.

Success metric: identical text output, lower steady-state UMA, faster startup and/or higher sustainable concurrency. Do not claim decode gains unless measured.

### Context-specific profiles

One universal 262k configuration may not be optimal. Create fast-agent, general and long-context profiles. Candidate windows are roughly 64k/128k, 262k, 512k and 1M. Measure whether smaller advertised context reduces reserved KV or initialization pressure and whether that translates into more concurrent sequences.

The useful output is not one winning number but a profile table: context capacity versus TTFT versus maximum stable concurrency versus aggregate throughput.

### Prefill scheduling

Decode throughput and prompt processing should be treated separately. Explore max batched tokens, chunked prefill and scheduling policies with fixed prompt lengths such as 1k, 8k, 32k and 128k tokens. Record TTFT, prompt tok/s, inter-token latency during concurrent prefill, and decode degradation while another request is prefilling.

For agent workloads, preventing a large-context request from destroying latency for active decoders may matter more than maximizing peak prefill throughput.

### CPU and host runtime

Measure before changing. Capture CPU utilization, Ray driver load, tokenizer CPU, Python overhead, page faults and thread counts during single-stream and high-concurrency decode. Only then experiment with CPU affinity, OpenMP variables, tokenizer parallelism or worker placement.

The likely upside is incremental, but host-side stalls can become visible after GPU kernels are improved.

### TP3 padding alignment

The validated patch pads 64 attention heads to 66, yielding 22 heads per rank. This minimizes extra arithmetic. A deliberately more wasteful 64→72 layout yields 24 heads per rank and cleaner alignment. Some kernels may execute an aligned 24-head shape efficiently enough to offset the extra 9.1% padded head count.

This must remain a pure A/B experiment. Compare kernel selection and throughput and run all numerical validation because changing the padded geometry touches the most correctness-sensitive part of the port.

### New kernel/runtime images

Once upstream GLM-5.3 support stabilizes, compare the current dedicated image against newer official CUDA 13/SM121 images. Focus on whether sparse MLA, KDA/linear-attention, NVFP4 MoE and FlashInfer paths become natively supported.

A newer version number is not itself an improvement. The test passes only if the new stack is correct and either measurably faster, more memory efficient, or materially easier to maintain.

### Quantized loader and packing path

The TP3 patch must zero padded NVFP4 regions because ModelOpt/Marlin may repack the full padded tensor. Investigate whether repeated packing or copies can be cached, persisted or eliminated after the first boot. Profile load time and runtime first; do not optimize a one-time loader cost under the assumption it affects steady-state decode.

### Dual-rail and deeper communication experiments

The current fabric is already capable enough that networking is unlikely to be the first bottleneck, but collective behavior should be measured. Examine NCCL traces and per-layer communication time before trying dual-rail striping, protocol changes or channel counts. A higher iperf/RDMA number does not imply faster tensor parallel inference.

### Alternative parallel strategies

Longer-term, investigate whether pure TP3 is still best. Possibilities include expert parallelism or hybrid TP/EP if upstream GLM-5.3 support enables them. These are architecture-level changes and should come after the simple branches because they change communication patterns, memory distribution and potentially kernel selection.

## Suggested integration sequence

Do not merge experiments into one mega-branch until each has an isolated result. After testing, create a `perf-best-known` integration branch containing only demonstrated winners. Re-run the full benchmark suite after every combination because two individually positive changes may interact negatively.

Suggested sequence for integrating winners:

1. scheduler/concurrency;
2. memory headroom;
3. MTP optimum;
4. block-size/prefill settings;
5. CUDA graphs;
6. fusion passes;
7. MoE backend;
8. NCCL changes;
9. runtime/vLLM upgrade last.

Keeping the runtime upgrade last makes the performance history interpretable: first establish what the existing pinned stack can do, then measure the value of the new stack against the best-known old stack.

## Decision gates

Every candidate should be classified as one of four outcomes:

- **Winner:** correctness passes and a repeatable performance or operational improvement is measured.
- **Neutral:** correctness passes but change is within run-to-run noise; do not merge unless maintenance is simpler.
- **Loser:** correctness passes but performance or stability regresses.
- **Invalid:** any correctness, NaN, multimodal, boot, memory-safety or repeatability failure.

The final goal is not the largest benchmark screenshot. It is a reproducible GLM-5.3 TP3 configuration whose gains can be explained, reproduced and rolled back.