# Poster Presentation Speaker Notes & Q&A Guide

**Project:** *The Locality Dilemma: Dissecting Adapter Warmth vs. KV Prefix Reuse on Real Accelerators*  
**Presenters:** Olivia Cheng & Julie Vu (CMU 11-868: LLM Systems, Fall 2026)

---

## 1. Two-Minute Poster Walkthrough (Suggested Split: Olivia & Julie)

### Hook & Overview (~25 sec) — *Point to Top Banner & Overview Diagram*
- **The Problem:** Modern multi-tenant LLM serving runs one shared base model (`Mistral-7B`) alongside many task-specific LoRA adapters. Both **LoRA adapter weights** and **KV prefix caches** compete for bounded GPU VRAM:
  - *Adapter-first* keeps weights warm in VRAM to avoid PCIe swap delays.
  - *Prefix-first* keeps KV cache blocks in VRAM to skip redundant prefill computation.
- **Our Question:** When is avoiding prefill worth more than keeping an adapter warm, what speedup could cross-adapter KV sharing offer in principle, and how should a scheduler handle real multi-turn agent workloads?
- **Main Finding:** Prioritizing compatible KV prefix reuse through **adapter-aware grouping** boosts prefix cache hits to **68.8%** (+39.11 pp), cuts tail TTFT by **66%** (mean by **54%**) with exact output parity, and lets a single GPU adapter slot match five-slot performance.

### Stage A: Synthetic Hardware Frontier (~30 sec) — *Point to Column 1 Plots*
- We first establish hardware limits on **NVIDIA H100** (PCIe Gen5 x16) vs. **NVIDIA A10G** (PCIe Gen4 x8) across LoRA ranks 8–128 and contexts 128–8,192.
- Across all **35/35 grid points** on both GPUs, forward prefill compute dominates adapter PCIe transfer (e.g., on A10G, swapping takes **3.1–23.4 ms** vs. **54.6–3,187 ms** for prefill).
- Crucially, moving from H100 to A10G slows prefill compute **3.8–8.1x**, whereas PCIe swap slows only **1.7–2.0x**—making prefix retention even more critical on mid-tier inference GPUs.
- *Takeaway:* Prioritize prefix retention over pinning cold adapters (`prefix-first`) for non-trivial prompts.

### Stage B: Controlled Upper-Bound Speedup (~25 sec) — *Point to Column 2 Flowchart & TTFT Chart*
- Next, we profile `vLLM` using two rank-8 Predibase LoRA Land adapters (`magicoder`, `customer_support`) on an identical 148-token prompt (144 cacheable tokens).
- Native `vLLM` keys KV blocks by `(tokens, LoRA ID)`, so switching adapters causes a cache miss. When we experimentally strip the LoRA key to probe the **upper-bound latency potential**, Request 2 hits the cached prefix and drops TTFT by **33%** (60.7 → 40.7 ms).
- *Takeaway:* That 33% latency potential motivates future **compatible** cross-adapter sharing designs (such as factoring invariant base-model prefixes), rather than naive key removal which alters KV states.

### Stage C: Real Agentic Workloads & Residency (~30 sec) — *Point to Column 3 Charts*
- Finally, we replay **124 multi-turn requests** across 20 *TheAgentCompany* tasks and 5 LoRA Land adapters (`magicoder`, `wikisql`, `gsm8k`, `drop_explained`, `cnn`).
- Under native isolation, **grouping requests by adapter** (collapsing transitions from 121 to 4) boosts prefix hit rate from **29.7% to 68.8%** and cuts `p95` TTFT from **2,087 ms to 711 ms** with exact output parity.
- Forced cross-adapter keys add almost nothing once grouped (+0.21 pp) because multi-turn agent trajectories diverge quickly.
- Even when we constrain GPU residency to a **single adapter slot (`max_loras=1`)**, grouping lets 1 slot match 5 resident slots (**184.8 ms vs. 186.3 ms** `p50` TTFT, **68.8%** hit rate).
- *Takeaway:* Group or cache-aware route requests by adapter.

### Future Directions (~10 sec) — *Point to Bottom Strip*
- Industry telemetry (Datadog's *State of AI Engineering*) shows repeating system prompts, policies, and tool guidance make up the bulk of agent trace tokens—making **compatible cross-adapter prefix factoring** and **modular prompt + cluster co-scheduling** high-leverage next steps.

---

## 2. Anticipated Q&A & Deep-Dive Facts (Keep Ready!)

1. **"Wait—didn't you observe any crossover in Stage A?"**
   - Under direct standalone prefill measurements (`T_prefill` from `L=8` to `8192`), `T_prefill >= 43.8 ms > T_swap` everywhere—zero direct crossovers.
   - Using the derived marginal proxy `T(L) - T(8)` to isolate incremental token compute above eager-mode dispatch overhead, the crossover band lies in `[128, 256]` tokens (linearly interpolated estimates: **~133 tokens** at rank 64, **~186 tokens** at rank 128). We carefully label these as derived estimates, not measured suffix-on-prefix points.

2. **"Why didn't naive cross-adapter KV sharing work safely?"**
   - The tested Predibase adapters adapt `q_proj` and `v_proj`. Even though `k_proj` is not directly adapted, adapter-specific `Q` and `V` changes alter hidden states after layer 0 (`X_l^(A) != X_l^(B)` for `l >= 1`), so both `V` and deeper `K` tensors diverge across adapters. Reusing `A`'s KV cache under `B` injects `A`'s representations into `B`'s attention stream.

3. **"Why did you report `p50` and `p95` TTFT instead of only mean TTFT in Stage C?"**
   - Auditing server logs uncovered a **Triton JIT compilation confound**: the first request exceeding 2,000 tokens (`pm-projects-analytics:2`, 3,165 tokens) triggered a one-time **~2.56 s** `_lora_shrink_kernel` compile on runs that hadn't cached that kernel shape on disk (`~/.triton/cache/`), inflating the `cnn` mean (`N=14`) by ~183 ms. `p50`/`p95` and Prometheus cache-hit deltas isolate the true caching effect cleanly.
   - Also, in `Forced Interleaved`, 90.1% of client wall-time reduction came from early EOS generating **859 fewer output tokens** (−11.1%), whereas in `Native Grouped`, 100% of the 40.5 s speedup came from prefill TTFT savings.

4. **"In `--max-loras 1`, are those 121 transitions real PCIe swaps?"**
   - Yes, they trigger real evictions and reloads, though stock `vLLM 0.33.0` does not emit per-swap byte/time Prometheus counters. Because `max_cpu_loras` also resolved to 1, switching adapters triggers CPU safetensors reload + async GPU copy—yet grouping collapses transitions from 121 to 4, neutralizing the penalty (`184.8 ms` vs `186.3 ms` `p50` TTFT).

5. **"What are the main limitations of this study?"**
   - Sequential batch-size-1 replay (no continuous batching/queueing contention), differing platform stacks between H100 (HPC PCIe Gen5 x16) and A10G (EC2 virtualized PCIe Gen4 x8), and standalone prefill rather than suffix-on-prefix microbenchmarks.
