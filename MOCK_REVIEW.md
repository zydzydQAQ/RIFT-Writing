# OSDI '27 Program Committee Mock Review (`MOCK_REVIEW.md`)

**Paper**: *RIFT: Request-Adaptive GPU Control and Selective Disaggregation for Multi-Tenant LLM Serving*  
**Reviewed Artifact**: Compiled 12-page main body + 2-page References (`main.pdf`, 14 pages total, USENIX `usenix-2020-09.sty` unmodified, tracked `/root/RIFT` HEAD `ee1c97f`)  
**Review Date**: December 1, 2026 (Pre-Dec 1 HotCRP Abstract Milestone / Live Stage 1 at 7/15 curves)

---

## Overall Verdict & Scores

- **Overall Merit (Current Interim Snapshot)**: **Borderline Accept / Weak Accept (3.5 / 5)** — *conditionally **Strong Accept (4.5 / 5)** once Live Stages 1--7 complete the 15/15 live rate-scale curves, replace the remaining `DES Preview` panels (Stages 2--5), and land Stage 6 sim-to-real and Stage 7 Mooncake live anchor.*
- **Novelty**: **4 / 5** (arrival-realizable 2D/APC SeDG gate without output-length oracle + 3-gate `PlanSupervisor` + unified Pure-Mixed/Pure-PD/Hybrid + slack DVFS + L1 parking)
- **Technical Depth & Systems Engineering**: **4.5 / 5** (30.7K-LOC C++17 + Python + SHA256-verified vLLM V1 P2P runtime, exact branch-and-bound DP solving 64-GPU plans in 3.77 ms, zero live NCCL initializations, honest empirical negative findings)
- **Evaluation Completeness (Current)**: **3 / 5** (*specifically docked until live 8xL20 Stage 1 reaches 15/15 curves covering Llama-8B Multi-Tenant Mix, DeepSeek-V2-Lite ReasonCoT & Multi-Tenant Mix, and all 5 Qwen3-30B-A3B-FP8 workloads, live Stages 2--5 replace `DES Preview` panels in Figs. 9(b) and 10 including Stage 5 Qwen2.5-14B TP2 diurnal, and Stages 6--7 complete*)
- **Writing, Clarity & CFP Compliance**: **4.5 / 5** (clean 12.00-page fit, zero format tampering, zero Overfull hboxes, restrained senior systems prose, transparent AI coding-assistant disclosure, honest scientific integrity on RAPL and `-1.0` sentinels)
- **Reviewer Expertise**: **4 / 5 (Knowledgeable in LLM serving systems & datacenter power management)**

---

## Summary

This paper studies how to minimize cluster energy per SLO-compliant output token ($\mathrm{J/gT}$) for multi-tenant LLM inference without sacrificing tail latency coverage. The authors empirically measure four dense and MoE models across nine SM clock tiers on an $8\times$ NVIDIA L20 server, exposing two opposing energy penalties: co-located Mixed serving suffers a *clock-coupling tax* (up to 90.6--175.8 J on cold long prompts), whereas unconditional PD disaggregation burns cross-GPU KV handoff energy on short or warm-APC prompts and collapses under shifting traffic mixes—a crossover that persists even over 900 GB/s NVLink 4. RIFT unifies Pure-Mixed, Pure-PD, and 3-Pool Hybrid topologies inside an exact branch-and-bound C++17 `PoolPlanner` using an arrival-realizable 2D/APC gate, guarded by a 3-gate C++ `PlanSupervisor`, a microsecond prefix-aware `OnlineScheduler`, per-instance slack DVFS, ~150 ms VRAM-resident L1 parking, and a margin-separated 1 Hz `BudgetAwareShield` co-designed with vLLM V1.

---

## Strengths

1. **Sharp, Hardware-Grounded Problem Framing**: Showing that APC shrinks prefill compute ($L_u$) while stateless PD still transfers full-$L$ KV state—and proving that Mixed still wins 13--16/32 grid cells even at 900 GB/s NVLink 4—cleanly refutes the assumption that faster interconnects render selective disaggregation obsolete.
2. **Real Control-Plane Discipline (Not Toy Heuristics)**: Separating planning ($\sigma = 0.80$) from 1 Hz shielding ($\theta = 0.90$), enforcing an arrival-realizable gate ($K_{\min} = 0$) instead of cheating with an output-length oracle, and gating paradigm transitions through the 3-gate `PlanSupervisor` directly address the stability pathologies that break dynamic controllers on real GPUs.
3. **Unusually High Scientific Honesty**:
   - Explicitly excluding the concurrent-DES-contaminated host RAPL numbers from the 3-point live gate while reporting clean whole-server RAPL (host 331.7--392.2 W, 20.91% saving) strictly from uncontaminated Stage-1 hardware runs.
   - Explicitly handling `-1.0` SLO-infeasible cells in Figs. 3--4 instead of plotting corrupted energy ratios.
   - Candidly reporting the 64--128 GPU safety-vs.-energy trade-off against GreenLLM (4--6 pp lower aggregate saving in exchange for 40/40 stability vs. GreenLLM's 16/100 collapse on Mooncake).
   - Documenting three implemented-and-disabled mechanisms in §7 (Temporal Windowing 0.0000% gain, L2 CuMem TP scaling +1.4% to +13.2% worse J/gT, dynamic chunk co-control) rather than burying negative results.
4. **Clean, Reproducible SSOT Presentation**: Every experimental number is macro-bound to raw CSVs/JSONs, all 10 figures are 1:1 vector PDFs with clean visual hierarchy, and the paper hits 12.00 pages cleanly with zero template overrides.

---

## Major Weaknesses (Must Address Before Full Paper Deadline)

### M1. Pending Live 8xL20 Hardware Coverage (`PENDING_LIVE` — Not a Writing Flaw)
- **Issue**: Live Stage 1 (`exp2_aligned_rate_scale.csv`, 3 models x 5 workloads = 15 curves) currently covers **7/15 curves** (Llama-3.1-8B-Instruct on ShareGPT/AzureCode/ReasonCoT/Agentic and DeepSeek-V2-Lite-Chat on ShareGPT/AzureCode/Agentic); the remaining **8 Stage-1 curves** (`Multi-Tenant Mix` on Llama-3.1-8B-Instruct, `ReasonCoT` & `Multi-Tenant Mix` on DeepSeek-V2-Lite-Chat, and all 5 `Qwen3-30B-A3B-FP8` workloads) are still executing on the testbed. Similarly, Figs. 9(b) (Stage 2 Burst-CV & Stage 3 SLO-scale stress) and 10(a)--(b) (Stage 4 incremental ablation & Stage 5 Qwen2.5-14B TP2 30-min diurnal shift) currently display *DES Preview* data (`des_preview/`, pre-`4e96f0e`), while Stage 6 (`sim2real` 2/4/8-GPU) and Stage 7 (`mooncake_anchor` on Qwen3-30B, currently 5/6 baseline rows) are queued/in-progress.
- **Why PC Will Care**: OSDI reviewers will insist that MoE FP8, Multi-Tenant Mix, ablation, Qwen2.5-14B TP2 diurnal dynamics, sim-to-real parity, and Mooncake live anchor be substantiated on real GPUs rather than pre-`4e96f0e` DES previews.
- **Action**: As `benchmark-1130` completes Stage 1 (15/15 curves) and Stages 2--7, re-run `make ssot && make pdf && make check` to automatically replace every `DES Preview` panel and update all 344 SSOT macros in place without manual edits.

### M2. Tight-Margin +25% Plant Mismatch Degradation on Overloaded Agentic RAG+CoT (`Design Limitation`)
- **Issue**: In §7, under an injected $+25\%$ latency mismatch, ShareGPT stays at `100.0%` SLO and feasible Agentic RAG+CoT (where vLLM passes at `99.6%`) stays at `96.5%` SLO, whereas on the overloaded seed (where unthrottled vLLM itself drops to `89.6%`), RIFT drops further to `74.7%`. Reviewers may ask how quickly the 4-multiplier residual calibrator (`[0.80, 1.60]`) converges during initial mismatch transients.
- **Action**: If time permits before the full-paper deadline, add a short time-to-convergence measurement (e.g., replans required for $\kappa$ to stabilize) or per-step residual tracking experiment.

### M3. Single-Node Live Hardware Scope (`Hardware Constraint`)
- **Issue**: All live hardware measurements run on a single-node $8\times$L20 PCIe Gen4 server; multi-node 16--128 GPU NVLink/RoCE claims rely on calibrated DES. While the sim-to-real parity is grounded by `<5%` end-to-end model MAPE, adding a live-vs.-DES parity check on the finalized 15/15 Stage-1 live curves (once Stage 6 `exp6a_aligned_sim2real_{live,des}.csv` completes) will substantially strengthen reviewer confidence in the 16--128 GPU extrapolation.

---

## Minor Weaknesses & Polish Items

1. **Resolved Writing & Design Flaws (Verified Clean in This Revision)**:
   - Removed stale Nov 26 headline claims around disabled Temporal Windowing, L2 CuMem TP scaling, and dynamic chunk co-control; aligned 100% of §1, §4, §5, Fig. 1, Fig. 5, and Fig. 6 to `HEAD ee1c97f`.
   - Fixed Burstiness CV sweep bounds (`1.0--4.0` matching raw CSV instead of `0.5--2.0`), double-negative sign phrasing in §6.5, omitted Full-RIFT `3/4` preview pass fraction, hardcoded `3` vs actual `2` L1-parked slots in §6.5, exact §4.3/§4.4 control constants & §5 `120 s` active-safe orphan TTL, 7-stage campaign numbering, and all remaining hand-copied experimental digits (`344` SSOT macros total).
   - Eliminated all Overfull `\hbox`/`\vbox` warnings, all BibTeX/hyperref warnings, all math-mode thousands-comma spacing artifacts (`2, 520` $\to$ `2,520`), all run-on sentences and $>25$-line paragraphs, all banned AI words, and all figure text/curve collisions verified via 150 DPI color & grayscale page renders (including both `\showaidisclosuretrue` and `\showaidisclosurefalse` builds).
2. **Remaining Minor Items**:
   - **Figure-to-Text Page Lag in §6**: Because §6 includes Table 2 and four double-column figures (Figs. 7--10), Fig. 10 lands at the top of p. 12 alongside §7--§8 rather than p. 11 alongside §6.5. This is acceptable under USENIX two-column float rules (`[t]` on immediately following page), though worth re-checking once live Stages 2--7 update Fig. 9(b) and Fig. 10.
   - **Per-Tenant Worst-Case SLO**: §6 reports aggregate request SLO attainment; adding one sentence citing worst-tenant SLO attainment on live Multi-Tenant Mix (once Curve #8+ finishes in Stage 1) will pre-empt fairness questions from multi-tenant reviewers.
   - **Sub-20 ms KV Micro-Transfer MAPE**: Already transparently disclosed in §6.1 (`6.99--22.13%` time, `12.77--31.02%` energy due to 20 ms NVML quantization); consider noting the absolute Joule residual (`<0.3 J`) explicitly in Table 2's caption if space allows.

---

## Readiness Verdict for Dec 1, 2026 HotCRP Abstract Registration

- **GO / READY FOR SUBMISSION**: `HOTCRP_ABSTRACT.md` and `body/00-abstract.tex` are **100% anchored on finalized `FINAL_V3` artifacts** (3-point live gate NVML GPU-only, 5,600-run 5-seed DES sweep, 5-seed 16--128 GPU scale-out, and `exp0` C++ planner overhead). Zero unfinalized Stage 1--7 numbers and zero contaminated RAPL numbers appear in the abstract, guaranteeing zero retraction risk between Dec 1 abstract registration and the full paper submission deadline.
