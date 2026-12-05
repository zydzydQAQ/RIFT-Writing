# RiftServe OSDI '27 Writing & SSOT Sync Status (`WRITING_STATUS.md`)

- **Last SSOT Sync**: `2026-12-05 23:12 UTC`
- **Unified Codebase & Artifact Provenance**: Active HEAD `04cdaaf` (`38` core runtime files, `30,040` raw / `28,048` non-blank LOC). 100% unified live L20 (incl. 6/6 identical-trace Mooncake) + 100% real-RAPL live A800 (`268/268` rows) + calibrated DES physics (residual idle drop & A800 P8 bug removed, Stage-2 PD Token 1->2 handoff bubble calibrated, signed Sim-to-Real bias reported, 315-run excited 5-knob control sensitivity incl. diurnal).
- **Primary Result Directory**: `/root/RIFT/artifacts` (`l20/`, `a800/`, `motivation/` — strictly read-only)
- **Dual-Hardware Provenance**: `8x NVIDIA L20 48GB PCIe` 100% unified & window-aligned; `8x NVIDIA A800-SXM4 80GB NV8` 100% unified on `1204` with real Intel RAPL (`268/268` rows, zero mixed v2/v2.5 provenance).
- **Scientific Integrity Guards Active**:
  - `C1`: Clean TP=1 RAPL (`333.8--394.1 W` across `483` clean runs, calibrated DES host model MAPE `1.75%`; `3` high-RPS GreenLLM runs reached `<=405.0 W`; TP=2 diurnal Ray/NCCL polling adds `+40--57 W`).
  - `C2`: Both `-1.0` and `NaN` SLO-infeasible sentinels guarded via `np.isfinite(x) & (x > 0)` with exhaustive 4-way partition assertions (`Mixed Wins`, `PD Energy`, `PD M-Infeas.`, `Both Infeas.`).
  - `C3`: Zero `des_preview` fallbacks active — every Stage 1--7 plot (Figs. 4, 7, 9b, 10a, 10b) reads 100% finalized live hardware artifacts.
  - `C4`: Hard timestamp provenance guard (`|mtime(profile) - mtime(validation)| <= 3600s`) verified across all L20 and A800 profiles.

## Refreshed (`04cdaaf`) Dual-Hardware Dataset Inventory

| Dataset / Artifact | Hardware | Scope / Key Verified Metric | Status |
| --- | --- | --- | --- |
| Hardware Profiles & P2P (`l20/profiles/`, `a800/profiles/`) | L20 + A800 | L20: 4 models x 9 clocks (MAPE `<5%` lat., `<=5.23%` energy); A800: 3 models x 9 clocks (all lat./pow./energy MAPE `<=4.77%`, isolated KV `17.5--49.4%` time, NVLink `186.7` / `715.9 GB/s`) | `FINAL_UNIFIED` |
| Planner Overhead N=1,000 (`*planner_overhead_n1000.json`) | L20 + A800 | L20 8/64/128 GPUs max P99: `380.7 us` / `3.17 ms` / `6.74 ms`; A800: `684.2 us` / `8.35 ms` / `17.39 ms` | `FINAL_UNIFIED` |
| L1 Park/Wake Microbench (`l1_wake_{l20,a800}.json`) | L20 + A800 | L20: `34.95 W` vs `78.02 W` (P50 `32.89 ms`); A800: `55.21 W` vs `78.54 W` P0 / `63.39 W` P8 (P50 `5.70 ms`) | `FINAL_UNIFIED` |
| Motivation Live 5-Regime Crossover (`motivation/crossover_6regime/`) | 8xL20 Live | 15/15 live rows + 2D crossover (`c_M=512`, fixed 2-phase clock mismatch) & interconnect sweeps | `FINAL_UNIFIED` |
| Live Stage 1 Rate-Scale (`l20/rate_scale/exp2_aligned_rate_scale.csv`) | 8xL20 Live | `486` rows / `81` cells (`65/81` SAR>=90%, `89.99%` mean SAR, `26.63%` all-cell / `31.17%` pass GPU, `22.32%` / `26.25%` RAPL) | `FINAL_ALIGNED` |
| Live TP=2 Steady & Mooncake Anchor (`exp2_tp2_steady_check.csv`, `exp2b_aligned_mooncake_anchor.csv`) | 8xL20 Live | TP=2: `99.66%` / `99.36%` (`+48.5%` / `+32.8%` GPU); Mooncake (6/6 pass, 702--703 reqs): `96.02%` (`1.963` GPU / `2.452` Srv #1, `-17.56%`/`-14.67%` vs vLLM) | `FINAL_ALIGNED` |
| Live Stages 2--3 Burst CV & SLO Scale (`exp3b_*`, `exp3_*`) | 8xL20 Live | `48` burst rows + `36` SLO rows (`4/8` burst, `5/6` SLO) | `FINAL_ALIGNED` |
| Live Stage 4 Incremental Ablation (`exp5a_aligned_incremental_ablation.csv`) | 8xL20 Live | `23`/23 unique aligned rows (CV=1.0 steady incl. FuDG+DVFS + Qwen3 CV=2.0 Shield `+6.17 pp` + Llama CV=2.0 vs FuDG `69.68%` FAIL) | `FINAL_ALIGNED` |
| Live Stage 5 30-Min Diurnal (`exp4_aligned_diurnal_30min.csv`) | 8xL20 Live | 6/6 rows + 1,800s live timeseries incl. fresh `1d41b51` DistServe (`94.79%` SAR, `82.50%` WT, `-31.6%` GPU / `-24.6%` Srv) | `FINAL_ALIGNED` |
| Live Stage 6 Sim-to-Real & 3-Rep Variance (`exp6a_*`, `exp_variance_3rep.csv`) | 8xL20 Live | `36` pairs (`6.20%` [-2.39%] all-6 / `8.65%` [-5.43%] RIFT J/gT MAPE; `3.10%` Power); 27 aligned variance rows (`0.42--1.83 pp` std) | `FINAL_ALIGNED` |
| Live A800 100% Unified RAPL Suite (`268/268` rows) | 8xA800 Live | Diurnal real RAPL (`736--755 kJ`): `98.57%` SAR, `-48.88%` GPU / `-40.54%` Srv; Rate-Scale `12/15` (`93.86%` mean SAR, `+39.52%` all / `+43.31%` pass GPU, `+33.69%` RAPL); Core `9/9` (`+39.76%`/`+34.01%` vs FuDG `39.94%`/`34.07%`, Grn `8/9`); Sim2Real `4.43%` [-3.70%] all-6 / `7.09%` [-7.09%] RIFT, TPOT95 `9.81%` | `FINAL_UNIFIED` |
| 5-Seed DES Sweep, LOO Ablation & Dual-HW Scale-Out (`exp2c*`, `exp5a_des*`, `exp6*`, `a800_exp4_scaleout*`) | L20 + A800 DES | Sweep `5,600` runs (`676/700`, `97.76%` mean SAR, `29.54%` all-cell vs FuDG `625/700`, `29.22%`); LOO `1,320` rows (`115/120`, `28.83%`, all-7 positive); L20 Scale-Out `40/40` (`31.94--40.74%`); A800 Scale-Out `18/18` (`38.14%`/`38.40%`/`37.23%`) | `FINAL_REFRESHED` |
| Microbench, Sensitivity & Reviewer Audits (`microbench/`, `sensitivity/`, `analysis/`, `closed_loop/`) | L20 Live + DES | Greedy `2,560/2,560` (`100.0%`); Soft I5 power cap (`r=20` `1,130.8 W`, `r=32` overshoot `1,618.0 W`); Q7 fair `GreenLLM+L1` (`60/81`, `27.3%`) vs `FuDG+DVFS` (`72/81`, `35.1%`) vs `Rift` (`73/81`, `35.8%`); `5`-knob sensitivity (`315` DES runs, `85/300` excited: mean `<= 0.27 pp / 2.30%`, run-max `<= 5.76 pp / 14.80%`) | `FINAL_REFRESHED` |

## Section, Figure & Table Sync Matrix

| Artifact | File | Status |
| --- | --- | --- |
| HotCRP Abstract | `HOTCRP_ABSTRACT.md` / `body/00-abstract.tex` | `FINAL_UNIFIED` (100% macro-expanded parity) |
| Sec. 1--9 | `body/01-introduction.tex` .. `body/09-conclusion.tex` | `FINAL_UNIFIED` (live `1d41b51` / DES & codebase `04cdaaf`) |
| Fig. 1 | `figure/01-introduction/fig1_intro_pareto.pdf` | `FINAL_UNIFIED` (Live 8xL20 81-cell 2D Pareto frontier) |
| Fig. 2, 5, 6 | `figure/{02,04}-*/fig{2,5,6}_*.pdf` | `FINAL_UNIFIED` (merged paradigm/APC background + architecture + supervision) |
| Fig. 3, 4 | `figure/03-motivation/fig{3,4}_*.pdf` | `FINAL_UNIFIED` (3-panel V-f + L1 floor + live 8xL20 crossover) |
| Fig. 7 | `figure/06-evaluation/fig7_eval_live_main.pdf` | `FINAL_UNIFIED` (Live 15/15 L20 + Live A800 Diurnal RAPL) |
| Fig. 8 | `figure/06-evaluation/fig8_eval_des_ratesweep.pdf` | `FINAL_UNIFIED` (5-seed unified DES) |
| Fig. 9 | `figure/06-evaluation/fig9_eval_scaleout.pdf` | `FINAL_UNIFIED` (Scale-out 40/40 + Live Stages 2--3) |
| Fig. 10 | `figure/06-evaluation/fig10_eval_ablation_diurnal.pdf` | `FINAL_UNIFIED` (Live Stage-4 Ablation + Live Stage-5 Diurnal) |
| Tables 1--4 | `body/04-design.tex`, `body/06-evaluation.tex` | `FINAL_UNIFIED` (dual-HW N=1,000 overhead + L1 wake) |
