# RiftServe OSDI '27 Writing & SSOT Sync Status (`WRITING_STATUS.md`)

- **Last SSOT Sync**: `2026-12-05 01:28 UTC`
- **Unified Codebase & Artifact Provenance**: Frozen code `1d41b51` / artifact repo HEAD `50d609a` (`38` core runtime files, `30,004` raw / `28,012` non-blank LOC)
- **Primary Result Directory**: `/root/RIFT/artifacts` (`l20/`, `a800/`, `motivation/` — strictly read-only)
- **Dual-Hardware Lock**: 100% unified on frozen commit `1d41b51` (`50d609a`) across `8x NVIDIA L20 48GB PCIe` and `8x NVIDIA A800-SXM4 80GB NV8` (real host RAPL verified on both platforms, zero partial/interim/preview fallbacks).
- **Scientific Integrity Guards Active**:
  - `C1`: Clean TP=1 RAPL (`333.8--394.1 W`, calibrated DES host model MAPE `1.75%` across `483` clean TP=1 live rows, excluding `3` contaminated `>395 W` rows; TP=2 diurnal Ray/NCCL polling adds `+40--57 W`).
  - `C2`: Both `-1.0` and `NaN` SLO-infeasible sentinels guarded via `np.isfinite(x) & (x > 0)` with exhaustive 4-way partition assertions (`Mixed Wins`, `PD Energy`, `PD M-Infeas.`, `Both Infeas.`).
  - `C3`: Zero `des_preview` fallbacks active — every Stage 1--7 plot (Figs. 4, 7, 9b, 10a, 10b) reads 100% finalized live hardware artifacts.
  - `C4`: Hard timestamp provenance guard (`|mtime(profile) - mtime(validation)| <= 3600s`) verified across all L20 and A800 profiles.

## Unified `1d41b51` (`50d609a`) Dual-Hardware Dataset Inventory

| Dataset / Artifact | Hardware | Scope / Key Verified Metric | Status |
| --- | --- | --- | --- |
| Hardware Profiles & P2P (`l20/profiles/`, `a800/profiles/`) | L20 + A800 | L20: 4 models x 9 clocks (MAPE `<5%` lat., `<=5.23%` energy); A800: 3 models x 9 clocks (all lat./pow./energy MAPE `<=4.77%`, NVLink `186.7` / `715.9 GB/s`) | `FINAL_UNIFIED` |
| Planner Overhead N=1,000 (`*planner_overhead_n1000.json`) | L20 + A800 | L20 8/64/128 GPUs max P99: `381.3 us` / `3.18 ms` / `6.75 ms`; A800: `697.5 us` / `8.43 ms` / `17.50 ms` | `FINAL_UNIFIED` |
| L1 Park/Wake Microbench (`l1_wake_{l20,a800}.json`) | L20 + A800 | L20: `34.95 W` vs `78.02 W` (P50 `32.89 ms`); A800: `55.21 W` vs `78.54 W` (P50 `5.70 ms`) | `FINAL_UNIFIED` |
| Motivation Live 5-Regime Crossover (`motivation/crossover_6regime/`) | 8xL20 Live | 15/15 live rows + 2D crossover & interconnect sweeps | `FINAL_UNIFIED` |
| Live Stage 1 Rate-Scale (`l20/rate_scale/exp2_aligned_rate_scale.csv`) | 8xL20 Live | `486` rows / `81` cells (`61/62` vLLM-feasible, `98.00%` SLO, `31.03%` GeoMean / `29.6%` mean GPU, `26.03%` / `25.1%` RAPL) | `FINAL_UNIFIED` |
| Live TP=2 Steady & Mooncake Anchor (`exp2_tp2_steady_check.csv`, `exp2b_aligned_mooncake_anchor.csv`) | 8xL20 Live | TP=2: `99.66%` / `99.36%` (`+48.5%` / `+32.8%` GPU); Mooncake: `97.29%` PASS (`2.481 J/gT` Srv #1 vs GreenLLM `89.53%` FAIL) | `FINAL_UNIFIED` |
| Live Stages 2--3 Burst CV & SLO Scale (`exp3b_*`, `exp3_*`) | 8xL20 Live | `48` burst rows + `36` SLO rows (`4/8` burst, `5/6` SLO) | `FINAL_UNIFIED` |
| Live Stage 4 Incremental Ablation (`exp5a_aligned_incremental_ablation.csv`) | 8xL20 Live | `24`/24 live rows (CV=1.0 steady + Qwen3 CV=2.0 Shield `+6.17 pp` + Llama CV=2.0 vs FuDG `69.68%` FAIL) | `FINAL_UNIFIED` |
| Live Stage 5 30-Min Diurnal (`exp4_aligned_diurnal_30min.csv`) | 8xL20 Live | 6/6 rows + 1,800s live timeseries (`94.79%` SLO, `82.50%` WT, `-31.6%` GPU / `-24.6%` Srv) | `FINAL_UNIFIED` |
| Live Stage 6 Sim-to-Real & 3-Rep Variance (`exp6a_*`, `exp_variance_3rep.csv`) | 8xL20 Live | `36` pairs (`7.07%` J/gT, `3.58%` Power MAPE; `42.5%` live Hybrid); 27 variance rows (`0.09--0.42 pp` std) | `FINAL_UNIFIED` |
| Live A800 v2.5 Diurnal, Rate-Scale, Core Matrix, Stress, Ablation, Sim2Real, 3-Rep | 8xA800 Live | Diurnal real RAPL (`736--755 kJ`): `98.57%` SLO, `-48.88%` GPU / `-40.54%` Srv; Rate-Scale `12/15` (`+45.10%`); Core `9/9` (`+39.94%`); SLO `3/3` (`41.2--44.9%`); Burst CV=3 `89.35%` vs GreenLLM `82.90%`; Sim2Real `3.64%` J/gT MAPE | `FINAL_UNIFIED` |
| 5-Seed DES Sweep, LOO Ablation & Dual-HW Scale-Out (`exp2c*`, `exp5a_des*`, `exp6*`, `a800_exp4_scaleout*`) | L20 + A800 DES | Sweep `5,600` runs (`676/700`, `32.86%`); LOO `1,320` rows (`116/120`, `32.26%`); L20 Scale-Out `40/40` all 6 configs (`32.27--41.14%`); A800 Scale-Out `18/18` `#1` (`38.20%`/`38.74%`/`37.39%`) | `FINAL_UNIFIED` |
| Microbench, Sensitivity & Reviewer Audits (`microbench/`, `sensitivity/`, `analysis/`, `closed_loop/`) | L20 Live + DES | Greedy `2,560/2,560` (`100.0%`); Live I5 power cap `98.18%` (`24.4x` vs vLLM `-pl 150W`); Q7 fairness; +-20% error (`96.78--99.74%`); N2 overload (`+3.08 pp`); W3/W6/W7 (95% SLO `55/62` vs Grn `42/62`) | `FINAL_UNIFIED` |

## Section, Figure & Table Sync Matrix

| Artifact | File | Status |
| --- | --- | --- |
| HotCRP Abstract | `HOTCRP_ABSTRACT.md` / `body/00-abstract.tex` | `FINAL_UNIFIED` (100% macro-expanded parity) |
| Sec. 1--9 | `body/01-introduction.tex` .. `body/09-conclusion.tex` | `FINAL_UNIFIED` (code `1d41b51` / artifacts `50d609a`) |
| Fig. 1, 2, 5, 6 | `figure/{01,02,04}-*/fig{1,2,5,6}_*.pdf` | `FINAL_UNIFIED` |
| Fig. 3, 4 | `figure/03-motivation/fig{3,4}_*.pdf` | `FINAL_UNIFIED` (live 8xL20 crossover + unified profiles) |
| Fig. 7 | `figure/06-evaluation/fig7_eval_live_main.pdf` | `FINAL_UNIFIED` (Live 15/15 L20 + Live A800 Diurnal RAPL) |
| Fig. 8 | `figure/06-evaluation/fig8_eval_des_ratesweep.pdf` | `FINAL_UNIFIED` (5-seed unified DES) |
| Fig. 9 | `figure/06-evaluation/fig9_eval_scaleout.pdf` | `FINAL_UNIFIED` (Scale-out 40/40 + Live Stages 2--3) |
| Fig. 10 | `figure/06-evaluation/fig10_eval_ablation_diurnal.pdf` | `FINAL_UNIFIED` (Live Stage-4 Ablation + Live Stage-5 Diurnal) |
| Tables 1--4 | `body/04-design.tex`, `body/06-evaluation.tex` | `FINAL_UNIFIED` (dual-HW N=1,000 overhead + L1 wake) |
