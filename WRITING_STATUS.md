# RiftServe OSDI '27 Writing & SSOT Sync Status (`WRITING_STATUS.md`)

- **Last SSOT Sync**: `2026-12-02 01:20 UTC`
- **Tracked Codebase**: `3abaea5` (`39` core runtime files, `32,690` raw / `30,648` non-blank LOC)
- **Primary Result Directory**: `/data/rift-results/osdi27_v3/` (read-only)
- **Milestone-1b/1c Data Provenance Note**: Design, algorithm, and implementation text is aligned to merged `3abaea5`; existing 5-seed DES (`4e96f0e`), 3-point gate (`4e96f0e`), and interim Stage-1 paired RIFT rows (`4ee51d9..ee1c97f`) pre-date the latest Milestone-1b/1c fixes and await the unified rerun after Wave E locks all non-RIFT baselines.
- **Scientific Integrity Guards Active**:
  - `C1`: `gate_live_3pt.csv` whole-server RAPL excluded (concurrent CPU DES contamination); clean TP=1 RAPL (`331.7--392.2 W`, calibrated DES host model MAPE `2.05%` across `395` clean TP=1 live rows, excluding `31` contaminated `>395 W` rows; TP=2 diurnal Ray/NCCL polling adds `+45--60 W`, `13.29%` residual under TP=1 fit).
  - `C2`: Both legacy `-1.0` and post-`4a66b7b` `NaN` SLO-infeasible sentinels guarded via `np.isfinite(x) & (x > 0)` with exhaustive 4-way partition assertions (`Mixed Wins`, `PD Energy`, `PD M-Infeas.`, `Both Infeas.`) in `exp1_crossover_*` and `exp1b_interconnect_*`.
  - `C3`: `des_preview/` explicitly tagged as *DES Preview (Pending Live Stages 2--5)* in captions and plots; non-RIFT locked progress for Stages 1, 5, and 7 tracked transparently without contaminating paired RIFT ratios.
  - `C4`: Hard timestamp provenance guard in `build_ssot.py` (`|mtime(profile) - mtime(validation)| <= 3600s`) prevents profile-vs-validation split-brain (`profiles_pre_3abaea5_backup/`).

## Dataset Provenance & 7-Stage Live Campaign Progress

(Stage numbering matches `/root/RIFT/scripts/run_osdi27_v3_aligned_campaign.py` verbatim.)

| Dataset / Artifact | Provenance SHA | Rows / Scope | Status |
| --- | --- | --- | --- |
| Hardware Profiles (`profiles_pre_3abaea5_backup/*_tp*_*.json`) | `v3 (Nov 30 matched)` | 4 models x 9 clock tiers (matched profile+validation; direct `p2p_bench.py` profiles in `profiles/` await unified reruns) | `PRE_FIX_V3 (matched profile+validation)` |
| Planner Overhead (`exp0_env_and_planner_overhead.json`) | `4e96f0e` | 8 GPUs P50/Max N=10 (`666.4` / `748.4 us`), 64 GPUs P50/Max N=5 (`3.77` / `3.79 ms`) | `PRE_FIX_V3 (N>=100 rerun queued)` |
| 2D Crossover & Interconnect (`exp1*`, `exp1b*`) | `4e96f0e` | 4 models x 32 cells x APC/BW | `PRE_FIX_V3` |
| 3-Point Live Gate (`gate_live_3pt.csv`, GPU-only NVML) | `4e96f0e` | 15 rows (`3/3` pass, `21.16%` GPU GeoMean) | `PRE_FIX_V3 (pending unified rerun)` |
| 5-Seed DES Rate Sweep (`exp2c_des_full_rate_sweep.csv`) | `4e96f0e` | `5,600` runs (`655/700`, `22.77 +/- 0.46%` Iso-SLO) | `PRE_FIX_V3 (pending unified rerun)` |
| 5-Seed Cluster Scale-Out (`exp6_scaleout_*.csv`) | `4e96f0e` | 6 configs x 320 rows (16--128 GPUs + NVLink/RoCE) | `PRE_FIX_V3 (pending unified rerun)` |
| Live Stage 1 Rate-Scale (`exp2_aligned_rate_scale.csv`) | `4ee51d9..ee1c97f` | `246` paired rows / `41` cells (`25.41%` GPU / `21.37%` WS); `385` baseline + `41` RIFT = `426` total live rows (`15/15` curves w/ 5/5 non-RIFT locked) | `INTERIM_LIVE_V3 (8/15 paired curves, 246 paired rows; 15/15 curves w/ 5/5 non-RIFT baselines locked, 426 total live rows; pre-`3abaea5` snapshot while unified rerun has 7/15 paired & 8/15 baseline curves in flight)` |
| Live Stage 2 Burst CV (`exp3b_aligned_burst_cv.csv`) | `des_preview` (pre-`4e96f0e`) | 48 rows | `PENDING_LIVE (DES Preview fallback)` |
| Live Stage 3 SLO Scale (`exp3_aligned_slo_scale.csv`) | `des_preview` (pre-`4e96f0e`) | 36 rows | `PENDING_LIVE (DES Preview fallback)` |
| Live Stage 4 Ablation (`exp5a_aligned_incremental_ablation.csv`) | `des_preview` (pre-`4e96f0e`) | 32 rows (`rift_no_chunk_cocontrol` dropped from default ablation scripts) | `PENDING_LIVE (DES Preview fallback)` |
| Live Stage 5 Diurnal 30-min (`exp4_aligned_diurnal_30min.csv`) | live baselines (`ee1c97f`) + `des_preview` plot fallback | 5/6 live baselines (distserve, dynamollm, ecoserve, greenllm, vllm); DES Preview plotted pending unified RIFT | `INTERIM_LIVE_V3 (5/6 non-RIFT locked; DES Preview fallback)` |
| Live Stage 6 Sim-to-Real (`exp6a_aligned_sim2real_{live,des}.csv`) | `des_preview` (pre-`4e96f0e`) | 36 DES preview rows (2/4/8-GPU multi_tenant_mix) | `PENDING_LIVE (DES Preview only; not plotted)` |
| Live Stage 7 Mooncake Anchor (`exp2b_aligned_mooncake_anchor.csv`) | live baselines (`ee1c97f`) | 5/6 rows (distserve, dynamollm, ecoserve, greenllm, vllm) | `INTERIM_LIVE_V3 (5/6 non-RIFT locked; pending unified RIFT)` |
| Sec. 7 Negative Findings (`batch4_regression_final/E,F,G` + `exp7`) | Batch-4 / `osdi27` | TW `18` pairs (`11` Pure-PD, `7` untriggered; retired), L2 `+1.4--13.2%` Iso-SLO (`+3.54%` overloaded) | `PRE_FIX_V3` |

## Section, Figure & Table Sync Matrix

| Artifact | File | Status |
| --- | --- | --- |
| HotCRP Abstract | `HOTCRP_ABSTRACT.md` / `body/00-abstract.tex` | `PRE_FIX_V3` (anchored on pre-fix v3 artifacts pending unified reruns) |
| Sec. 1--5, 7--9 | `body/01-introduction.tex` .. `05`, `07`..`09` | `ALIGNED_HEAD` (aligned to `3abaea5`) |
| Sec. 6 Evaluation | `body/06-evaluation.tex` | `INTERIM_LIVE_V3 (8/15 paired curves, 246 paired rows; 15/15 curves w/ 5/5 non-RIFT baselines locked, 426 total live rows; pre-`3abaea5` snapshot while unified rerun has 7/15 paired & 8/15 baseline curves in flight)` + `PRE_FIX_V3` DES + `PENDING_LIVE` Stages 2--7 |
| Fig. 1, 2, 5, 6 | `figure/{01,02,04}-*/fig{1,2,5,6}_*.pdf` | `ALIGNED_HEAD` (aligned to `3abaea5`) |
| Fig. 3, 4 | `figure/03-motivation/fig{3,4}_*.pdf` | `PRE_FIX_V3` (matched `profiles_pre_3abaea5_backup/`) |
| Fig. 7 | `figure/06-evaluation/fig7_eval_live_main.pdf` | `INTERIM_LIVE_V3 (8/15 paired curves, 246 paired rows; 15/15 curves w/ 5/5 non-RIFT baselines locked, 426 total live rows; pre-`3abaea5` snapshot while unified rerun has 7/15 paired & 8/15 baseline curves in flight)` |
| Fig. 8 | `figure/06-evaluation/fig8_eval_des_ratesweep.pdf` | `PRE_FIX_V3` |
| Fig. 9 | `figure/06-evaluation/fig9_eval_scaleout.pdf` | Panel (a) `PRE_FIX_V3` / Panel (b) Stages 2--3 `PENDING_LIVE (DES Preview fallback)` |
| Fig. 10 | `figure/06-evaluation/fig10_eval_ablation_diurnal.pdf` | Panel (a) Stage 4 `PENDING_LIVE (DES Preview fallback)` / Panel (b) Stage 5 `INTERIM_LIVE_V3 (5/6 non-RIFT locked; DES Preview fallback)` |
| Tables 1--4 | `body/04-design.tex`, `body/06-evaluation.tex` | `PRE_FIX_V3` (matched profiles; `N=10`/`N=5` exp0 labeled P50/Max) |
