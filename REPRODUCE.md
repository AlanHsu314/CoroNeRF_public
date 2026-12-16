# Reproducing CoroNeRF

Pipeline: **build LUT** (`data/README.md`) → **build dataset** (`datasets/README.md`) →
**train benchmarks** → **run ensemble/error-localization diagnostics** → **render figures/tables**.
Set `dataset_dir` / `LUT_dir` in the specs to your regenerated paths first.

Figure and table numbers follow the revised paper: CR2283 is the development scene, CR2290 the held-out scene.

## 1. Train the paper benchmarks
Each writes `runs_benchmarks/<name>/` with per-run `summary.json` + an `aggregate*.csv`.
```bash
python scripts/run_benchmark.py --spec 2026_11_07__paper_A3_joint_representation.yaml            # Table 13 / Figs 2, 11
python scripts/run_benchmark.py --spec 2026_08_16__paper_B2_joint_target_channel_ablation.yaml   # Table 16 (and Table 13's Hash20 rows)
python -m coronerf.tools.global_val --spec configs/benchmarks/2026_08_31__global_val_paper_B2.yaml --device cuda # generate global common-probe metric
python scripts/run_benchmark.py --spec 2026_08_31__paper_C2_noise_view_stress_test.yaml          # Fig 5 / Table 17
python scripts/run_benchmark.py --spec 2026_09_14__paper_D2_abundance_mismatch.yaml              # Table 18
python scripts/run_benchmark.py --spec 2026_09_17__paper_E2_loss_ablation.yaml                   # Table 14
python scripts/run_benchmark.py --spec 2026_06_19__paper_F_epistemic_uncertainty.yaml            # σ_ens ensemble (Tables 3–11)
```
`2026_08_20__paper_A2_density_representation_fe_pair.yaml` is the earlier density-only representation benchmark
(Fe XIII pair, GT temperature supplied); the joint benchmark `paper_A3` above replaces it in the paper.

### 1b. Held-out scene (CR2290) and quadrature mismatch
Both need their own master dataset first (`data/README.md` for CR2290's `psi_fields.npz`, `datasets/README.md`):
```bash
python scripts/run_benchmark.py --spec vpgen_multiline_cr2290.yaml                    # CR2290 master set (3000 views)
python scripts/run_benchmark.py --spec vpgen_multiline_step1024.yaml                  # CR2283 master set at step 1/1024
python scripts/run_benchmark.py --spec 2026_11_06__paper_F_heldout_cr2290.yaml        # held-out ensemble: Tables 1, 21, 22 / Figs 19-21
python scripts/run_benchmark.py --spec 2026_11_10__paper_F_quadrature_step1024.yaml   # quadrature mismatch: Tables 19, 20
```
Both ensembles are `paper_F` on its canonical conditions with only the dataset (and, for CR2290, the noise seed)
changed; their run names repeat `paper_F`'s, so runs pair by name and seed.

## 2. Ensemble/error-localization diagnostics (needs the paper-F ensemble runs)
```bash
python -m coronerf.tools.disagreement --kind batch --spec seed_disagreement_batch_paper_F.yaml --device cuda # specifically for ensemble panels (Figs 6, 9 and 21)

python -m coronerf.tools.disagreement --kind baselines --spec baselines_paper_F.yaml --device cuda   # correlations, sparsification/nAUSE, E_cap, LOO
```
Writes `runs_identifiability/`. Toggles inside the spec select LOO, bootstrap resamples (2000),
and the exact-random reference.

The same analysis for the two ensembles of 1b:
```bash
python -m coronerf.tools.disagreement --kind batch --spec seed_disagreement_batch_heldout_cr2290.yaml --device cuda   # Fig 21 (CR2290 row)
python -m coronerf.tools.disagreement --kind baselines --spec baselines_heldout_cr2290.yaml --device cuda            # Tables 1, 22
python -m coronerf.tools.disagreement --kind baselines --spec baselines_quadrature_F.yaml --device cuda              # Table 20
```
`baselines_heldout_cr2290.yaml` builds CR2290's own operator (linearized at CR2290's truth).
`baselines_quadrature_F.yaml` keeps `paper_F`'s base block verbatim, so it shares `paper_F`'s operator (whichever spec
runs first builds it). Every baselines folder also scores the deployable inverse emissivity b̂_E (`emis_hat`, from
the reconstruction) next to the oracle b_E (`emis`, from the truth).

## 3. Figures & tables

Invocation: `python -m coronerf.tools.paper_figures --kind <KIND> --spec <spec>.yaml [--device cuda]`
(`--kind` is one of `_KIND` in `coronerf/tools/paper_figures.py`; `--index` regenerates `REGISTRY.md`.)

| Fig | Sec | `--kind` | `--spec` (in `configs/paper_figures/`) |
|----:|:---|:---|:---|
| 1 | main | — | schematic (not one spec): channel strip = `channel_strip` + `setup_channel_strip.yaml`; corona/field via `coronerf.tools.diagram` + `configs/diagram/*` |
| 2 | main | `shell_panels` | `paper_A3_joint_ne_shell_r1p5.yaml` |
| 3 | main | `los_filmstrip` | `paper_B2_los_filmstrip_3row.yaml` |
| 4 | main | `image_field_grid` | `paper_B2_image_field_grid.yaml` |
| 5 | main | `heatmap` | `paper_C2_noise_view_heatmaps_x1.yaml` |
| 6 | main | `ensemble_panels` | `uq_ensemble_panels.yaml` |
| 7 | main | `uq_baseline_summary` | `uq_baseline_summary.yaml` |
| 8 | main | `uq_errorcap_ladder` | `uq_errorcap_ladder.yaml` |
| 9 | app | `ensemble_panels` | `uq_ensemble_panels_appendix.yaml` |
| 10 | app | `uq_sparsification` | `uq_sparsification.yaml` |
| 11 | app | `shell_panels` | `paper_A3_joint_temp_shell_r1p5.yaml` |
| 12 | app | `robustness_shell` | `paper_E2_loss_transition_shell_residuals_r1p5.yaml`|
| 13 | app | `multi_radius` | `paper_B2_all4_multi_radius_shells.yaml` |
| 14 | app | `radial_curves` | `paper_B2_spectral_radial_curves.yaml` |
| 15 | app | `image_field_grid` | `paper_B2_image_field_grid_appendix.yaml`|
| 16 | app | `robustness_shell` | `paper_C2_field_robustness_shell_r1p5.yaml` |
| 17 | app | `denoising` | `paper_C2_noisy_obs_denoising.yaml` |
| 18 | app | `robustness_shell` | `paper_D2_abundance_shell_r1p5.yaml` |
| 19 | app | `multi_radius` | `heldout_cr2290_multi_radius_shells.yaml` |
| 20 | app | `los_filmstrip` | `heldout_cr2290_los_filmstrip.yaml` |
| 21 | app | `ensemble_panels_multiscene` | `uq_ensemble_panels_multiscene.yaml` |
| 22 | app | `los_filmstrip` | `paper_F_los_filmstrip_appendix.yaml` |
| 23 | app | `los_filmstrip` | `paper_F_los_filmstrip_appendix_temp.yaml` |
| 24 | app | `los_filmstrip` | `paper_F_los_filmstrip_emissivity.yaml` |

The density-only versions of Figs 2 and 11 from the earlier benchmark are `paper_A2_density_shell_r1p5.yaml` and
`paper_A2_density_slice_r1p5.yaml`; `paper_B2_los_filmstrip.yaml` is Fig 3 without its emissivity row.

Tables come from the run outputs:
- **Table 2** (renderer step-size convergence):
  `python -m coronerf.tools.convergence --kind stepsize --spec convergence_stepsize_paperF.yaml --device cuda`.
- **Field- and image-space metrics** (Tables 1, 13, 14, 16–19, 21): each benchmark's `aggregate*.csv` and per-run
  `summary.json` (inner-band MAE: `final/ne_shell_inner/shell_mean_abs_dlog_mean`,
  `final/temp_shell_inner/shell_mean_abs_dlog_mean`).
- **Localization metrics** (Tables 1, 3–11, 20, 22): `runs_identifiability/baselines/<name>/<condition>/baselines.json`
  (and `baselines_manifest.json`) from step 2.

## Compute & determinism
One reconstruction ≈ 3 GPU-h (80 GB A100); a K=10 ensemble ≈ 30 GPU-h; the full cross-condition
study ≈ 330 GPU-h, ten conditions in Tables 3–11 ≈ 300 GPU-h. The held-out ensemble (20 runs) ≈ 61 GPU-h and the
quadrature-mismatch ensemble (10 runs) ≈ 31 GPU-h on the same GPU. The joint representation benchmark ran on one
RTX 4090 (Table 13 lists the training time per model). Hash-grid training is not bitwise-reproducible, so expect
small run-to-run differences; we report mean ± std across seeds.
