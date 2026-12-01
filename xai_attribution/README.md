# Explainable AI (XAI) Attribution Scripts — Article 3

This folder contains the Explainable AI (Integrated Gradients / SHAP-style) attribution and visualization scripts used to audit **Kassandra-pyr** in Article 3 (*From black-box burned-area maps to fire ecology: Auditing a 30 m deep learning wildfire model in a Mexican peri-urban protected forest*).

> **Note on script naming:** Although several filenames carry the `shap_` prefix from initial development, the attribution engine implemented via `tf.GradientTape` in these scripts is **Integrated Gradients (IG)** (`n_steps = 30`, zero-valued baseline, $\alpha \in [0.01, 1.0]$).

## Main scripts used in the manuscript
- `shap_completo_n30.py` — Core Integrated Gradients computation (`STEPS = 30`, zero baseline) over 120 sampled pixels (60 burned, 60 unburned) from the two highest-fire sequences of 2021, plus fire-vs-non-fire channel importance, dependence plots, beeswarm, temporal decomposition (`t-2`, `t-1`, `t`), pairwise interaction matrix, and spatial attribution maps.
- `generate_all_plots.py` — Unified attribution across all three model branches (Dynamic, Static continuous, and NALCMS land cover).
- `temporal_evolution_clean.py` — Monthly evolution of dynamic attribution across 2021 excluding cloud-validity masks.
- `verify_shap_signal.py` — One-sample *t*-test verifying attribution values against zero (`t = -5.76`, `p = 6.71e-8`) and signal-to-noise diagnostics.

## Complementary / exploratory scripts
- `shap_completo_n50.py`, `shap_completo_v2.py`, `shap_gradcam_v19r2.py`, `shap_socioecological.py`, `temporal_evolution.py`, `generate_methodology_figures.py`, `get_sequence_stats.py`.

## Paths & Execution
Update the HPC directory constants (`RUN_DIR`, `HLS_DIR`, `CLIMATE_DIR`, `STATIC_TIF`, `Y_DIR`) at the top of each script before running against your local trained `.keras` checkpoint and input rasters.
