# KASSANDRA-PYR

Attention ConvLSTM-UNet for spatiotemporal burned-area classification in the La Primavera Flora and Fauna Protection Area (APFFLP), Jalisco, Mexico.

Code accompanying:
- **Article 2:** *Kassandra-pyr: A Deep Learning Model for Spatial Classification of Burned Areas* (Galván Lara et al., submitted).
- **Article 3:** *From black-box burned-area maps to fire ecology: Auditing a 30 m deep learning wildfire model in a Mexican peri-urban protected forest* (Galván Lara et al., prepared for *Remote Sensing of Environment*).

## Repository contents
- `code/v19py/` — Model V19 (training, evaluation, F2 analysis, seasonal probability maps) and exported notebooks.
- `code/` — Evaluation and figure scripts, `setup_v19.*`, `requirements.txt`, and `generador_mensual_y.py` (builds monthly burned-area target masks).
- `xai_attribution/` — **Article 3 XAI / Integrated Gradients (SHAP-style) attribution scripts** (`shap_completo_n30.py`, `generate_all_plots.py`, `temporal_evolution_clean.py`, `verify_shap_signal.py`, and complementary scripts). See `xai_attribution/README.md` for details.
- `results/` — Small result files (training history, validation-selected threshold, test metrics).
- `figures/` — Article and supplementary figures.

## Method in brief
- **Model (Article 2):** ConvLSTM + U-Net with attention gates and a static-feature branch; Focal Tversky loss; Platt calibration; F2-optimal threshold selected on 2023 validation and applied unchanged to 2024 test (train 2020–2022, validation 2023, test 2024). Primary metrics are computed on pixels inside the protected-area polygon (ANP).
- **Explainable AI Audit (Article 3):** Integrated Gradients (`n_steps = 30`, zero baseline) implemented in `xai_attribution/` across 120 sampled pixels (60 burned, 60 unburned) from the 2021 fire season, decomposing attribution across branches (Dynamic, Static, NALCMS), fire-triangle drivers, temporal memory (`t-2`, `t-1`, `t`), pairwise interactions, spatial maps, and monthly seasonal evolution. *(Note: scripts prefixed with `shap_` implement Integrated Gradients via `tf.GradientTape`.)*

## Reproducing
Run from the project root; paths are set at the top of each script (or via `--base` / `--run-dir` where available). Dependencies: `pip install -r code/requirements.txt`.
1. Train: `code/v19py/ConvLSTM_UNet_V19.py` (SLURM example: `code/v19py/submit_v19_gpu.sh`).
2. Predictions for 2023 validation and 2024 test: `python code/reevaluar_completo.py`
3. Restrict evaluation to in-polygon pixels and refit Platt scaling: `python code/reevaluar_solo_ANP.py`
4. Article 2 figures: `python code/generar_todas_las_figuras.py --sub evaluacion_ANP`
5. **Article 3 XAI / Integrated Gradients attribution & plots:**
   - Core attribution & plots: `python xai_attribution/shap_completo_n30.py`
   - Unified 3-branch attribution: `python xai_attribution/generate_all_plots.py`
   - Monthly evolution (excluding cloud masks): `python xai_attribution/temporal_evolution_clean.py`
   - Statistical signal check (*t*-test): `python xai_attribution/verify_shap_signal.py`

## Data layout used on the processing server
- Predictors (X): `x/` (HLS mosaics, TerraClimate, static stack `x/Topographic_DL_Dataset/version1/static_features_LaPrimavera_30m_V20.tif`).
- Target (y): `y_binaria/GEE_Incendios_Binario/` holds one binary mask per fire event (260 events, 2020-2024). Their monthly union is identical to the 42 monthly masks in `y_binaria/GEE_Incendios_Mensual/`, which the evaluation scripts read (checked with `code/comparar_targets.py`).
- Absolute paths such as `/lustre/home/...` are those of our server and must be adapted.

## Data availability
Inputs are public (HLS, TerraClimate, NASADEM, NALCMS 2020, WorldPop, fire polygons); see the Data Availability Statement of the articles.
Model weights and processed arrays are not included here because of size: [Zenodo DOI to be added].

## License
Code released under the [MIT/Apache-2.0] License (see `LICENSE`).

## Citation
[Add DOI after publication]
