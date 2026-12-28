# PCB soil depth profiles — reproducible analysis
Version 1.0.0 (2026-12-27)

Code accompanying the manuscript by Nada Marković, Miljan Šunjević, Aleksandra Čavić, Sonja Dmitrašinović and Maja Brborić. This repository contains analysis and plotting scripts, **not** the restricted industrial measurement workbook. No original measurements or site identifiers are distributed here.

## Reproduction
Obtain access to the original workbook through the corresponding author, subject to data-custodian authorisation. Keep the workbook and outputs outside the public repository. The loader expects the original worksheet structure, including the shallow soil, borehole and particle-size records. The scripts assert that the authorised workbook contains the corrected value of 1238 mg kg⁻¹ for zone 18 at 20–40 cm; no silent replacement of the source workbook is performed. The 14 analysis/plotting entry points were run successfully with Python 3.12.16 on 27 December 2026.

```bash
python -m venv .venv
# Activate the environment (platform-specific)
python -m pip install -r requirements-lock.txt
python run_all.py "/path/to/authorised_workbook.xlsx" --output "/private/path/run"
```

The workflow covers paired depths and fingerprints, uncertainty propagation, held-out prediction, screening decisions, Bayesian model sensitivity, exact concentration-stratified re-pairing, alternate concentration endpoints, particle-size fractions and six numbered publication figures (PDF, SVG, PNG and 500 dpi TIFF). Individual scripts use the fixed seeds specified in their source; output depends on the authorised workbook and environment. The scripts write private logs, intermediate data and figures to the requested output directory. Do not commit any such data, logs or outputs unless authorised.

The phase-4 output is exploratory. The training-fold-only Bayesian audit provides the definitive held-out prior sensitivity. Final model descriptions and reporting endpoints follow the manuscript and Supplementary Materials. The numbered figure exports in `run/figures/` are the revised publication versions, not the earlier JHM layout. Figure 4 preserves the validated original model and revised panel B; other figure layouts were reconstructed from the verified calculations. Export metadata and font rendering can differ on other platforms.

No licence is asserted here: the authors must select a software licence before public distribution. No permission to redistribute the restricted measurement records is implied.
