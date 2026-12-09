# EDM-MCDM-Ti64

Data and code for:

> R.K. Ghadai, K. Kalita. *Robust multi-criteria selection of EDM parameters for Ti-6Al-4V in de-mineralised water under measurement uncertainty.* 23rd CIRP Conference on Electro-Physical and Chemical Machining (ISEM XXIII), Cardiff, 2027.

Die-sinking EDM of Ti-6Al-4V (Grade 5) with a 3 mm copper electrode in de-mineralised water: 20 runs at 19 distinct combinations (S1–S19) of current, pulse-on time and pulse-off time, evaluated on MRR, TWR and Ra. Five MCDM methods (TOPSIS, GRA, MOORA, EDAS, VIKOR) are crossed with four weighting schemes (equal, entropy, standard deviation, CRITIC), followed by concordance, Pareto-dominance and leave-one-alternative-out rank-reversal analyses and SMAA-2 with weight, ordinal-preference and measurement uncertainty.

## Contents

| Path | Content |
|---|---|
| `data/edm_water_20runs.csv` | 20 runs: I (A), Ton (µs), Toff (µs), MRR and TWR (mg/min), Ra (µm) |
| `data/pmedm_centre_replicates.csv` | Three SiC-PMEDM centre runs on the same set-up; their CVs define the high-noise scenario |
| `code/dmwater_mcdm_analysis.py` | Full pipeline: influence diagnostics, nested cross-validation, 5 methods × 4 weightings, concordance, Pareto dominance, leave-one-alternative-out rank reversal, SMAA-2 |
| `code/make_conference_figures.py` | Figs. 1–4 of the paper (column width) |
| `results/*.csv` | Every number reported in the paper and its appendix |
| `figures/` | 600 dpi figures; `figures/conference/` holds Figs. 1–4 |
| `supplementary/Appendix_A.pdf` | Appendix A of the paper (items A1–A10) |

## Figure map

| Paper | File |
|---|---|
| Fig. 1 | `figures/conference/Fig1_objective_space.png` |
| Fig. 2 | `figures/conference/Fig2_rank_distribution.png` |
| Fig. 3 | `figures/conference/Fig3_smaa_acceptability.png` |
| Fig. 4 | `figures/conference/Fig4_noise_sweep.png` |
| Fig. A2 | `figures/Fig2_main_effects.png` |
| Fig. A6 | `figures/Fig3_rank_correlation.png` |
| Fig. A8 | `figures/Fig7_rank_reversal_loo.png` |

## Reproducing the results

```bash
pip install -r requirements.txt
cd code
python dmwater_mcdm_analysis.py    # about 2 min; writes results/ and figures/
python make_conference_figures.py
```

Python 3.10 or later. All stochastic steps use a fixed seed (2024). Small differences in the last decimal place can occur between library versions (for example in Gaussian-process hyperparameter optimisation).

## Data notes

- Pulse-on and pulse-off times are in microseconds.
- Setting S11 (12 A, 10 µs, 10 µs) was run twice; the decision matrix uses the mean of the pair.
- The TWR of run 2 (S2: 3 A, 30 µs, 10 µs; 0.256 mg/min) is flagged by the Bonferroni outlier test (p = 0.014). It is physically plausible and is kept; its influence appears in the rank-reversal analysis.
- The SiC powder-mixed experiments at the same settings are analysed in the companion repository [SiC-PMEDM-Ti64](https://github.com/kanak02/SiC-PMEDM-Ti64).

## Licence

Code: MIT (see `LICENSE`). Data and figures: CC BY 4.0.

## Contact

Ranjan Kumar Ghadai, Manipal Institute of Technology, Manipal Academy of Higher Education, Manipal, India (ranjan.ghadai@manipal.edu)
