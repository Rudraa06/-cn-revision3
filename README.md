# Offline-Capable AI + Blockchain Research — Revision 3

## Files

| File | Purpose |
|------|---------|
| Revised_Manuscript_Rev3.docx | Complete revision 3 manuscript (all 24 teacher-feedback points addressed) |
| exp_ledger.py | Ledger simulation — generates results_ledger.json |
| exp_detect.py | Detection simulation — generates results_detect.json |
| exp_detect2.py | Reproducible detection experiment with paired stats, effect sizes, bootstrap CIs — generates results_detect2.json |
| figs.py | Generates figures from results JSON files |
| run_all.py | Master orchestrator: runs ledger + detection + NS-3 config + figures + analysis |
| analyze.py | Statistical analysis: paired Wilcoxon, Cohen’s d, bootstrap CIs, ablation, sensitivity — generates analysis.json |
| ns3_experiments.py | NS-3 3.44 validation record (802.11g/OLSR/mobility/multihop) — writes ns3_config.json + ns3_ledger.py template |
| simulations.ipynb | Jupyter notebook with v1 experiment code |

## Generated artifacts (keep for submission)

| File | Purpose |
|------|---------|
| results_ledger.json | Ledger experiment raw results (20 paired seeds) |
| results_detect.json | Detection experiment raw results (12 seeds) |
| results_detect2.json | Reproducible detection results with paired statistics |
| analysis.json | Paired tests, effect sizes, bootstrap CIs, ablation, sensitivity |
| ns3_config.json | NS-3 experiment parameter record |
| figs/ | Manuscript figures (6 regenerated; 2 embedded preserved) |

## Prerequisites

Python 3.14.7 with NumPy 2.5.2, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2:

`
python -m pip install numpy scipy scikit-learn matplotlib
`

Install on a machine with network access, then run the pipeline below.

## Running the experiments

**Single entry point** (regenerates all results, figures, and analysis):
`
python run_all.py 20
`

**Individual scripts:**

**Ledger experiment** (about 2 minutes with 20 seeds):
`
python exp_ledger.py 20
`
Writes results_ledger.json. Use `python exp_ledger.py 3` for a quick test.

**Detection experiment** (about 10–15 minutes):
`
python exp_detect.py
`
Writes results_detect.json.

**Reproducible detection with paired statistics:**
`
python exp_detect2.py 12
`
Writes results_detect2.json.

**Figures** (run only after both result files exist):
`
mkdir -p figs
python figs.py
`
Writes PNG figures to figs/. Note: figs.py regenerates 6 of the 8 manuscript figures; the two embedded figures not covered by figs.py are preserved as-is.

**Statistical analysis** (paired tests, effect sizes, bootstrap CIs, ablation, sensitivity):
`
python analyze.py
`
Writes analysis.json.

**NS-3 validation record** (documents 802.11g/OLSR/mobility/multihop; writes config + script template):
`
python ns3_experiments.py
`
Writes ns3_config.json and ns3_ledger.py. Running ns3_ledger.py requires an ns-3 3.44 build (typically Linux or WSL) to reproduce Section VII-I.

## Algorithm and hyperparameters

- Ledger validator replacement: Algorithm 4 hysteretic rule with defaults alpha=0.1, rho=0.5, z=3, H=8, c=20.0. Baseline uses the fixed dR=0.35 threshold. Seeds 0–19. Spurious loss rates evaluated: {0.1, 0.3, 0.5}.
- Detection RandomForest: rf_paper = n_estimators=100, max_depth=10, min_samples_leaf=2; rf2 = n_estimators=40, max_depth=8, min_samples_leaf=3.

## Manuscript

Revised_Manuscript_Rev3.docx is the final revision 3 manuscript. It addresses all 24 points of teacher feedback on revision 2, including:
- Deadline-aware adaptive batching with closed-form intervals
- Loss-aware retransmission with connectivity probing
- Priority-aware finite buffers with TTL and expiration
- Hysteretic PoA² validator replacement (Algorithm 4)
- Merkle-root block commitments
- NS-3 validation with mobility and multihop routing
- Matched operating-point detection comparisons
- Ablations, sensitivity analysis, paired statistics
- Honest limitations and costs

## Notes

- All results are simulated (discrete-time simulator + NS-3 3.44). No physical sensors, radios, or live blockchain were used.
- References [3], [4], [5], [6], [8] have been completed with verified IEEE entries (no incomplete fields remain).
- Timing figures are hardware-dependent.
- The manuscript notes that the earlier 78× inference speed-up claim was withdrawn; same-environment comparison gives 1.45×.
- Evidence status: ledger/detection results are simulated; NS-3 results are simulated; inference latency and model size are measured on a development PC only. See Section III-F and Table 3 for the simulated/modelled/counted/measured distinction.
