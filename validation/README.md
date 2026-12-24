# External chemical series and convex loss checks

Run from the repository root after the main README pipeline, in its activated Python environment. The external results use the same 217 descriptor columns and the same training records as the original human assay.

```bash
export PYTHONPATH=src
python -m pip install pyarrow==26.0.1
python validation/prepare.py
python validation/refit.py
python validation/evaluate.py
python validation/figure.py
```

The first step downloads the [CensorADMET clearance file](https://github.com/eva-mitropoulou/censorADMET/blob/f8a6a5d7f2d03b4030f81feb8f1a6dd3a0a1a807/data/admet_endpoints/Clearance_mLminkg.parquet) and checks SHA-256. The p scale here is negative log10 of clearance in mL/min/kg. For raw less-than reports the finite p endpoint is the lower bound. For greater-than reports it is the upper bound. The original inequality direction is retained after back-transformation. Examples checked against ChEMBL activity IDs 33031, 1727388 and 1741359. Use the exact filtering expression in prepare.py. No species or assay description has been manually adjudicated across the full sample.

The second step checks all eight original model predictions before generating 100 pairs of refitted models on scaffold bootstrap samples (seeds 20261224 through 20261323, model seed 42) and ten pairs using feature subsampling (seeds 20261324 through 20261333). The third step recomputes tables under results/validation. The original panel is the temporal HLM test set. The novel panel requires a nonempty Murcko scaffold absent from all ExpansionRx structures. Parent and narrow are overlapping sensitivity samples. The test resampling seed is 20271224 plus replicate index. Acyclic structures form a single group when present. These are exploratory stability summaries.

## Files

- [Plan](PLAN.md) and [record counts](tables/flow.json)
- [All bounds](tables/bounds.csv) for four losses and all 28 pairs. Negative favors candidate. Equal columns use equal scaffold weights. Document columns weight source documents equally. Masking uses the exact-only subset with values strictly outside the 20th and 80th percentiles replaced by limits. The truth is in the exact column.
- [Replicate values](tables/repetitions.csv) and [stability summaries](tables/uncertainty.csv). Training and joint rows reuse the same refits. Lower and upper are the 2.5th percentile of lower bounds and 97.5th percentile of upper bounds. The seed experiment changes feature sampling and should be summarized with the observed extrema.

## Sources and rights

Original scripts are MIT licensed. Derived validation tables are provided under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). This project filtered, transformed and summarized curated data. No raw data are bundled.

- EMBL-EBI, [ChEMBL 36](https://doi.org/10.6019/CHEMBL.database.36), CC BY-SA 3.0. [Zdrazil et al.](https://doi.org/10.1093/nar/gkad1004).
- Mitropoulou and Giannopoulos, [CensorADMET software](https://doi.org/10.5281/zenodo.21417709), [preprint](https://doi.org/10.26434/chemrxiv.15006239/v1) and [data attribution](https://github.com/eva-mitropoulou/censorADMET/blob/f8a6a5d7f2d03b4030f81feb8f1a6dd3a0a1a807/ATTRIBUTION.md).
- Expansion Therapeutics and OpenADMET, [ExpansionRx](https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data), CC BY 4.0. See the repository README for the original training procedure.
