# Do assay limits change how we rank clearance models?

**Ankit Dhattarwal** · Independent researcher · Computational drug discovery<br>
Research code and results · Manuscript in preparation · No peer review yet

[Key results](#key-results) · [How it works](#how-it-works) · [Reproduce the study](#reproduce-the-study) · [Tables](#explore-the-evidence) · [Limitations](#limitations)

![On 1,010 human liver microsomal reports, including assay limits preserved 16 model comparisons, reversed 4 and left 8 unresolved.](evidence/summary.svg)

## Abstract

When a lab reports clearance as **below 4.5**, dropping that observation changes which molecules count toward a model's score. Can we keep the report without guessing its true value?

This retrospective study compares eight regression models on the [OpenADMET–ExpansionRx temporal split](https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data/tree/6b898ccc43d10d25b230fb09e22a6e30c30022b5). For each pair, we calculate the smallest and largest mean absolute error difference compatible with the assay reports. In the human liver microsome test set, **4 of 28 comparisons reversed** when we included inequalities. The result depended on the chemical groups represented and the transformation used during training.

## Key results

The fraction of human clearance reports given as inequalities rose from **1.26% in training** (48 of 3,807) to **22.57% in testing** (228 of 1,010). Excluding those reports would remove over a fifth of the measured test compounds.

| Test assay | Exact reports | Inequalities | Ordering preserved | Reversed | Unresolved |
|---|---:|---:|---:|---:|---:|
| Human liver microsomes (HLM) | 782 | 228 | 16 | **4** | 8 |
| Mouse liver microsomes (MLM) | 1,170 | 94 | 25 | **2** | 1 |

Each row compares all 28 pairs of eight models on the primary scale, log₁₀(1 + clearance), with clearance in mL/min/kg. “Unresolved” means the range of differences includes zero. Missing assay reports are excluded.

### Two examples from the human assay

| Candidate versus squared-loss LightGBM | Exact reports only | All compatible outcomes | Interpretation |
|---|---:|---:|---|
| Absolute-loss LightGBM | −0.01030 | [−0.01144, −0.00342] | Candidate stays ahead |
| Tobit with 1.5× working scale | +0.00790 | [−0.01571, −0.00669] | Candidate moves ahead |

Negative values favor the candidate. The first row was the primary comparison. The second illustrates a reversal selected after examining the results.

[![Paired mean absolute error differences for seven models against squared-loss LightGBM in human and mouse assays](evidence/model_ranges.png)](evidence/model_ranges.pdf)

Diamonds show exact reports alone. Green segments cover the possible paired differences after adding inequality reports. They describe uncertainty about the measurements, not statistical confidence intervals.

## External validation

The same human models were evaluated on **4,970 ChEMBL compounds** spanning **2,760 Murcko scaffolds** absent from ExpansionRx. The L1 minus L2 mean absolute error range stayed negative (−0.03483 to −0.02186). None of the 28 external MAE comparisons reversed after adding inequalities. The four original reversals were specific to that sample.

Across **1,000 paired scaffold refits** with test resampling, L1 led in 637 draws on ExpansionRx and 962 draws externally. The external panel had 0 L2 wins and 38 unresolved draws. With predictions fixed, approximate simultaneous bands distinguished 4 of 28 model pairs externally and none on ExpansionRx. These two checks capture different sources of uncertainty.

Under a loss that penalizes underprediction three times as heavily as overprediction, L2 led for the fixed external predictions. These analyses describe ranking sensitivity across heterogeneous laboratory protocols.

[External data, attribution and reproduction](validation/README.md) · [Four loss functions](validation/tables/bounds.csv) · [Refit summaries](validation/tables/uncertainty.csv)

## Which compounds would be worth measuring again?

If about 10% of inequality reports could be resolved exactly, selecting compounds by their contribution to mean paired uncertainty would remove **54.7%** of that width on ExpansionRx and **46.9%** on ChEMBL. A simpler rule based on the range of predictions clipped to the assay interval came within one percentage point. These are simulated gains in interval width, not accuracy improvements.

If repeat measurements can still return inequalities, the priority changes. With a hypothetical twofold range improvement and equal costs, optimizing worst-case reduction removed at least 39.6% and 31.2% respectively under the assumed instrument model.

[View the follow-up design, comparisons and reproduction commands](followup/README.md)

## How it works

Suppose two models predict **6** and **9**, and the lab reports **less than 4.5**. For every possible clearance below that limit, the first prediction has exactly three units less absolute error. We can score the difference even though neither individual error is known. If the predictions were 1 and 3, the same report would leave the winner uncertain.

For a fixed pair of predictions, both errors use the **same** unknown measurement. On the scoring scale, the quantity of interest is

$$
d_i(y) = |a_i-y|-|b_i-y|.
$$

This function is monotone between the two predictions and constant beyond them. Evaluate it at the ends of the allowed interval, then average the lower and upper bounds separately. The result is sharp when the records impose no restrictions on one another. [Implementation](src/clearance_eval/analysis.py) · [Separate calculation using breakpoints](scripts/audit_clearance.py)

<details>
<summary><strong>Study design and model settings</strong></summary>

- **Population.** Of 7,618 raw records, 5,326 belong to training and 2,282 to testing. Ten unmatched records are excluded. Each assay uses only compounds with a report. The coverage table counts one contradictory less-than-zero training report per endpoint, excluded before fitting.
- **Features.** 217 RDKit descriptors per molecule. Human and mouse models are fitted separately.
- **Exact observations only.** LightGBM with squared or absolute loss, plus Extra Trees with 150 trees.
- **Including assay limits.** Threshold substitution, one-sided squared loss and three Gaussian Tobit objectives. Working scales are 0.5, 1 and 1.5 times the standard deviation of exact training responses.
- **Sensitivity.** Morgan fingerprints and Butina clustering, 2,000 cluster resamples, one-cluster omissions and a second log offset of 0.1. Training and scoring offsets are crossed separately.
- **Audit.** Two assays × two training scales × two scoring scales × 28 pairs give 224 comparisons. These are related analyses of the same split.

</details>

## Reproduce the study

Use Python 3.13.7, Git, curl and the OpenMP runtime required by LightGBM. The reference run used macOS on Apple silicon. Run from the repository root after cloning. The first analysis command downloads the public CSVs, verifies [their hashes](evidence/inputs.json) and calculates descriptors.

```bash
git clone https://github.com/Ankit-Dhattarwal/clearance-model-evaluation.git
cd clearance-model-evaluation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-study.txt -e .

python -m clearance_eval.snapshots expansion
python -m clearance_eval.study expansion
python -m clearance_eval.analysis expansion
python -m clearance_eval.sensitivity
python -m clearance_eval.figures
python scripts/audit_clearance.py
```

The audit checks recalculated contrasts against the archived S7 table with absolute tolerance 1e-12. Its final line should read `Verified 224 comparisons against S7.` Differences in numerical libraries or platforms can affect fitted models. See [reference versions](evidence/versions.json).

Downloads stay in `data/`. Regenerated predictions, tables and graphics go to `results/expansion/`. Both directories are excluded from Git.

## Explore the evidence

| Question | Supporting files |
|---|---|
| How common were inequality reports? | [S1 · Coverage](tables/S1_coverage.csv) · [Chart](evidence/coverage.png) |
| How accurate were predictions on exact measurements? | [S2 · Exact scores](tables/S2_exact.csv) |
| How far did predictions fall outside reported limits? | [S3 · Limit violations](tables/S3_limits.csv) |
| Which pairs changed order? | [S4 · Paired bounds](tables/S4_ranges.csv) |
| How sensitive were the results to chemical composition? | [S5 · Resampling](tables/S5_resampling.csv) · [S8 · Cluster thresholds](tables/S8_cluster_sensitivity.csv) |
| Did accuracy vary with similarity to training compounds? | [S6 · Similarity](tables/S6_similarity.csv) |
| Did the choice of scale matter? | [S7 · All 224 contrasts](tables/S7_crossed_scales.csv) |

In S4, filter to `design=official` for the original split and primary scale. In S7, select `fit=1` and `score=1` to recover the headline counts. The label `official` refers only to split membership. All models were fitted for this study.

## Limitations

**No reversal survived every single-cluster omission.** One cluster contained 496 of the 1,010 human test reports. Weighting clusters equally left the primary human comparison unresolved. Fitting and scoring with log₁₀(0.1 + clearance) eliminated all reversals in both assays.

The test labels were already public. These comparisons cannot reconstruct the original competition leaderboard or establish generalization to another drug discovery program. The analysis treats assay limits as hard bounds and does not quantify measurement error, prediction uncertainty after refitting or clinical efficacy.

## Data, credit and reuse

Expansion Therapeutics contributed the [source data released by OpenADMET](https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We linked the release tables, transformed assay measurements and generated new predictions, figures and aggregate statistics. Raw data are downloaded from the original host.

Related work includes [SparseChem](https://arxiv.org/abs/2203.04676), [Svensson et al. on censored regression](https://doi.org/10.1016/j.ailsci.2025.100128), [CensorADMET](https://github.com/eva-mitropoulou/censorADMET) and [Horowitz and Manski on incomplete data](https://doi.org/10.1016/j.jeconom.2005.02.007).

Ankit Dhattarwal initiated the project and selected the research direction. OpenAI Codex assisted with study design, implementation, execution, figures and drafting. Independent scientific review is pending.

The [MIT license](LICENSE) covers the original software. Dependencies retain their own licenses. Please cite the original dataset and identify the repository commit when referencing these results.
