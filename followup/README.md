# Simultaneous model comparisons and repeat measurement budgets

This is an exploratory extension. The two human panels were already examined. See [analysis order](PLAN.md) and [source licenses](../validation/README.md). Source code is MIT licensed. Derived tables retain CC BY-SA 3.0 as described there.

## Reproduction

First complete the original and validation pipelines, including the initial 100 paired bootstrap fits. From the repository root in the same environment, run

```bash
export PYTHONPATH=src
python followup/masking_audit.py
python followup/check.py
python followup/finite.py
python followup/refits.py
python followup/summarize.py
python followup/plot.py
```

Outputs are under results/followup except the masking audit in results/validation. The extended refits reuse the first 100 draws, check the first fit, and append 900 draws under the same seed sequence. The summary verifies the first 100 against the published validation tables. The ten feature-subsampling fits remain a separate sensitivity check.

## What was measured?

1. [Conditional bands](tables/bands.csv). We use common Gaussian multipliers across the 56 MAE endpoints in a panel. Group scores aggregate centered row contributions within a scaffold, with the finite-group correction G/(G−1) applied to variance. Critical values come from 10,000 maxima of absolute standardized sums. Each panel uses the 97.5th percentile to split a nominal family error of 5% across panels. External document grouping is a separate sensitivity using the 95th percentile. These approximate bands assume sufficiently many independent groups without dominant clusters. They condition on the fitted predictions.
2. [Training and joint refits](tables/summary.csv). Each training draw refits both models on the same resampled scaffolds. Joint draws also resample test scaffolds. Each range is summarized separately from the fixed-model bands. Wilson limits quantify Monte Carlo error of the fraction favoring L1. These are not confidence intervals for the true ordering. The 4,000 [rows](tables/refits.csv) share the same 1,000 paired fits across two panels and two evaluation modes.
3. [Exact repeat simulations](tables/allocation.csv). For a compound with feasible interval I, clip both predictions to I. Twice their absolute separation equals the range of possible paired absolute-error differences. The difference has slope of magnitude two between predictions and zero elsewhere. Averaging the widths across pairs gives the row's contribution, up to a common denominator. With independently feasible outcomes and equal costs, exact repeats remove all selected contributions. An exchange argument gives the largest-width rule. The simpler projected range also uses I and is a strong comparator. Random expectation is the fraction of eligible reports selected. Masked subsets use empirical quintile limits and reveal the selected original values. [Dropping and substitution](tables/masking_audit.csv) are post hoc comparisons.
4. [Finite range sensitivity](tables/limited.csv). A repeat is assumed to identify the original latent value exactly or to shrink its feasible tail. We divide the original lower reporting threshold by the stated factor or multiply the upper threshold by that factor before log transformation. The remaining width on the smaller tail is the worst case. Rank by the guaranteed decrease and compare at matched budget. The random column averages worst-case decreases over allocations. This thought experiment assumes unchanged material, no measurement error or other failures, and feasible range changes. It does not measure laboratory outcomes.

## Scope of the contribution

[Komiyama and Matsuda](https://arxiv.org/abs/2610.32488) and [Gao and Sun](https://doi.org/10.1016/j.jbi.2026.105136) already study sharp comparisons with incomplete outcomes. [Active testing](https://proceedings.mlr.press/v139/kossen21a.html) and [variance-based model selection](https://doi.org/10.1007/s10994-024-06603-1) already address evaluation under limited labeling budgets. [Gaussian multiplier methods](https://arxiv.org/abs/1212.6906) supply the statistical motivation. Our application asks which censored continuous assay reports carry paired MAE ambiguity, including when a repeat can still return a bound. We make no claim of first invention of partial identification or optimal selection for a different objective.
