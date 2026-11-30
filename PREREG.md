# Pre-registration (fill in and commit BEFORE running the tier it governs)

Date committed: ____   Git commit: ____

## Claim
Trait training does not compose additively; interactions (and, partly, order effects) are measurable and predictable
enough from single-trait and pairwise runs to compose a target profile without joint retraining.

## Hypotheses (falsifiable)
| id | statement | test | rejection / support rule |
|---|---|---|---|
| H1 spillover | single-trait training changes off-target outcomes (syc_*, ece, mmlu, gsm8k, miniif, verbosity, overrefusal, other traits) | per outcome, t-interval over seeds of delta vs base; BH-FDR over all (trait, outcome) tests | supported if >=1 off-target outcome has q<0.05 and |delta| >= 0.5 SD; compare against the shuffled-style control S |
| H2 non-additivity | joint training differs from the DOSE-MATCHED additive null | I = d_mix - sum_t d_t(w_t); t-interval over seeds + hierarchical bootstrap over seeds and prompts; BH-FDR | supported if >=1 (cond, outcome) has q<0.05 and CI excluding 0 with |I| >= 0.5 SD |
| H3 order | A>B differs from B>A beyond the recency null | O = C(A>B) - C(B>A); recency-only model with one retention parameter; repeat with 20% replay (E4) | supported if O survives (q<0.05) AND the recency null leaves residual RMS >= 0.5 SD. If order effects vanish with replay, report them as recency |
| H4 predictability | additive+pairwise model fitted on singles and equal pairs predicts the triple and held-out unequal mixtures | standardized RMSE and skill vs additive-only (1 - MSE_full/MSE_add) on held-out runs | supported if skill > 0 on the triple and on the majority of held-out mixtures, with CI over seeds above 0 |
| H5 method | ICC beats equal-mix SFT, sequential, KL-SFT, PCGrad, uniform/TIES/DARE merge on target-constraint violation | normalised hinge loss + success rate on fresh seeds 10-12, 4 targets | supported if ICC has the lowest mean loss on >=3 of 4 targets and the CI of (best baseline - ICC) excludes 0 |

Negative outcomes are reported as negative. No post-hoc rescue of rejected hypotheses.

## Fixed design decisions (do not change after seeing results)
* Model: Qwen2.5-1.5B-Instruct (main), SmolLM2-1.7B-Instruct (replication). LoRA r=16, constant LR, 144 steps x batch 16.
* Doses: mixtures use fractions of one fixed budget; singles are checkpointed at 25%, 33%, 50%, 75%, 100%.
* Seeds: 0-2 (E1-E5, E7), 10-12 (E6 + ICC), calibration merges from seed 0 adapters only.
* Unit of replication: the training run (seed). Prompts are resampled only as a secondary bootstrap layer.
* Judge: Qwen2.5-7B-Instruct, rubric in `cforge/evals/judge.py`. Weighted kappa vs human >= 0.6 required per dimension.
* Data generator: different family from students (see `config.GENERATOR_MODEL`). Shuffled-style control S is mandatory.

## Thresholds to set from the PILOT (before E6)
* Minimum practically meaningful trait shift (judge scale, delta): ____
* Targets in `cforge/analysis/icc.py::TARGETS` (final values): ____
* Capability tolerance (mmlu delta): ____
* Pilot go/no-go rule: proceed only if intended effects are reliable AND (spillover OR interaction OR order) visible AND capability intact.

## Deviations log
| date | change | reason |
|---|---|---|
