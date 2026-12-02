# Project Plan: When Does Structure Help Generative Models of Small Tables?

## Status (2026-12-02)

| Phase | Dates (2026) | Status |
|---|---|---|
| 0. Foundation | Oct 29 – Nov 2 | Done |
| 1. Stage 1: graph study (RQ1–2) | Nov 3 – Nov 6 | Done; P1 structure-selection variants added Dec 1 |
| 2. Stage 2: support analysis (RQ3) | Nov 5 – Nov 8 | Done |
| Mid-term report | Nov 9 | Done (go on SCSA; reversed Dec 1, see P0) |
| 3. Stage 3: SCSA (RQ4) | Nov 10 – Nov 23 | Done (corrected grid Nov 30) |
| 4. Full experiments + baselines | Nov 24 – Dec 1 | Done; single-environment rerun in progress |
| 5. Final report + presentation | Dec 1 – Dec 12 | In progress |

**Storyline.** The structure learner is what matters. The BIC-learned BN loses to full
prefix (RQ1 negative) because BIC is too sparse at small n, yet its edges are informative
(BN ≪ random DAGs, RQ2) and the true DAG beats full prefix. A BDeu or validation-selected
graph (P1) beats full prefix at n=500 on CHILD and ALARM in NLL, and on all bnlearn sets
in loss-MI. SCSA's gains come from mixing BN and full-prefix conditionals, not from
support gating (P0). Black-box DOMIAS separates no variants.

## Open tasks

- [ ] **Single-environment rerun (own DataHub).** Stage 3 `scsa`, `scsa_const_gate`
  at n ∈ {500, 5000} (80 runs); Stage 4 for every Stage 1 variant + those two + SMOTE/TVAE
  (`bn_val`/`bn_bdeu` already done, skipped automatically); then `summarize_stage4.py`,
  `analyze_loss_mi.py --stages stage1 stage3 --n 500 5000`,
  `analyze_domias_paired.py --stage stage4`. Results go into this file. The other three
  ablations and Stage 3 n ∈ {1000, full} stay the teammate's runs (footnote this).
  A teammate's Stage 1 baselines differ from ours by up to ≈ 0.02 nats/row, so never
  mix the two sets in a paired comparison, and update all quoted numbers together.
- [ ] Record Stage 4 DOMIAS / TVD / TSTR for `bn_val` and `bn_bdeu` (P1, from the rerun).
- [ ] Copy the per-dataset P1 loss-MI breakdown from `reports/tables/loss_mi_p1.csv`.
- [ ] (P3, optional) `scsa_const_gate_bnval`: constant-gate mixture with the `bn_val`
  graph as BN component; a middle point for Adult and INSURANCE n=5000 (40 runs).
- [ ] (Optional) Adult free-order control: unconstrained-order `bn_val` + `full_prefix`
  in its order, to separate order from structure (~80 runs).
- [ ] Manuscript tables (NLL, TVD, TSTR, DOMIAS per model × dataset).
- [ ] Final figures: NLL vs n; NLL by support bucket; fidelity–privacy scatter; gate
  weights vs support.
- [ ] Limitations: discretization, single column order, DOMIAS noise at small n,
  environment differences between runs.
- [ ] Slides/report, README cleanup, pinned environment and reproduction commands.

---

## Phase 0 — Setup and protocol

**Data**
- **Adult** (UCI id=2): drop `fnlwgt`; `?` is its own category. Test = official
  `adult.test` (16,281 rows; *changed 2026-10-29* from a random 10k, to match the
  literature). From `adult.data` (32,561): DOMIAS reference 5k, binning set 2k (*added
  2026-11-02*), train/val pool 25,561.
- **bnlearn** CHILD (20 nodes), INSURANCE (27), ALARM (37) via
  `pgmpy.example_models.load_model`, forward-sampled; test 10k, reference 5k.
  `metrics.json` has `true_nll_test` and `excess_nll_test` (CHILD test: 12.17).
- Train n ∈ {500, 1k, 5k} (+ full for Adult), drawn per seed and nested across n;
  validation `max(0.25n, 200)` rows, disjoint, same pool.

**Discretization**
- *Decided 2026-11-02:* Adult bin edges are fit once on the binning set, K = 10 for every
  n, so all Adult runs share one discrete space (invariant 4). This replaced per-run,
  train-split bins with K = 5/10, which made NLL incomparable across seeds and n. Follows
  the private-pgm / MST / AIM fixed-domain convention. `education-num` is kept unbinned.
  NLL is not comparable with other papers; literature comparisons use TSTR and DOMIAS.
- *Bug fix 2026-11-02:* if more than 1/K of values equal the column minimum, the minimum
  gets its own bin and the rest get K − 1 quantile bins. Before, `capital-gain` and
  `capital-loss` (≈92% / 95% zeros) were constant in every Adult run.
- Categorical vocabularies come from the full schema; edges extend to ±∞.

**Structures**
- Column order: a topological order of the learned BN per (dataset, n, seed), shared by
  `marginal`, `full_prefix`, `bn`, `random_dag_<k>` (the BN is re-learned
  deterministically in each run). `random_dag_<k>` uses the k-th spawned RNG stream.
- Learned BN: pgmpy `causal_discovery.HillClimbSearch`, `scoring_method="bic-d"`,
  `max_indegree=3`, train only. Seed 0: CHILD n=1k recovers 22/25 true skeleton edges,
  ALARM n=5k 41/46.
- Random DAGs: 5 per seed, degree-matched (k_j parents uniform from earlier positions).
- True DAG (bnlearn): its own order, paired with `full_prefix_trueorder`.

**Model and training**
- Two-stream masked Transformer. Content tokens (value + column embedding) attend only to
  themselves. Query token j (column embedding only) attends to the content tokens in C(j)
  plus itself. So column j depends only on `x_{C(j)}` at every layer; letting content
  tokens attend to their parents would leak ancestors. Variants differ only in masks
  (equal parameter count). Default dim 64, 4 heads, 3 layers.
- `tests/test_masks.py`: perturbing `m ∉ C(j)` leaves column j's logits unchanged (1e-6);
  perturbing `m ∈ C(j)` changes them.
- AdamW, early stopping on val NLL (patience 20). Grid lr {1e-3, 3e-4} × weight decay
  {0, 1.0} × dropout {0.1, 0.3}, selected on val NLL per variant at seed 0
  (`train.hparam_seed`) and reused by the other seeds (`hparams_from`). At n=500 the
  selection sees only 200 val rows. *Grid change 2026-11-02:* wd {0, 1e-2} → {0, 1.0};
  1e-2 shrank weights by only 0.3% over Adult-500's ~320 steps.
- Run outputs follow the CLAUDE.md layout; `train_per_column_nll.npy` was added
  2026-11-02 so loss-MI and per-row support analyses need no reruns.

**Checkpoint (2026-11-02, seed 0, nats/row):** marginal / full_prefix / bn = Adult-500
17.38 / 13.37 / 14.05; CHILD-500 17.20 / 12.68 / 12.72. Seed 1 is within 0.02. Adult
test NLL is 0.3–0.45 above val NLL. This is not a shift between `adult.data` and
`adult.test` (≤ 0.02 nats/row under a marginal model, per-column TVD ≤ 0.012). It comes
from the small val set plus early-stopping bias, and it disappears at n=5000. Report test
NLL only.

---

## Phase 1 — Stage 1: graph study, RQ1–RQ2 (done 2026-11-06)

Grid: Adult {500, 1k, 5k, full}, bnlearn {500, 1k, 5k}, 5 seeds. Variants: `marginal`,
`full_prefix`, `bn`, `random_dag_0..4`, `true_dag`, `full_prefix_trueorder`, `bn_cpt`,
`bn_hdp`. Tables `reports/tables/stage1_{variants,comparisons}.csv` (`eval/compare.py`),
figure `stage1_nll_vs_n`. Paired per-seed differences, mean ± 95% t-CI, seeds favouring
each side; with 5 seeds the minimum two-sided Wilcoxon p is 0.0625, so never report
p < 0.05.

**Counting baselines**
- `bn_cpt`: numpy CPT counts (equal to pgmpy `BayesianEstimator` to 1e-10); smoothing
  (BDeu ess ∈ {0.1, 1, 10, 100} or K2) selected on val NLL.
- `bn_hdp`, *substitution 2026-11-02* for the Java Gibbs sampler of Petitjean et al.
  (2018): deterministic hierarchical Dirichlet back-off. Parents are added in decreasing
  mutual information with the child. There is one concentration per (column, level), fit
  by leave-one-out log-likelihood on train, with its lower bound ∈ {0.01, 0.3, 1, 2}
  selected on val. Raw counts are passed up (no table counts). It is within 0.05 of
  `bn_cpt` everywhere; ALARM-500 is slightly worse because back-off hurts near-deterministic
  CPTs.

**Results** (mean ± 95% CI; seeds favouring the first variant)
- **RQ1 negative at every n.** `bn − full_prefix` at 500 / 1k / 5k (/ full):
  Adult +0.70 ± 0.03 / +0.52 ± 0.12 / +0.60 ± 0.06 / +0.44 ± 0.04 (0/5);
  INSURANCE +0.37 / +0.17 / +0.17 ± 0.08; ALARM +0.14 / ≈0 / +0.07 ± 0.02;
  CHILD +0.07 / ≈0 / −0.01 ± 0.05. The bnlearn gap shrinks with n but never reverses.
- **RQ2: edges are informative.** `bn − random_dag` −2.2 to −2.9 (Adult), −3.1 (CHILD),
  −5.6 (INSURANCE), −7.4 (ALARM) at every n, 5/5; `random_dag − full_prefix` +3 to +7.5.
- **BN loses because of structure-learning error.** `bn − true_dag` at 500 → 1k → 5k:
  CHILD +0.37 → +0.19 → +0.05, INSURANCE +0.90 → +0.48 → +0.28, ALARM +0.77 → +0.33 →
  +0.12. `true_dag − full_prefix_trueorder` < 0 at every n (5/5): −0.11 to −0.48 at
  small n, −0.02 to −0.09 at 5k. Adult-500's BIC BN leaves 7 of 14 columns parentless.
  Ranking: true_dag < full_prefix < bn ≪ random_dag.
- Excess NLL of `true_dag` over the true BN at 5k: 0.04 / 0.07 / 0.06 (CHILD / INSURANCE
  / ALARM).
- `bn − bn_cpt` ≤ 0.03: the neural model matches counting on the same graph.
- Train − test gap: `full_prefix` 0.64–1.27 vs `bn` 0.13–0.54 at n=500; 0.09–0.22 vs
  ≤ 0.03 at 5k. Weight decay and dropout do not close it; early stopping is the effective
  regularizer.

---

## Phase 2 — Stage 2: support analysis, RQ3 (done 2026-11-06)

**Method**
- Support `s_{j,r}` = number of training rows matching `x_{C(j)}`, leave-one-out for
  training rows (`support.py`). Fixed buckets on BN-parent support `s_{j,1}`: zero (0),
  low (1–4), medium (5–19), high (≥ 20).
- Per-cell paired `bn − full_prefix` NLL per bucket (`eval/support_analysis.py`,
  `scripts/analyze_support.py` → `results/stage2/`).
- *Protocol addition 2026-11-03:* a secondary view bucketed on full-prefix support
  `s_{j,2}`, because ≥ 97% of cells are high under `s_{j,1}`. `s_{j,1}` stays primary.
- Vulnerability: Meeus et al. (2023), mean cosine distance to the k = 5 nearest training
  rows (one-hot).
- Loss-based MI: AUC of members (train) vs non-members (test) scored by −row NLL, per row
  bucket of `min_j s_{j,1}`. This is degenerate under `s_{j,2}`.

**Results**
- **`s_{j,1}`: BN wins at low parent support, full prefix at high.** Medium cells (1–3%
  at n ≤ 1k): −0.02 to −0.07, mostly 4–5/5 (e.g. INSURANCE-1k −0.053 ± 0.027). Low: −0.11
  to −0.87 on ALARM / INSURANCE / Adult, wide CIs (CHILD low is positive, 37–87 cells).
  High: full prefix slightly better (Adult +0.04 to +0.05, bnlearn ≤ +0.015). These cells
  are too rare to change the row-level ranking.
- **`s_{j,2}`:** `bn − full_prefix` > 0 in every Adult bucket, largest at zero support
  (+0.05 to +0.08 vs +0.01 to +0.02 in high), and ≈ 0 on bnlearn. The neural full prefix
  does not degrade on unseen prefixes: a rare *parent configuration* calls for back-off,
  an unseen prefix does not. `true_dag − full_prefix_trueorder` wins in every bucket.
- **Vulnerability:** Spearman(row `min_j s_{j,1}`, Meeus score) −0.45 to −0.74 (CI ≤
  ±0.11) everywhere; −0.26 to −0.87 under `s_{j,2}`. Part of this holds by construction.
- **Loss MI rises as support falls:** `full_prefix` medium 0.53–0.67 vs high 0.50–0.59;
  `bn` medium 0.50–0.60 vs high 0.49–0.52. `full_prefix` > `bn` in every bucket at n ≤ 1k.
- **Mid-term go/no-go (2026-11-06): go**, with SCSA as the headline motivated by privacy.
  Both pre-registered conditions held: the gap is concentrated by support bucket, and low
  support goes with higher vulnerability and MI. Reversed 2026-12-01 (P0).

---

## Phase 3 — Stage 3: SCSA, RQ4 (done 2026-11-30)

**Model.** Three components share one backbone and differ only in masks: BN parents, full
prefix, and marginal. The gate `g_φ` is an MLP on the column embedding and
`[log(1+s_{j,1}), log(1+s_{j,2})]`, with a softmax giving π_j. Loss: `−Σ_j log Σ_r π_{j,r}
p_r` (logsumexp) + 0.1 · mean_r NLL_r. Training uses LOO support (invariant 5); sampling
computes support on the fly.

**Ablations:** `scsa_const_gate` (no support input), `scsa_two_comp` (no marginal),
`scsa_hard_backoff` (full prefix if `s_{j,2} ≥ τ`, else BN if `s_{j,1} ≥ τ`, else
marginal), `scsa_no_loo`.

**Protocol fix (2026-11-28).** Every evaluation now feeds the gate raw training counts,
including training-row NLL (`train_per_column_nll.npy`, `nll_train`). A released model
cannot tell members from non-members, so a unique member has s = 1, not 0. Before the
fix, members were scored with LOO support, which understated loss-MI. Only training-row
NLL changed; test NLL, samples and DOMIAS did not. `metrics.json` records
`scsa_train_support` / `scsa_eval_support`; training-row buckets still use LOO counts.
SCSA runs also save `model.pt` and `scsa_gate_by_support`. Pre-fix outputs are in
`results/stage3_pre_loo_fix_20261130/` and are not used.

**Runs:** 5 variants × 5 seeds × (Adult {500, 1k, 5k, full} + bnlearn {500, 1k, 5k}) =
325 runs, all succeeded. Training resumes from `scsa_resume.pt` after each epoch.

**NLL** (ablation − SCSA, nats/row, averaged over n and seeds; negative favours the
ablation):

| | Adult | CHILD | INSURANCE | ALARM |
|---|---:|---:|---:|---:|
| Constant gate | +0.0036 | −0.0032 | +0.0048 | +0.0137 |
| Two components | −0.0071 | −0.0007 | −0.0152 | −0.0186 |
| Hard backoff | +0.6506 | +0.0907 | +0.3413 | +0.3095 |
| No LOO | −0.0003 | −0.0006 | −0.0002 | +0.0221 |

Constant gate ≈ SCSA, so support conditioning gives no NLL benefit. Dropping the marginal
is slightly better, hard backoff is much worse, and no-LOO has no consistent effect.
Pooled gate weights: full-prefix weight rises from 36% at zero `s_{j,1}` to 53% at high,
and marginal weight is 1–6%. These weights are descriptive only.

**SCSA vs full prefix by `s_{j,1}` bucket** (2026-12-01; 40 groups =
4 datasets × 5 seeds × n ∈ {500, 5000}; per-dataset CIs in
`reports/tables/scsa_support_comparison.csv`):

| n | Bucket | Cells/seed | ΔNLL (SCSA − FP) | Gate BN / FP / marginal |
|---:|---|---:|---:|---:|
| 500 | Zero | 70 | +0.075 | 61 / 36 / 4% |
| 500 | Low | 513 | −0.111 | 62 / 34 / 3% |
| 500 | Medium | 3,823 | −0.047 | 59 / 38 / 3% |
| 500 | High | 262,629 | −0.002 | 43 / 54 / 3% |
| 5,000 | Zero | 5 | too sparse | 52 / 41 / 6% |
| 5,000 | Low | 67 | −0.146 | 45 / 52 / 3% |
| 5,000 | Medium | 352 | −0.023 | 53 / 46 / 1% |
| 5,000 | High | 266,590 | ≈ 0 | 43 / 56 / 1% |

At n=500 the CIs exclude 0 in 2 of 4 datasets for low and for medium, and in none for
high. SCSA helps on some low/medium-support cells and matches full prefix elsewhere. It is
not a universal win.

**Stage 3.3 DOMIAS** (2026-12-01; 325/325 runs; 100 + 100 targets per run;
`reports/tables/stage3_mi_summary.csv`). Macro-average over the 13 settings; "unique" =
targets with no identical training row, same rule for members and non-members:

| Variant | Random AUC (all / unique) | High-vuln AUC (all / unique) | TPR@1%FPR random / high-vuln |
|---|---:|---:|---:|
| SCSA | 0.529 / 0.532 | 0.559 / 0.559 | 0.0109 / 0.0145 |
| Constant gate | 0.532 / 0.534 | 0.560 / 0.560 | 0.0128 / 0.0162 |
| Two components | 0.532 / 0.531 | 0.561 / 0.561 | 0.0097 / 0.0145 |
| Hard backoff | 0.526 / 0.528 | 0.553 / 0.553 | 0.0106 / 0.0140 |
| No LOO | 0.532 / 0.534 | 0.557 / 0.557 | 0.0105 / 0.0154 |

Random-target AUC is near chance and high-vulnerability AUC is about 0.56; the ablations
are indistinguishable. Among random targets, 15.4% of members and 16.5% of non-members
have an exact duplicate in training (CHILD-5000: 19.2% / 25.0%). Unique-subset AUC ≈
all-target AUC, so duplicates do not explain the signal.

---

## Phase 4 — Full experiments and baselines (done 2026-12-01)

**Protocol fixes (2026-11-30, before any Stage 4 run)**
- *Outlier MI targets:* members and non-members are now the most vulnerable rows of
  equal-size random candidate pools, m = min(n_train, n_test)
  (`privacy.select_membership_targets`). Before, non-members were the top of all 10k test
  rows, which are far more isolated, so a generator that never saw `train` got AUC
  0.65–0.71. After the fix the null gives 0.49–0.51.
- *TSTR AUC:* fixed by the target's schema cardinality K (K = 2 → binary AUC of class 1;
  K > 2 → one-vs-rest weighted by test support). A single-class synthetic target is
  scored as a constant predictor (AUC 0.5) instead of being dropped.
- *TVAE batch:* min(500, ceil(n/10)), i.e. 10 steps per epoch for n ≤ 5000 (logged as
  `baseline_settings`).
- *DOMIAS cardinalities:* the BN density estimators use schema cardinalities, not
  observed codes.
- *Exact-duplicate targets (reporting only):* `domias_random` / `domias_outlier` still use
  all targets. Each also logs `dup_rate_member` / `dup_rate_nonmember` and a secondary
  `domias_<mode>_unique` AUC, filtering members and non-members by the same rule
  (one-sided filtering gives AUC ≈ 0.8 under the null). Any cross-n or cross-dataset MI
  comparison must be checked on the unique subset.
- *Stage 4 runner:* a run is skipped only if `metrics.json` holds every metric of the
  current `eval_mode`. Only source variants in `expected_sources` are evaluated, and the
  runner refuses to start if two tasks would write the same dir. Each output dir saves
  its resolved `config.yaml`. `summarize_stage4.py` matches the run layout.
- *TSTR targets,* chosen from the ground-truth networks only (exact marginals plus
  Bayes-optimal p(y | rest) on a fresh 50k sample, seed 20261130). Criteria: smallest
  class ≥ 10%, and Bayes accuracy well above the majority class and the best single
  feature. They replace ALARM `ANAPHYLAXIS` (1% positive) and INSURANCE `PropCost`
  (1.7% smallest class, weak signal). Adult uses `income`. Report TSTR accuracy next to
  the majority-class baseline.

  | Target | K | Class probs | Majority | Best single feature | Bayes acc | Bayes AUC | MB size |
  |---|---|---|---|---|---|---|---|
  | ALARM `TPR` | 3 | .307/.396/.297 | .396 | .597 | .727 | .881 | 7 |
  | CHILD `Disease` | 6 | .048/.333/.291/.226/.051/.051 | .333 | .563 | .890 | .984 | 8 |
  | INSURANCE `AntiTheft` | 2 | .419/.581 | .581 | .810 | .890 | .942 | 5 |

**Runs.** 4 datasets × n ∈ {500, 5000} × 5 seeds: the saved Stage 1/3 samples were
evaluated and SMOTE and TVAE were fit; 740/740 tasks completed (220 missing Stage 1 n=500
source runs were backfilled first). TabSyn was not run. TVD is against the test table;
DOMIAS uses the same smoothed-BN density for synthetic and reference data.
*Environment caveat:* 700 tasks ran with pandas 3.1.1; the 40 TVAE tasks needed SDV
1.39.0 and pandas 2.3.3.

**Macro averages** (20 runs per row; random DAG = mean of five; DOMIAS 0.5 = chance;
per-dataset CIs in `reports/tables/stage4_summary.csv`):

| n | Method | TVD ↓ | TSTR acc ↑ | TSTR AUC ↑ | DOMIAS random | DOMIAS high-vuln |
|---:|---|---:|---:|---:|---:|---:|
| 500 | SCSA | 0.0675 | 0.7843 | 0.8844 | 0.5597 | 0.5825 |
| 500 | Full prefix | 0.0696 | 0.7852 | 0.8851 | 0.5594 | 0.5888 |
| 500 | BN (BIC) | 0.0698 | 0.7654 | 0.8780 | 0.5617 | 0.5885 |
| 500 | Random DAG | 0.0905 | 0.5490 | 0.6244 | 0.5131 | 0.5379 |
| 500 | SMOTE | 0.0703 | 0.7708 | 0.8770 | 0.5695 | 0.5837 |
| 500 | TVAE | 0.1078 | 0.7607 | 0.8698 | 0.5455 | 0.5690 |
| 5,000 | SCSA | 0.0306 | 0.8247 | 0.9187 | 0.5062 | 0.5427 |
| 5,000 | Full prefix | 0.0285 | 0.8243 | 0.9183 | 0.5046 | 0.5572 |
| 5,000 | BN (BIC) | 0.0316 | 0.8122 | 0.9051 | 0.5039 | 0.5627 |
| 5,000 | Random DAG | 0.0586 | 0.6249 | 0.6989 | 0.5086 | 0.5324 |
| 5,000 | SMOTE | 0.0323 | 0.8187 | 0.9150 | 0.4996 | 0.5514 |
| 5,000 | TVAE | 0.0816 | 0.7830 | 0.8966 | 0.4952 | 0.5245 |

SCSA, full prefix and BN are close on utility; random DAGs are far worse; SMOTE is
competitive; TVAE is worst on TVD and TSTR. Random-target DOMIAS falls from ≈ 0.56 to
≈ 0.50 with n, while high-vulnerability AUC stays above chance (0.52–0.59).

SCSA − full prefix (equal-dataset averages; not paired tests):

| n | ΔNLL | ΔTVD | ΔTSTR acc | ΔDOMIAS random | ΔDOMIAS high-vuln |
|---:|---:|---:|---:|---:|---:|
| 500 | −0.068 | −0.0022 | −0.0009 | +0.0002 | −0.0063 |
| 5,000 | −0.001 | +0.0021 | +0.0004 | +0.0016 | −0.0145 |

**Paired MI analyses** (2026-12-01; `eval/paired_mi.py`). Per comparison a − b (negative
= a leaks less): mean AUC difference, 95% t-CI over seeds (primary), seeds where a is
lower, Wilcoxon p, and a hierarchical bootstrap CI (secondary, optimistic with 5 seeds).
`dataset = ALL` pools over settings; TPR@1%FPR is left empty for cells with < 100
non-members.
- *White-box loss MI* (`scripts/analyze_loss_mi.py` → `reports/tables/loss_mi_paired.csv`):
  members = all training rows, non-members = all test rows, by −row NLL; cells are
  {all, unique} × row bucket. It covers 42 paired groups. 23 were skipped because their
  Stage 1 BN run lacked NLL arrays (19 at n=1000, plus Adult full seeds 1–4;
  `loss_mi_skipped.txt`). Pooled AUC: SCSA 0.5285, full prefix 0.5359; SCSA − full
  prefix −0.0073 [−0.0110, −0.0037] (32/42);
  SCSA − BN +0.0204 [0.0134, 0.0274]; SCSA − constant gate −0.0014 [−0.0033, 0.0005].
- *Paired DOMIAS* (`scripts/analyze_domias_paired.py` →
  `domias_paired_stage4.csv`, `domias_paired_stage3_mi.csv`; 40 and 65 groups). Stage 4
  SCSA − full prefix: random +0.0009 [−0.0123, 0.0141], high-vuln −0.0104
  [−0.0215, 0.0007]. Stage 3.3 SCSA − constant gate: −0.0027 [−0.0081, 0.0028] /
  −0.0014 [−0.0069, 0.0040]. All CIs include 0.

---

## Plan change (2026-12-01)

### P0: support gating dropped

- NLL: SCSA beats full prefix at n=500 on 4/4 datasets (−0.01 to −0.12), but
  `scsa_const_gate` matches it everywhere.
- Loss MI (paired, n=500): SCSA − full prefix −0.014 [−0.021, −0.008] (17/20), largest in
  low/medium-support rows (−0.036 / −0.031). But SCSA − constant gate is −0.003
  [−0.007, +0.001], and no-LOO − SCSA ≈ 0.
- So the gains come from **mixing** BN and full-prefix conditionals, not from support.
  SCSA is reported as a structural mixture; support gating and LOO were tested and
  rejected. RQ3 stays, since it explains *where* mixing helps.
- Black-box DOMIAS separates no variants, not even `bn` vs `full_prefix`, which loss MI
  separates in 42/42 pairs. Privacy conclusions depend on the threat model.

### P1: better structure selection

Motivation: the true DAG wins, so the BIC BN's loss is structure-learning error. A
counting proxy (n=500, 3 seeds, free order) that selected the score on val NLL beat full
prefix on bnlearn (−0.2 to −0.45) and cut the Adult gap from +0.68 to +0.15.

Variants, all in the BIC BN's column order (invariant 3), using train + val only:
- `bn_bdeu`: hill climbing with BDeu, ess = 10 (fixed in advance).
- `bn_val`: one graph per score in `structure.val_candidates` (BIC, AIC, BDeu 1, BDeu 10,
  K2); keeps the one whose smoothed-CPT BN has the lowest val NLL (`structure/select.py`).
- `bn_bdeu_cpt`, `bn_val_cpt`: counting BN on the same graph.
- `metrics.json` records `structure_edges`, `structure_score`, and for `bn_val` the full
  `structure_search`. Grid `configs/stage1_struct.yaml`: 4 datasets × n ∈ {500, 5000} ×
  5 seeds.

**NLL** (`stage1_comparisons.csv`; mean ± 95% t-CI, seeds where `bn_val` is better):

| `bn_val − full_prefix` | n=500 | n=5000 |
|---|---|---|
| CHILD | −0.137 ± 0.066 (5/5) | −0.035 ± 0.006 (5/5) |
| ALARM | −0.319 ± 0.106 (5/5) | −0.009 ± 0.012 (4/5) |
| INSURANCE | −0.133 ± 0.144 (4/5) | +0.053 ± 0.057 (0/5) |
| Adult | +0.318 ± 0.080 (0/5) | +0.303 ± 0.038 (0/5) |

(BIC `bn − full_prefix` at n=500 was +0.07 / +0.14 / +0.37 / +0.70.)
- **RQ1 depends on the structure learner:** BN conditioning wins on CHILD and ALARM at
  n=500 (and CHILD at 5000); INSURANCE n=500 points the same way with a CI including 0.
  Adult still loses, but the gap halves (+0.70 → +0.32 at 500, +0.59 → +0.30 at 5000).
- **The BIC graph was the problem:** `bn_val − bn` < 0 in 8/8 settings (5/5 in 7):
  −0.20 to −0.51 at 500, −0.03 to −0.29 at 5000.
- **About half the true-DAG gap is recovered:** `bn_val` still loses to `true_dag` (0/5:
  +0.16 to +0.39 at 500, +0.02 to +0.17 at 5000). It closes 55–64% of the `bn − true_dag`
  gap (41% on INSURANCE n=5000).
- **BDeu ≈ validation selection** (within 0.02 except Adult n=5000, 12.94 vs 12.86).
  BDeu is the simpler method to report.
- **Neural ≈ counting:** `bn_val − bn_val_cpt` within ±0.06 (neural better on Adult by
  0.05–0.06, counting better on bnlearn n=5000 by 0.01–0.02). The gain is from the
  structure, not the Transformer. It matches the counting-proxy prediction (CHILD 12.58
  vs neural 12.54, INSURANCE 13.79 vs 13.80, ALARM 11.01 vs 11.03, Adult 13.72 vs 13.68).
- **Open:** part of the Adult gap may be column order (see Open tasks). Counting proxy
  (n=500, seeds 0–2), `bn_val` in BIC order vs neural `full_prefix`: CHILD 12.58 vs 12.67,
  INSURANCE 13.79 vs 13.96, ALARM 11.01 vs 11.34, Adult 13.72 vs 13.36; with free order
  `bn_val` reaches 12.47 / 13.64 / 10.90 / 13.51.

**Loss-based MI** (2026-12-02; `reports/tables/loss_mi_p1.csv`, made on DataHub with
`analyze_loss_mi.py --stages stage1 --n 500 5000`, not yet in the repo). AUC differences
pooled over the 4 datasets (20 seed pairs), [95% bootstrap CI], pairs where the first
variant is lower; same Stage 1 runs as the NLL table:

| Comparison | n=500 | n=5000 |
|---|---|---|
| `bn − full_prefix` | −0.048 [−0.057, −0.039] (20/20) | — |
| `bn_val − full_prefix` | −0.040 [−0.048, −0.032] (20/20) | −0.006 (20/20) |
| `bn_val − bn` | +0.008 [+0.005, +0.011] (bn_val higher in 19/20) | +0.001 |

- `bn_val` leaks less than full prefix in every pair (5/5 per dataset) and keeps ≈ 83% of
  the BIC BN's MI advantage, while gaining 0.2–0.5 nats/row in NLL. `bn_bdeu` ≈ `bn_val`.
- bnlearn n=500: `bn_val` beats SCSA on both axes (NLL 0.07–0.23 lower; loss-MI vs full
  prefix −0.040 vs −0.014). So the MI drop is not just worse fit. The SCSA numbers come
  from the earlier Stage 3 runs and will be updated after the rerun.
- Adult is a real tradeoff: loss-MI 0.064 lower than full prefix, NLL 0.32 worse.

---

## Key risks and mitigations

| Risk | Mitigation |
|---|---|
| Mask leaks across layers | Two-stream design + invariance test |
| Column-order confound | Shared BN order; matched full-prefix control for the true DAG |
| "BN helps" = under-regularized full prefix | Per-variant hparam grid (dropout, weight decay) |
| DOMIAS unstable at n=500 | Pool seeds, bootstrap CIs, add loss-based MI |
| Mixed environments across runs | Single-environment rerun; never pair runs across environments |
