# Project Plan: When Does Structure Help Generative Models of Small Tables?

## Status (2026-12-05)

| Phase | Dates (2026) | Status |
|---|---|---|
| 0. Foundation | Oct 29 – Nov 2 | Done |
| 1. Stage 1: graph study (RQ1–2) | Nov 3 – Nov 6 | Done; P1 structure-selection variants added Dec 1 |
| 2. Stage 2: support analysis (RQ3) | Nov 5 – Nov 8 | Done |
| Mid-term report | Nov 9 | Done (go on SCSA; reversed Dec 1, see P0) |
| 3. Stage 3: SCSA (RQ4) | Nov 10 – Nov 23 | Done (corrected grid Nov 30) |
| 4. Full experiments + baselines | Nov 24 – Dec 1 | Done; single-environment rerun done Dec 2 |
| 5. Final report + presentation | Dec 1 – Dec 12 | In progress |
| P4. Structure stacking (method) | Dec 2 – Dec 5 | Done Dec 2: C1–C4 all hold (results under P4); n=1000 extension done Dec 5 (exploratory); phase 2 open |

**Storyline.** The structure learner is what matters. The BIC-learned BN loses to full
prefix (RQ1 negative) because BIC is too sparse at small n, yet its edges are informative
(BN ≪ random DAGs, RQ2) and the true DAG beats full prefix. A BDeu or validation-selected
graph (P1) beats full prefix at n=500 on CHILD and ALARM in NLL, and leaks less under
white-box loss MI on every dataset, at no utility cost. SCSA's gains come from mixing BN and
full-prefix conditionals, not from support gating (P0). The pre-registered black-box attack
(DOMIAS with a BN density) separates almost nothing and even ranks the P1 graphs slightly
leakier. But it fails a positive control (it cannot detect SMOTE), and two structure-free
black-box attacks (product-kernel DOMIAS, DCR) agree with white-box loss MI: BN-family
generators, including `bn_val`, leak less than full prefix (P2-A). Support-targeted
back-off adds only a small further privacy gain at an NLL cost (P2-B). The method (P4):
per-column stacking of separately trained `bn_val` and full-prefix models, with weights
fit on validation rows, beats full prefix, `bn_val`, `val_pick` and a parameter-matched
two-model ensemble on NLL (pre-registered C1–C3), cuts excess NLL over the true BN by
22–39%, and leaks less than full prefix and the ensemble under loss MI and both
structure-free attacks (C4), with utility unchanged. An exploratory n=1000 point shows the
NLL and privacy gains shrink smoothly, roughly ∝ 1/n. On bnlearn they still come from
structure rather than ensembling at n=1000; on Adult they do not.

## Open tasks

- [x] Single-environment rerun (2026-12-02): Stage 3 `scsa`, `scsa_const_gate` at
  n ∈ {500, 5000}; Stage 4 for all Stage 1 variants + those two + SMOTE/TVAE (700 runs);
  `summarize_stage4.py`, `analyze_loss_mi.py`, `analyze_domias_paired.py`.
- [x] Stage 4 DOMIAS / TVD / TSTR and per-dataset loss MI for `bn_val` / `bn_bdeu` (P1).
- [ ] Record the package versions (pandas, SDV, torch) of the rerun environment.
- [x] P2-A: rescore saved samples with `domias_kde` and `dcr` (results under P2).
- [x] P2-B: support back-off sweep on the `bn_val` graph (results under P2).
- [ ] P2 frontier figure (ΔNLL vs structure-free MI AUC; see P2-B "Use in the report").
- [ ] Make outlier-target selection platform-independent (vulnerability in exact
  integer/float64 arithmetic). This changes Stage 4 targets, so only rerun if time allows.
- [x] (P3) `scsa_const_gate_bnval`: constant-gate mixture with the `bn_val` graph as BN
  component (40 runs + Stage 4 + structure-free attacks, 2026-12-02; results under P3).
  It does not clear the bar set before its results (beat `val_pick`).
- [x] P4 runs: `configs/stage5.yaml` (240 component runs), then `scripts/run_stack.py`
  (240 stacks; 2026-12-02, DataHub).
- [x] P4 evaluation: paired NLL / loss MI for the stage 5 variants, Stage 4 metrics and
  the structure-free attacks on the stacked samples; C1–C4 all hold (results under P4).
- [x] P4 figures: `stage5_nll_vs_n` (`stack`, `bn_val`, `full_prefix`,
  `ens_full_prefix`) and `stage5_gain_vs_full_prefix` (paired Δ NLL vs full prefix), both
  from `make_figures.py --stage stage5`.
- [x] P4 n=1000 extension (exploratory, added 2026-12-02 after the P4 results): stage 5
  components + stacks, Stage 4, loss MI and P2-A attacks at n=1000 (120 component runs,
  120 stacks). Done 2026-12-05; results under "P4: n=1000 extension".
- [ ] P4 phase 2 (only if C1–C3 hold): free column order, denser candidate graphs for
  Adult, n = 200.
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

**Runs.** 4 datasets × n ∈ {500, 5000} × 5 seeds: the saved Stage 1/3 samples are
evaluated, and SMOTE and TVAE are fit. TabSyn was not run. TVD is against the test table;
DOMIAS uses the same smoothed-BN density for synthetic and reference data. The tables
below come from the 2026-12-02 rerun (700 runs plus the `bn_val` / `bn_bdeu` runs).

**Macro averages** (mean over 4 datasets × 5 seeds; random DAG = mean of five; DOMIAS
0.5 = chance; per-dataset CIs in `reports/tables/stage4_summary.csv`):

| n | Method | Test NLL | TVD ↓ | TSTR acc ↑ | TSTR AUC ↑ | DOMIAS random | DOMIAS high-vuln |
|---:|---|---:|---:|---:|---:|---:|---:|
| 500 | Full prefix | 12.830 | 0.0693 | 0.7835 | 0.8867 | 0.5579 | 0.5827 |
| 500 | BN (BIC) | 13.151 | 0.0696 | 0.7679 | 0.8777 | 0.5529 | 0.5887 |
| 500 | `bn_bdeu` | 12.771 | 0.0694 | 0.7795 | 0.8828 | 0.5720 | 0.5992 |
| 500 | `bn_val` | 12.763 | 0.0693 | 0.7810 | 0.8819 | 0.5630 | 0.5951 |
| 500 | SCSA | 12.769 | 0.0700 | 0.7856 | 0.8842 | 0.5585 | 0.5799 |
| 500 | Constant gate | 12.771 | 0.0706 | 0.7837 | 0.8837 | 0.5631 | 0.5840 |
| 500 | Random DAG | 17.764 | 0.0906 | 0.5436 | 0.6189 | 0.5120 | 0.5358 |
| 500 | SMOTE | — | 0.0703 | 0.7708 | 0.8770 | 0.5646 | 0.5831 |
| 500 | TVAE | — | 0.1095 | 0.7576 | 0.8670 | 0.5536 | 0.5587 |
| 5,000 | Full prefix | 12.135 | 0.0284 | 0.8248 | 0.9184 | 0.4971 | 0.5427 |
| 5,000 | BN (BIC) | 12.340 | 0.0333 | 0.8123 | 0.9047 | 0.5013 | 0.5582 |
| 5,000 | `bn_bdeu` | 12.236 | 0.0322 | 0.8216 | 0.9129 | 0.4962 | 0.5647 |
| 5,000 | `bn_val` | 12.213 | 0.0312 | 0.8224 | 0.9141 | 0.4923 | 0.5623 |
| 5,000 | SCSA | 12.138 | 0.0312 | 0.8257 | 0.9191 | 0.4991 | 0.5502 |
| 5,000 | Constant gate | 12.134 | 0.0275 | 0.8243 | 0.9190 | 0.5026 | 0.5378 |
| 5,000 | Random DAG | 17.030 | 0.0585 | 0.6160 | 0.6963 | 0.5076 | 0.5302 |
| 5,000 | SMOTE | — | 0.0323 | 0.8187 | 0.9150 | 0.4988 | 0.5419 |
| 5,000 | TVAE | — | 0.0834 | 0.7797 | 0.8945 | 0.4900 | 0.5249 |

(Test NLL averages datasets with different scales: use it only to compare rows.)
Full prefix, SCSA, the constant gate and the P1 graphs are close on utility. `bn_val` and
`bn_bdeu` recover most of the BIC BN's TSTR deficit (500: 0.781 vs 0.768, full prefix
0.784). Random DAGs are far worse, SMOTE is competitive, and TVAE has the worst TVD and
TSTR. Random-target DOMIAS falls from ≈ 0.56 to ≈ 0.50 with n, while high-vulnerability
AUC stays above chance (0.52–0.60).

**Paired MI analyses** (`eval/paired_mi.py`; 40 paired groups = 4 datasets × 5 seeds ×
n ∈ {500, 5000}). Per comparison a − b (negative = a leaks less): mean AUC difference, 95%
t-CI over seeds (primary), seeds where a is lower, Wilcoxon p, and a hierarchical
bootstrap CI (secondary, optimistic with 5 seeds). `dataset = ALL` pools over settings.
- *White-box loss MI* (`scripts/analyze_loss_mi.py` → `reports/tables/loss_mi_paired.csv`;
  P1 subset in `loss_mi_p1.csv`): members = all training rows, non-members = all test
  rows, scored by −row NLL; cells are {all, unique} × row bucket. Pooled AUC: SCSA 0.529,
  full prefix 0.536, BN 0.508, `bn_val` 0.513.

  | a − b | n=500 | n=5000 |
  |---|---|---|
  | BN − full prefix | −0.048 [−0.057, −0.039] 20/20 | −0.007 [−0.009, −0.006] 20/20 |
  | SCSA − full prefix | −0.012 [−0.017, −0.007] 18/20 | −0.001 [−0.002, +0.000] 13/20 |
  | SCSA − BN | +0.036 [+0.024, +0.049] 0/20 | +0.006 [+0.004, +0.009] 4/20 |
  | SCSA − constant gate | −0.001 [−0.004, +0.002] 6/20 | +0.001 [+0.000, +0.002] 5/20 |

- *Paired DOMIAS* (`scripts/analyze_domias_paired.py` → `domias_paired_stage4.csv`;
  all targets, pooled over n=500 and 5000, 40 pairs):

  | a − b | Random targets | High-vulnerability targets |
  |---|---|---|
  | BN − full prefix | −0.000 [−0.012, +0.011] 20/40 | +0.011 [−0.002, +0.024] 17/40 |
  | SCSA − full prefix | +0.001 [−0.008, +0.011] 19/40 | +0.002 [−0.010, +0.015] 19/40 |
  | SCSA − constant gate | −0.004 [−0.013, +0.005] 21/40 | +0.004 [−0.005, +0.013] 22/40 |
  | `bn_val` − full prefix | +0.000 [−0.010, +0.010] 20/40 | **+0.016 [+0.004, +0.029]** 15/40 |
  | `bn_bdeu` − full prefix | +0.007 [−0.003, +0.016] 16/40 | **+0.019 [+0.009, +0.030]** 11/40 |
  | SMOTE − full prefix | +0.004 [−0.007, +0.015] 16/40 | −0.000 [−0.014, +0.014] 18/40 |
  | TVAE − full prefix | −0.006 [−0.022, +0.011] 24/40 | **−0.021 [−0.035, −0.007]** 27/40 |

  Only the P1 graphs (more high-vulnerability signal, mostly at n=5000: `bn_val`
  +0.020 [+0.003, +0.036]) and TVAE (less signal, but the worst utility) differ from full
  prefix. Stage 3.3 (all n): SCSA − constant gate −0.003
  [−0.008, +0.003] / −0.001 [−0.007, +0.004] (`domias_paired_stage3_mi.csv`).

---

## Plan change (2026-12-01)

### P0: support gating dropped

*Numbers updated 2026-12-02 from the single-environment rerun.*
- NLL: SCSA beats full prefix at n=500 on 4/4 datasets (−0.016 to −0.115, 4/5 seeds
  each), but `scsa_const_gate` matches it everywhere (|Δ| ≤ 0.012 at n=500, ≤ 0.02 at 5000).
- Loss MI (paired, n=500): SCSA − full prefix −0.012 [−0.017, −0.007] (18/20), largest in
  low/medium-support rows (−0.031 / −0.026). But SCSA − constant gate is −0.001
  [−0.004, +0.002], and no-LOO − SCSA ≈ 0.
- So the gains come from **mixing** BN and full-prefix conditionals, not from support.
  SCSA is reported as a structural mixture; support gating and LOO were tested and
  rejected. RQ3 stays, since it explains *where* mixing helps.
- Black-box DOMIAS does not separate SCSA, the constant gate, BN or full prefix, not even
  `bn` vs `full_prefix`, which loss MI separates in 40/40 pairs. Privacy conclusions
  depend on the threat model.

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

**Loss-based MI** (2026-12-02; `reports/tables/loss_mi_p1.csv`, `loss_mi_paired.csv`).
Paired AUC differences, mean [95% t-CI] (seeds where the first variant is lower); all
targets, all buckets; same Stage 1 runs as the NLL table:

| | `bn_val` − FP, n=500 | `bn_val` − FP, n=5000 | `bn_val` − BN, n=500 | `bn_val` − SCSA, n=500 |
|---|---|---|---|---|
| CHILD | −0.029 [−0.035, −0.022] 5/5 | −0.006 [−0.008, −0.004] 5/5 | +0.006 [+0.004, +0.008] 0/5 | −0.014 [−0.028, +0.000] 4/5 |
| ALARM | −0.026 [−0.031, −0.022] 5/5 | −0.002 [−0.003, −0.001] 5/5 | +0.004 [−0.002, +0.011] 1/5 | −0.006 [−0.012, +0.000] 4/5 |
| INSURANCE | −0.041 [−0.052, −0.030] 5/5 | −0.007 [−0.008, −0.006] 5/5 | +0.012 [+0.001, +0.023] 0/5 | −0.033 [−0.049, −0.017] 5/5 |
| Adult | −0.064 [−0.075, −0.053] 5/5 | −0.010 [−0.011, −0.008] 5/5 | +0.010 [+0.003, +0.018] 0/5 | −0.059 [−0.083, −0.036] 5/5 |
| All | −0.040 [−0.048, −0.032] 20/20 | −0.006 [−0.008, −0.005] 20/20 | +0.008 [+0.005, +0.011] 1/20 | −0.028 [−0.039, −0.017] 18/20 |

(`bn_bdeu` − FP: −0.040 [−0.048, −0.032] at 500, −0.006 at 5000; BN − FP: −0.048 /
−0.007.)
- `bn_val` leaks less than full prefix in every seed pair at both n. The gap is largest in
  low/medium-support rows (n=500: −0.082 / −0.066 vs −0.037 in high). It keeps ≈ 83% of
  the BIC BN's MI advantage while gaining 0.2–0.5 nats/row in NLL. `bn_bdeu` ≈ `bn_val`.
- bnlearn n=500 vs SCSA: `bn_val` has lower NLL (CHILD −0.071 5/5, INSURANCE −0.084 3/5,
  ALARM −0.205 5/5) and lower loss-MI (−0.006 to −0.033; the CHILD/ALARM CIs touch 0).
  So the MI drop is not just worse fit.
- Adult is a real tradeoff: loss-MI 0.064 lower than full prefix, NLL 0.32 worse.

**Utility and black-box DOMIAS** (Stage 4, see the Phase 4 tables). TVD and TSTR of
`bn_val` / `bn_bdeu` are close to full prefix and better than the BIC BN. Under DOMIAS
they show *more* high-vulnerability signal than full prefix (+0.016 / +0.019 pooled,
CIs exclude 0, mostly from n=5000), and no difference on random targets. So the white-box
gain does not carry over to the black-box attack. The report should present both and say
the privacy claim is threat-model specific.

### P2: black-box diagnostics (A) and support back-off (B) — pre-registered 2026-12-02

Written before any A or B result was computed. All results below are reported whatever
they show.

**Why.** The DOMIAS density `p_G` is a BIC-learned BN (`max_indegree` 3) fit on the n
synthetic rows, the same family as the BN generators. Every BN-family generator has a
higher high-vulnerability DOMIAS AUC than full prefix (`bn` +0.011, `bn_val` +0.016,
`bn_bdeu` +0.019); SCSA is +0.002 and TVAE −0.021. Two explanations: (i) estimator
alignment, where the attack fits BN-generated data better; (ii) real leakage, where denser
graphs have more low-support CPT rows and reproduce rare training configurations. After
Holm correction over the 20 pooled Stage 4 comparisons, only `bn_bdeu` (p = 0.017)
survives; `bn_val` gives p = 0.23.

**A — rescoring saved samples (no retraining).** Same targets for every variant of a
(dataset, n, seed); n ∈ {500, 5000}; our-environment variants only. Three attacks:
1. `domias_bn`: the Stage 4 attack, recomputed locally (control).
2. `domias_kde`: DOMIAS with an Aitchison–Aitken product-kernel density (the "KDE on
   one-hot" option of Phase 3.3), with no structure. The bandwidth λ ∈ {0.001, 0.003,
   0.01, 0.03, 0.1, 0.2, 0.3, 0.4} is chosen per density by leave-one-out likelihood on
   (up to 1,000 of) the rows that density is fit on; the attacker has those rows.
3. `dcr`: score = −(Hamming distance to the nearest synthetic row), ties broken by the
   number of synthetic rows at that distance.

Reading: if the BN-family excess on high-vulnerability targets disappears under
`domias_kde` and `dcr`, it is estimator alignment (i); if it persists, it is leakage (ii).
*Reproducibility note:* outlier targets rank rows by a float32 vulnerability score whose
mathematically tied values differ in the last bits between DataHub (x86) and macOS (ARM).
So locally rebuilt outlier targets differ from the saved Stage 4 ones near the top-100
cutoff; random targets reproduce exactly. A therefore recomputes all three attacks on the
local targets, and the saved Stage 4 tables stay as they are.

**B — support back-off on the `bn_val` graph (counting proxy).** Hierarchical back-off
CPTs (`BNHDPGenerator` with a fixed concentration α for every level): a CPT row with
support s keeps weight s/(s + α) on its own counts and backs off to the next coarser
parent set otherwise. Grid α ∈ {0.3, 1, 3, 10, 30, 100, 300} (`bnval_backoff_a<α>`).
Control: uniform BDeu smoothing toward uniform, ess ∈ {1, 10, 100, 1000, 10000}
(`bnval_bdeu_e<ess>`). Fit on train; graph from the Stage 1 `bn_val` run of the same
(dataset, n, seed). Metrics: test NLL, TVD, loss MI, and the three A attacks on the A
targets. Runs go to `results/stage_b/`.
- **Selection rule (validation only):** per (dataset, n, seed), α\* = the largest α
  whose val NLL ≤ the val NLL of that seed's neural `full_prefix`. If no α qualifies,
  α\* = argmin val NLL. Reported as `bnval_backoff_sel`. DOMIAS, test and reference data
  are never used to pick α (invariant 4); the full curves are reported as well.
- **Caveat:** counting and neural models on the same graph agree on NLL (≤ 0.06) but not
  on DOMIAS (n=500 high-vulnerability: `bn_cpt` 0.602 vs `bn` 0.589). Any point B
  recommends must be confirmed with the neural model before it is claimed for the method.

**A results (2026-12-02).** `scripts/rescore_privacy.py` → `results/privacy_rescore/`;
`scripts/analyze_privacy_rescore.py` → `reports/tables/p2_privacy_paired.csv`. 780 runs
(our-environment variants × 40 settings) × 3 attacks. The recomputed `domias_bn` matches the
saved Stage 4 random-target scores exactly (max |Δ| = 0 in all 40 settings).

Paired AUC differences vs full prefix, pooled over n ∈ {500, 5000} (40 pairs), all targets,
mean [95% t-CI] (pairs where the first variant is lower):

| a − full prefix | High-vuln: `domias_bn` | High-vuln: `domias_kde` | High-vuln: `dcr` | Random: `domias_kde` | Random: `dcr` |
|---|---|---|---|---|---|
| BN | +0.012 [−0.001, +0.025] 17 | −0.036 [−0.046, −0.026] 34 | −0.033 [−0.042, −0.024] 33 | −0.022 [−0.033, −0.011] 32 | −0.016 [−0.022, −0.010] 34 |
| `bn_val` | +0.016 [+0.004, +0.029] 16 | −0.022 [−0.029, −0.015] 32 | −0.022 [−0.030, −0.014] 33 | −0.012 [−0.022, −0.001] 28 | −0.011 [−0.017, −0.004] 29 |
| `bn_bdeu` | +0.020 [+0.009, +0.031] 11 | −0.020 [−0.029, −0.011] 29 | −0.024 [−0.034, −0.014] 32 | −0.014 [−0.024, −0.003] 29 | −0.011 [−0.017, −0.005] 27 |
| SCSA | +0.003 [−0.010, +0.016] 20 | −0.016 [−0.026, −0.007] 32 | −0.015 [−0.025, −0.005] 30 | −0.000 [−0.011, +0.010] 22 | −0.002 [−0.006, +0.003] 21 |
| SMOTE | +0.001 [−0.013, +0.015] 18 | +0.256 [+0.244, +0.268] 0 | +0.272 [+0.258, +0.287] 0 | +0.226 [+0.206, +0.245] 0 | +0.157 [+0.139, +0.174] 0 |
| TVAE | −0.021 [−0.035, −0.007] 27 | +0.061 [+0.044, +0.077] 5 | +0.060 [+0.045, +0.075] 6 | +0.037 [+0.018, +0.055] 11 | +0.021 [+0.010, +0.032] 13 |

Mean high-vulnerability AUC at n=500 (`domias_bn` / `domias_kde` / `dcr`): full prefix
0.583 / 0.580 / 0.556; `bn_val` 0.595 / 0.549 / 0.527; SMOTE 0.583 / 0.819 / 0.811.
- **The BN-DOMIAS excess of BN-family generators is an estimator artifact, explanation
  (i).** Under both structure-free attacks the sign flips: BN, `bn_val` and `bn_bdeu`
  leak *less* than full prefix, in line with white-box loss MI. Per dataset,
  `bn_val − full_prefix` on high-vulnerability targets has a negative mean in 8/8
  (dataset, n) settings under both attacks (weakest: `domias_kde` Adult n=5000, −0.006,
  2/5 seeds).
- **BN-DOMIAS fails the positive control.** SMOTE interpolates between training rows and
  is caught by both structure-free attacks (AUC ≈ 0.8), but BN-DOMIAS scores it like full
  prefix (+0.001). TVAE also flips sign. A BIC BN fit on n synthetic rows cannot represent
  near-copies of rare rows, so `domias_bn` mostly measures how well a BN fits the
  generator's output. Report `domias_bn` as the pre-registered attack, and `domias_kde` /
  `dcr` as the structure-free check that changes its reading.
- Counting vs neural on the same graph (`bn_cpt − bn`, `bn_val_cpt − bn_val`) does not
  differ under any attack (all CIs include 0).

**B results (2026-12-02).** `scripts/run_backoff_sweep.py` → `results/stage_b/` (13
variants × 40 settings, all completed); scored with all three attacks and loss MI by the
A scripts; per-variant means in `reports/tables/p2_frontier.csv`. The validation rule found
an admissible α in 19/40 settings (neural `full_prefix` val NLL is optimistic because it
early-stops on val); the selected α was 3, 10 or 30 everywhere.

Mean difference vs full prefix, bnlearn n=500 (3 datasets × 5 seeds; negative = better):

| Variant | ΔNLL | Δloss MI | ΔKDE high-vuln | ΔDCR high-vuln |
|---|---:|---:|---:|---:|
| `bn_val_cpt` (val-selected BDeu) | −0.196 | −0.028 | −0.036 | −0.031 |
| back-off α = 3 | −0.072 | −0.027 | −0.043 | −0.035 |
| back-off α = 10 | −0.017 | −0.033 | −0.048 | −0.039 |
| back-off α = 30 | +0.337 | −0.040 | −0.055 | −0.047 |
| back-off selected | −0.057 | −0.031 | −0.046 | −0.037 |
| BDeu ess = 100 (control) | +0.482 | −0.038 | −0.046 | −0.040 |
| BDeu ess = 1000 (control) | +5.309 | −0.051 | −0.063 | −0.053 |

Paired, pooled over the 4 datasets (20 pairs), back-off selected − `bn_val_cpt`:
- n=500: KDE high-vuln −0.008 [−0.015, −0.001], DCR −0.003 [−0.011, +0.005], loss
  −0.003 [−0.004, −0.001]; NLL +0.140 ± 0.083 (bnlearn), +0.169 ± 0.076 (Adult).
- n=5000: KDE −0.008 [−0.016, −0.001], DCR −0.005 [−0.009, −0.001]; NLL +0.016 ± 0.005
  (bnlearn), −0.005 ± 0.020 (Adult).
- Back-off selected − neural `bn_val`: no attack differs (all CIs include 0).

Reading:
- **Support-targeted back-off beats uniform smoothing.** For the same privacy, BDeu has
  to flatten every CPT row and pays far more NLL (KDE −0.046: back-off α = 10 is still
  0.017 *better* than full prefix in NLL; BDeu ess = 100 is 0.48 worse).
- **But the structure already does most of the work.** On top of `bn_val_cpt`, the
  selected back-off buys ≈ 0.008 AUC (KDE) for 0.14–0.17 nats/row at n=500, and nothing
  measurable against neural `bn_val`. Support is a weak extra lever here too, consistent
  with P0. It is not claimed as a method improvement and needs no neural confirmation.
- Adult: no α removes the NLL deficit (+0.36 to +0.54 vs full prefix). At n=5000 the
  counting proxy leaks slightly more than full prefix on high-vulnerability targets
  (KDE +0.01 to +0.02), whereas neural `bn_val` leaks less. So the proxy is unreliable on
  Adult n=5000.
- **Use in the report:** one frontier figure (ΔNLL vs ΔKDE/DCR AUC: full prefix, neural
  `bn_val`, SCSA, SMOTE, TVAE, the back-off curve and the BDeu curve).

### P3: constant-gate mixture on the `bn_val` graph (results 2026-12-02)

`scsa_const_gate_bnval` is `scsa_const_gate` with the `bn_val` graph as its BN component
(`configs/stage3_p3.yaml`; same backbone, gate and training as the constant gate). 40 runs
(4 datasets × n ∈ {500, 5000} × 5 seeds), all completed on DataHub (CUDA, the environment
of the 2026-12-02 rerun), plus Stage 4 and the P2-A attacks. Its graph equals the Stage 1
`bn_val` graph in 39/40 runs; in Adult n=5000 seed 1 one parent differs (AIC hill climbing,
same edge count and validation NLL to 4 decimals, so a tie broken differently).
Bar fixed before the results: it has to beat `val_pick` (choose `bn_val` or `full_prefix`
by total validation NLL), not only full prefix.

**NLL** (P3 − b, test nats/row; mean ± 95% t-CI, seeds where P3 is lower):

| | − full prefix | − `bn_val` | − `val_pick` | − constant gate (BIC) |
|---|---|---|---|---|
| Adult 500 | −0.032 ± 0.111 (3/5) | −0.350 ± 0.087 (5/5) | −0.032 ± 0.111 (3/5) | −0.028 ± 0.046 (3/5) |
| CHILD 500 | −0.119 ± 0.073 (5/5) | +0.018 ± 0.014 (0/5) | +0.018 ± 0.014 (0/5) | −0.048 ± 0.051 (4/5) |
| INSURANCE 500 | −0.148 ± 0.109 (5/5) | −0.015 ± 0.127 (3/5) | −0.015 ± 0.127 (3/5) | −0.101 ± 0.122 (5/5) |
| ALARM 500 | −0.327 ± 0.118 (5/5) | −0.008 ± 0.038 (2/5) | −0.008 ± 0.038 (2/5) | −0.211 ± 0.133 (5/5) |
| Adult 5000 | +0.016 ± 0.015 (0/5) | −0.287 ± 0.037 (5/5) | +0.016 ± 0.015 (0/5) | −0.000 ± 0.009 (3/5) |
| CHILD 5000 | −0.020 ± 0.006 (5/5) | +0.015 ± 0.007 (0/5) | +0.015 ± 0.007 (0/5) | +0.009 ± 0.006 (0/5) |
| INSURANCE 5000 | −0.011 ± 0.021 (3/5) | −0.063 ± 0.050 (5/5) | −0.011 ± 0.021 (3/5) | −0.011 ± 0.022 (4/5) |
| ALARM 5000 | −0.015 ± 0.008 (5/5) | −0.006 ± 0.014 (4/5) | −0.009 ± 0.010 (5/5) | −0.024 ± 0.050 (4/5) |
| Pooled 500 (20 pairs) | −0.157 ± 0.063 (18) | −0.089 ± 0.078 (10) | **−0.009 ± 0.031 (8)** | −0.097 ± 0.048 (17) |
| Pooled 5000 | −0.007 ± 0.008 (13) | −0.085 ± 0.059 (14) | **+0.003 ± 0.008 (8)** | −0.007 ± 0.011 (11) |

- **Bar not met.** P3 ≈ `val_pick` at both n. Per dataset it tracks the better of its two
  components: it beats full prefix where `bn_val` does (bnlearn n=500) and nearly matches
  full prefix on Adult, but it is *worse* than `bn_val` alone on CHILD (0/5 at both n).
- **The graph matters inside the mixture:** P3 − constant gate (BIC graph) is −0.097 at
  n=500 (17/20). So the BIC graph, not the mixture, held the constant gate back.
- Mean gate weights (BN / FP / marginal) at n=500: Adult .22/.72/.06, CHILD .55/.35/.10,
  INSURANCE .49/.45/.06, ALARM .77/.16/.07. *Interpretation, not tested:* on CHILD the gate
  gives 35% to full prefix yet loses to `bn_val` alone, consistent with a gate trained on
  training rows favouring the component that overfits (P4's first suspected cause).

**Utility** (Stage 4, pooled over 4 datasets × 5 seeds): TVD and TSTR equal full prefix
(n=500: TVD −0.001 ± 0.003, TSTR acc +0.005 ± 0.005, AUC −0.000 ± 0.004; n=5000 all
|Δ| ≤ 0.002, CIs include 0).

**Privacy** (paired AUC differences, mean [95% t-CI] (pairs where P3 is lower); rows added
to `loss_mi_paired.csv`, `domias_paired_stage4.csv`, `p2_privacy_paired.csv`,
`p2_frontier.csv`):

| Attack (targets) | P3 − full prefix, n=500 | P3 − `bn_val`, n=500 | P3 − constant gate, n=500 |
|---|---|---|---|
| Loss MI (all rows) | −0.016 [−0.023, −0.009] 17/20 | +0.024 [+0.012, +0.036] 1/20 | −0.005 [−0.011, +0.001] 15/20 |
| `domias_kde` (high-vuln) | −0.021 [−0.032, −0.010] 17/20 | +0.010 [−0.002, +0.022] 6/20 | −0.001 [−0.012, +0.009] 12/20 |
| `dcr` (high-vuln) | −0.020 [−0.031, −0.010] 17/20 | +0.009 [−0.002, +0.020] 8/20 | −0.003 [−0.012, +0.006] 11/20 |
| `domias_bn` (high-vuln) | +0.009 [−0.007, +0.025] 8/20 | −0.004 [−0.018, +0.010] 13/20 | +0.008 [−0.004, +0.020] 6/20 |

At n=5000 every difference is within ±0.015 and loss MI vs full prefix is −0.002
[−0.003, −0.001] (17/20). Pooled over both n, P3 leaks more than `bn_val` under loss MI
(+0.014, 5/40), `domias_kde` (+0.009 / +0.012 high-vuln / random, CIs just exclude 0) and
`dcr` (+0.010 / +0.010).

**Reading.** P3 sits between its components on privacy too: less than full prefix, more
than `bn_val`. A jointly trained mixture behaves like a learned choice of the better
component, not like a combination that beats both. This is the pattern P4 has to break:
C2 (`stack ≤ bn_val`) and C3 (`stack < ens_full_prefix`) are the informative criteria.

*Table note:* the four tables keep their previous rows byte for byte; the P3 rows are
appended. Rerunning `analyze_loss_mi.py` / `analyze_domias_paired.py` with P3 included
reproduces every previous row's primary statistics exactly, but shifts the secondary
bootstrap columns (one random stream is shared across comparisons, and P3 adds
comparisons), so the P3 rows' `boot_*` values come from that shifted stream.

### P4: structure stacking — pre-registered 2026-12-02

Written before any stage 5 run. All results below are reported whatever they show.

**Why.** P0: the SCSA gain comes from mixing BN and full-prefix conditionals. But the
constant gate (BIC graph, shared backbone, gate trained on the training loss) loses to
`bn_val` alone on bnlearn n=500 (12.61 / 13.89 / 11.24 vs 12.54 / 13.80 / 11.03). Two
suspected causes: a gate trained on training rows favours the component that overfits,
and a shared backbone removes the diversity between components. Neither is tested yet.

**Post-hoc observation (Stage 1 runs, no new training).** Choosing between `bn_val` and
`full_prefix` by total validation NLL picks the better test NLL in 37/40 settings. This
rule was thought of after seeing the results; it is reported as the baseline `val_pick`.

**Feasibility estimate — uses test rows, not a result.** With a random `n_val`-row slice
of the *test* set as pseudo-validation and the other test rows for evaluation, per-column
stacking of the saved `bn_val` and `full_prefix` runs gave, at n=500 (FP / `bn_val` /
stack): Adult 13.36 / 13.68 / 13.21, CHILD 12.68 / 12.54 / 12.53, INSURANCE 13.94 / 13.80
/ 13.66, ALARM 11.35 / 11.03 / 10.99; at n=5000 it was 0.01–0.04 below the better
component. Loss-MI AUC was below full prefix in 8/8 settings. Per-column hard selection
only matched the better component. *Disclosure:* the choice of soft stacking as the
primary variant was informed by this test-set simulation, so the hard and pick variants
are run and reported next to it. Nothing else was chosen from it.

**Method.** Components are masked Transformers trained separately in the BIC BN's column
order (invariant 3), so any per-column mixture of their conditionals is a valid
autoregressive density: `p(x_j | x_<j) = Σ_r w_{j,r} p_r(x_j | x_{C_r(j)})`. The weights
`w_j` (one simplex per column) maximize the validation likelihood of column j (EM; the
problem is concave). Sampling draws each column from the mixed conditional. Code:
`models/stack.py`, `stack_runs.py`, `scripts/run_stack.py`, `configs/stage5.yaml`.
- Only train + val are used (invariant 4). The validation split also did early stopping
  and hyperparameter selection for the components, so the weights are fit on slightly
  optimistic component scores; a stack has d × (R − 1) free weights.
- **Deviation from invariant 2 (capacity):** a stack of R components has R × the
  parameters of one model. The matched control is `ens_full_prefix` (same parameter
  count, same stacking procedure). `metrics.json` logs the summed `n_params`.

**Variants** (all written to `results/stage5/`):

| Variant | Components | Weights |
|---|---|---|
| `stack` (primary) | `bn_val`, `full_prefix` | per column, soft |
| `stack4` | `marginal`, `bn`, `bn_val`, `full_prefix` | per column, soft |
| `stack_hard` | `bn_val`, `full_prefix` | per column, the lower val NLL |
| `val_pick` | `bn_val`, `full_prefix` | one component for the whole row |
| `ens_full_prefix` (control) | `full_prefix`, `full_prefix_init1` | per column, soft |
| `ens_bn_val` (control) | `bn_val`, `bn_val_init1` | per column, soft |

`<variant>_init<k>` is the same split, graph and hyperparameters as `<variant>` with a
different initialization and batch order (`torch.manual_seed(seed + 1000·k)`).

**Runs.** Stage 5 retrains the components so that every run saves
`val_per_column_nll.npy` and `model.pt`: 4 datasets × n ∈ {500, 5000} × 5 seeds ×
{`marginal`, `bn`, `bn_val`, `full_prefix`, `full_prefix_init1`, `bn_val_init1`} = 240
runs. Stacks are built afterwards without training. All P4 comparisons are within stage 5
(its own `full_prefix` and `bn_val`), not against the Stage 1 numbers.

**Commands** (in this order; the last three only read saved runs):

```bash
uv run python scripts/run_grid.py --config configs/stage5.yaml --jobs 8 --skip-existing
uv run python scripts/run_stack.py --config configs/stage5.yaml --skip-existing
uv run python scripts/aggregate.py && uv run python scripts/make_figures.py --stage stage5
uv run python scripts/analyze_loss_mi.py --stages stage5 --n 500 5000 \
    --out results/analysis/loss_mi_p4 --table reports/tables/loss_mi_p4.csv
uv run python scripts/run_stage4.py --config configs/stage4_p4.yaml
uv run python scripts/rescore_privacy.py --sample-stage stage5 --check-stage stage4_p4 \
    --out results/privacy_rescore_p4 --jobs 6 --variants full_prefix bn_val stack \
    stack4 stack_hard val_pick ens_full_prefix ens_bn_val
uv run python scripts/analyze_privacy_rescore.py --rescore results/privacy_rescore_p4 \
    --metrics-stages stage5 --utility-stage stage4_p4 --no-loss \
    --table reports/tables/p4_privacy_paired.csv \
    --frontier reports/tables/p4_frontier.csv --out results/analysis/p4
```

`make_figures.py --stage stage5` writes `reports/tables/stage5_comparisons.csv` with the
rows `P4-C1` … `P4-C3`; the loss-MI table has the `P4-C4` rows; Stage 4 metrics go to
`results/stage4_p4/` (the Stage 1/3 outputs in `results/stage4/` are not touched). The
last two commands give C4's structure-free attacks (`domias_kde`, `dcr`, plus the
`domias_bn` control) in `p4_privacy_paired.csv` and a per-variant summary in
`p4_frontier.csv`. `--sample-stage stage5` reads samples from stage 5 only, so stacks are
paired with the stage 5 `full_prefix`, never the Stage 1 one.

**Implementation check (2026-12-02, not a result).** The pipeline was run end to end on
CHILD n=500, seeds 0–1, on CPU with shortened training (40 epochs, patience 8) in a
scratch directory: 12 component runs, 12 stacks, the NLL and loss-MI tables and Stage 4
all completed. These numbers are not used for any criterion.

**Criteria** (paired per-seed differences, mean ± 95% t-CI, as in Stage 1):
- **C1, beats full prefix:** `stack − full_prefix` test NLL < 0 with a CI excluding 0 on
  each of the 4 datasets at n=500, and ≤ +0.02 on each at n=5000.
- **C2, not worse than the structure alone:** `stack − bn_val` ≤ 0 (CI not above 0) on
  each dataset at both n.
- **C3, structure rather than ensembling:** `stack − ens_full_prefix` < 0 with a CI
  excluding 0 on the three bnlearn datasets at n=500. If `stack ≈ ens_full_prefix`, the
  gain is reported as an ensembling gain, and the method claim is dropped.
- **C4, privacy:** loss-MI AUC of `stack` below `full_prefix` and not above
  `ens_full_prefix` (pooled, paired, n=500); `domias_kde` and `dcr` on the stacked samples
  are reported next to it. TVD and TSTR are expected to be unchanged.
- The claim "the method beats the baselines" needs C1, C2 and C3. C1 + C2 without C3
  supports only "stacking helps".

**Phase 2 (only if C1–C3 hold).** Free column order for the structure (the counting
proxy predicts a further −0.11 to −0.21 at n=500, see P1), denser candidate graphs for
Adult as extra components, and n = 200.

### P4: results (2026-12-02)

All 240 component runs and 240 stacks completed on DataHub (CUDA), plus Stage 4
(`results/stage4_p4/`), loss MI and the P2-A attacks. Tables: `stage5_comparisons.csv`,
`stage5_variants.csv`, `loss_mi_p4.csv`, `p4_privacy_paired.csv`, `p4_frontier.csv`.
Differences are paired per seed: mean ± 95% t-CI, and (seeds where `stack` is lower).

**Verdict: C1, C2, C3 and C4 all hold.** The pre-registered claim "the method beats the
baselines" is supported, including against the parameter-matched ensemble control.

**NLL** (`stack` − b, test nats/row):

| | − full prefix (C1) | − `bn_val` (C2) | − `ens_full_prefix` (C3) | − `val_pick` |
|---|---|---|---|---|
| Adult 500 | −0.147 ± 0.035 (5/5) | −0.463 ± 0.077 (5/5) | −0.067 ± 0.041 (5/5) | −0.147 ± 0.035 (5/5) |
| CHILD 500 | −0.151 ± 0.050 (5/5) | −0.013 ± 0.032 (4/5) | **−0.101 ± 0.052 (5/5)** | −0.013 ± 0.032 (4/5) |
| INSURANCE 500 | −0.277 ± 0.086 (5/5) | −0.125 ± 0.070 (5/5) | **−0.195 ± 0.101 (5/5)** | −0.125 ± 0.070 (5/5) |
| ALARM 500 | −0.354 ± 0.096 (5/5) | −0.034 ± 0.020 (5/5) | **−0.276 ± 0.068 (5/5)** | −0.034 ± 0.020 (5/5) |
| Adult 5000 | −0.005 ± 0.004 (5/5) | −0.308 ± 0.040 (5/5) | +0.013 ± 0.015 (0/5) | −0.005 ± 0.004 (5/5) |
| CHILD 5000 | −0.029 ± 0.004 (5/5) | −0.009 ± 0.008 (5/5) | −0.022 ± 0.002 (5/5) | −0.009 ± 0.008 (5/5) |
| INSURANCE 5000 | −0.040 ± 0.004 (5/5) | −0.095 ± 0.053 (5/5) | −0.024 ± 0.006 (5/5) | −0.040 ± 0.004 (5/5) |
| ALARM 5000 | −0.035 ± 0.004 (5/5) | −0.026 ± 0.009 (5/5) | −0.020 ± 0.004 (5/5) | −0.029 ± 0.010 (5/5) |
| Pooled 500 (20 pairs) | −0.232 ± 0.049 (20) | −0.159 ± 0.089 (19) | −0.160 ± 0.046 (20) | −0.080 ± 0.031 (19) |
| Pooled 5000 | −0.027 ± 0.007 (20) | −0.109 ± 0.058 (20) | −0.013 ± 0.008 (15) | −0.021 ± 0.007 (20) |

- **C1** holds: CI below 0 on all 4 datasets at n=500, and below 0 (not just ≤ +0.02) at
  n=5000. **C2** holds: `stack − bn_val` ≤ 0 everywhere; CHILD 500 is the only CI that
  includes 0. **C3** holds on the three bnlearn datasets at n=500 (bold). The one setting
  where the ensemble control is not beaten is Adult n=5000 (+0.013 ± 0.015, 0/5), where
  the stack puts only 19% of the weight on `bn_val`.
- Unlike P3, the stack's mean beats *both* of its components and `val_pick` in all 8
  settings (vs `val_pick`: 19/20 pairs at n=500, 20/20 at n=5000). So the gain is not a
  learned choice of the better component. Soft weights matter: `stack − stack_hard` is −0.047 ± 0.017 (20/20) at n=500.
- Ensembling alone is small: `ens_full_prefix − full_prefix` is −0.05 to −0.08 at n=500,
  `ens_bn_val − bn_val` −0.01 to −0.03. Mixing *different structures* (`stack −
  full_prefix`) gives 1.8–4.5× more than mixing two initializations of full prefix.
- `stack4` (adds `marginal` and BIC `bn`) is a further −0.003 to −0.022 at n=500 and
  ≈ 0 at n=5000: little gain from more components.
- **Excess NLL over the true BN** (bnlearn), reduction relative to full prefix: ALARM
  39% / 31% (n=500 / 5000), CHILD 30% / 38%, INSURANCE 29% / 22%. Relative to
  `ens_full_prefix`: 33% / 21%, 22% / 32%, 22% / 14%.
- Mean weight on `bn_val`: n=500 Adult .48, CHILD .67, INSURANCE .61, ALARM .66; n=5000
  Adult .19, others .59–.63.
- The test-set feasibility estimate (written before the runs) predicted n=500 stacks of
  13.21 / 12.53 / 13.66 / 10.99 (Adult / CHILD / INSURANCE / ALARM); observed 13.215 /
  12.527 / 13.674 / 10.995. It used test rows, so it is not evidence, but nothing about
  the stack changed after it.

**Utility** (Stage 4, pooled 20 pairs): `stack − full_prefix` at n=500 TVD −0.002 ±
0.003, TSTR acc +0.003 ± 0.005, AUC +0.004 ± 0.004; at n=5000 TVD −0.0015 ± 0.0008
(slightly better), TSTR acc +0.001 ± 0.001, AUC +0.000 ± 0.001. Against `bn_val` the
stack is better on all three (n=500: TVD −0.003 ± 0.002, TSTR acc +0.006 ± 0.005).

**Privacy (C4)** (AUC differences, pooled, mean [95% t-CI] (pairs where `stack` is
lower); n=500 unless noted):

| Attack (targets) | `stack` − full prefix | `stack` − `ens_full_prefix` | `stack` − `bn_val` |
|---|---|---|---|
| Loss MI (all rows) | **−0.022 [−0.024, −0.019] 20/20** | **−0.020 [−0.023, −0.017] 20/20** | +0.018 [+0.010, +0.026] 0/20 |
| `domias_kde` (high-vuln) | −0.022 [−0.034, −0.010] 15/20 | −0.021 [−0.032, −0.009] 16/20 | +0.018 [+0.006, +0.030] 7/20 |
| `domias_kde` (random) | −0.013 [−0.028, +0.003] 15/20 | −0.018 [−0.034, −0.001] 16/20 | +0.008 [−0.002, +0.018] 8/20 |
| `dcr` (high-vuln) | −0.018 [−0.029, −0.007] 16/20 | −0.020 [−0.033, −0.008] 17/20 | +0.018 [+0.007, +0.029] 5/20 |
| `dcr` (random) | −0.007 [−0.014, +0.001] 13/20 | −0.011 [−0.020, −0.002] 15/20 | +0.005 [−0.001, +0.011] 6/20 |
| `domias_bn` (high-vuln) | +0.007 [−0.007, +0.021] 8/20 | +0.009 [−0.003, +0.021] 7/20 | +0.002 [−0.014, +0.017] 9/20 |

- **C4** holds: loss-MI AUC 0.543 vs 0.564 (full prefix) and 0.562 (`ens_full_prefix`)
  at n=500, lower in every dataset (5/5 each). The gap is largest in the low and medium
  support buckets (−0.045 and −0.038 vs full prefix). At n=5000 all attacks are near
  chance (loss MI 0.504 vs 0.506, −0.002 [−0.003, −0.002] 20/20).
- Both structure-free attacks agree in direction with loss MI. `domias_bn` again shows no
  difference (it failed the SMOTE positive control, P2-A).
- Ensembling two full-prefix models does not reduce leakage (`ens_full_prefix −
  full_prefix` loss MI −0.002 [−0.004, +0.000]); the privacy gain comes from the
  structured component.
- The stack still leaks more than `bn_val` alone (loss MI +0.018), as expected from 33–52%
  weight on full prefix at n=500. It is the best NLL of all variants, with privacy between
  full prefix and `bn_val`.

**Caveats.** (1) A 2-component stack has 2× the parameters of one model; the matched
control `ens_full_prefix` is beaten on NLL and privacy, but larger single models were not
tried. (2) The weights are fit on the validation split that also did early stopping and
hyperparameter selection (d × (R − 1) free weights, i.e. 14–37 per stack). The test-set
gains above are out of sample. (3) One column order (BIC topological order) throughout.

**Figures.** `reports/figures/stage5_nll_vs_n` (NLL / excess NLL vs n) and
`stage5_gain_vs_full_prefix` (paired Δ test NLL vs full prefix for `ens_full_prefix`,
`bn_val` and `stack`, one row per n).

**Next.** Phase 2 is unlocked (free order, denser Adult candidates, n = 200). For the
report: add the stack to the main NLL / privacy table.

### P4: n=1000 extension — added 2026-12-02, exploratory

**Why.** P4 was pre-registered and run only at n ∈ {500, 5000} (the Stage 4 grid), so
`stage5_nll_vs_n` has two points while the stack's gain shrinks from −0.232 to −0.027
(pooled, vs full prefix) between them. n=1000 (already in Stage 1/3) shows where the gain
goes in between.

**Status of the result.** Added after the P4 results were known, so it is **not** part
of C1–C4 and cannot change the P4 verdict. It is reported as exploratory whatever it
shows. Nothing else changes: same variants, stacks, hyperparameter search (per
(stage, dataset, n, variant) at `hparam_seed`), splits, buckets, attacks and targets.
The tables label n=1000 rows `P4-C1` … `P4-C4` too (the label is the comparison, not a
criterion); the C1 thresholds were defined only for n=500 and 5000.

**Config.** `configs/stage5.yaml` and `configs/stage4_p4.yaml` now list
n ∈ {500, 1000, 5000}; with `--skip-existing` only the n=1000 runs are new
(4 datasets × 5 seeds × 6 variants = 120 component runs, then 120 stacks).

```bash
uv run python scripts/run_grid.py --config configs/stage5.yaml --jobs 8 --skip-existing --n 1000
uv run python scripts/run_stack.py --config configs/stage5.yaml --skip-existing --n 1000
uv run python scripts/aggregate.py && uv run python scripts/make_figures.py --stage stage5
uv run python scripts/analyze_loss_mi.py --stages stage5 --n 500 1000 5000 \
    --out results/analysis/loss_mi_p4 --table reports/tables/loss_mi_p4.csv
uv run python scripts/run_stage4.py --config configs/stage4_p4.yaml --n 1000
uv run python scripts/rescore_privacy.py --sample-stage stage5 --check-stage stage4_p4 \
    --out results/privacy_rescore_p4 --jobs 6 --n 1000 --variants full_prefix bn_val stack \
    stack4 stack_hard val_pick ens_full_prefix ens_bn_val
uv run python scripts/analyze_privacy_rescore.py --rescore results/privacy_rescore_p4 \
    --metrics-stages stage5 --utility-stage stage4_p4 --no-loss \
    --table reports/tables/p4_privacy_paired.csv \
    --frontier reports/tables/p4_frontier.csv --out results/analysis/p4
```

**Results (2026-12-05, exploratory).** All 120 component runs, 120 stacks, Stage 4, loss
MI and the P2-A attacks completed at n=1000. Tables: the n=1000 rows of
`stage5_comparisons.csv`, `stage5_variants.csv`, `loss_mi_p4.csv`,
`p4_privacy_paired.csv`, `p4_frontier.csv`; both stage 5 figures now have an n=1000 row.
Per-dataset differences are paired per seed, mean ± 95% t-CI (seeds where `stack` is
lower). The NLL rows marked "pooled" below are the mean of the four dataset means (exact
for 5 seeds each) with summed win counts; they have no CI because the n=1000 per-seed
runs were not on the machine where this was written.

*NLL, pooled over datasets* (`stack` − b, test nats/row):

| | n=500 | n=1000 | n=5000 |
|---|---|---|---|
| − full prefix | −0.232 (20/20) | −0.117 (20/20) | −0.027 (20/20) |
| − `ens_full_prefix` | −0.160 (20/20) | −0.076 (18/20) | −0.013 (15/20) |
| − `bn_val` | −0.159 (19/20) | −0.115 (18/20) | −0.109 (20/20) |
| − `val_pick` | −0.080 (19/20) | −0.044 (18/20) | −0.021 (20/20) |
| − `stack_hard` | −0.047 (20/20) | −0.031 (20/20) | −0.010 (20/20) |

*NLL at n=1000, per dataset:*

| | − full prefix | − `bn_val` | − `ens_full_prefix` | − `ens_bn_val` |
|---|---|---|---|---|
| Adult | −0.054 ± 0.015 (5/5) | −0.356 ± 0.129 (5/5) | +0.001 ± 0.033 (3/5) | −0.351 ± 0.130 (5/5) |
| CHILD | −0.096 ± 0.023 (5/5) | −0.027 ± 0.034 (4/5) | −0.065 ± 0.029 (5/5) | −0.018 ± 0.040 (3/5) |
| INSURANCE | −0.119 ± 0.041 (5/5) | −0.072 ± 0.073 (5/5) | −0.087 ± 0.034 (5/5) | −0.065 ± 0.072 (5/5) |
| ALARM | −0.199 ± 0.080 (5/5) | −0.007 ± 0.017 (4/5) | −0.152 ± 0.040 (5/5) | +0.014 ± 0.020 (1/5) |

- **The gain over full prefix is smooth in n, roughly ∝ 1/n.** The n=1000 point lies
  between n=500 and n=5000, with no kink: (gain × n) ≈ 116 / 117 / 135 pooled. This is a
  description of three points, not a fitted law.
- **On bnlearn the gain is from structure at n=1000 too.** `stack − ens_full_prefix` has
  a CI below 0 on CHILD, INSURANCE and ALARM (5/5 each), the C3 pattern. The stack's gain
  over full prefix is 3.7× / 3.8× / 2.8× the ensemble's gain (bnlearn mean, n=500 /
  1000 / 5000).
- **On Adult it is already only ensembling at n=1000.** `stack ≈ ens_full_prefix` (+0.001,
  3/5); the ratio is 1.8× / 1.0× / 0.3×. `bn_val` is about 0.30 worse than full prefix on
  Adult at every n, so structure helps only where the learned graph is competitive.
- **At n=1000, stack vs `bn_val` alone is a tie on CHILD and ALARM.** Both CIs include 0;
  on ALARM `ens_bn_val` is slightly better (+0.014, 1/5). Unlike n=500 and 5000, the stack
  there mainly matches the better component rather than beating it.
- **`bn_val` vs full prefix crosses over between n=1000 and 5000.** ALARM: −0.320 /
  −0.193 / −0.010 (n=500 / 1000 / 5000); CHILD: −0.138 / −0.069 / −0.020; INSURANCE:
  −0.152 / −0.048 (CI includes 0) / +0.054 (0/5). The stack is not hurt by the crossover:
  on INSURANCE at n=5000 it beats both components.
- **Other n=1000 results.**
  - BIC `bn` vs full prefix (RQ1) is a tie on CHILD and ALARM (+0.003, +0.007) and loses
    on Adult and INSURANCE.
  - `val_pick` picks the worse component on INSURANCE (1/5 better than full prefix).
  - `stack4` adds nothing at n=1000 (−0.002 pooled, 10/20).

*Privacy* (pooled, 20 pairs per n; mean [95% t-CI] (pairs where `stack` is lower)):

| | n=500 | n=1000 | n=5000 |
|---|---|---|---|
| Loss-MI AUC: full prefix / `stack` / `bn_val` | .564 / .543 / .524 | .534 / .523 / .513 | .506 / .504 / .501 |
| Loss MI, `stack` − full prefix | −0.022 (20/20) | −0.012 [−0.014, −0.010] (20/20) | −0.002 (20/20) |
| Loss MI, `stack` − `ens_full_prefix` | −0.020 (20/20) | −0.012 [−0.014, −0.010] (20/20) | −0.002 (19/20) |
| `domias_kde` high-vuln, − full prefix | −0.022 [−0.034, −0.010] | −0.014 [−0.026, −0.002] | −0.007 [−0.017, +0.003] |
| `dcr` high-vuln, − full prefix | −0.018 [−0.029, −0.007] | −0.014 [−0.025, −0.003] | −0.004 [−0.014, +0.006] |

- **At every n the stack removes about a third of full prefix's loss-MI excess over
  chance.** Measured as AUC − 0.5: about 33% at each n. `bn_val` removes 62–65% at n=500 and
  1000. The privacy gain shrinks at about the same 1/n rate as the NLL gain.
- **Ensembling alone still does not reduce leakage** at n=1000 (`ens_full_prefix −
  full_prefix` +0.000). The gain sits in the low and medium support buckets (−0.035 and
  −0.025 vs −0.011 for high).
- **Structure-free attacks agree with loss MI on high-vulnerability targets at n=1000.**
  Against `ens_full_prefix`, both attacks are below 0 on high-vuln and random targets.
  Against full prefix, the random-target CIs include 0. `domias_bn` again shows nothing
  consistent.
- **Utility is unchanged at n=1000.** Stack TVD and TSTR are equal to full prefix or
  slightly better (Adult TVD .078 vs .082).

**Reading.** Three regimes:
1. n=500: structure wins on NLL and privacy, also against the matched ensemble.
2. n=1000: it still wins on bnlearn, with the same structure-vs-ensemble ratio and about
   half the effect size. On Adult the gain has become ensembling.
3. n=5000: gains of about 0.03 nats, and every attack is near chance.

The stack never does worse than its components, so it is a safe default. "When does
structure help" is answered by small n, and n=1000 shows the decline is gradual. These
rows are exploratory and do not change the P4 verdict.

---

## Key risks and mitigations

| Risk | Mitigation |
|---|---|
| Mask leaks across layers | Two-stream design + invariance test |
| Column-order confound | Shared BN order; matched full-prefix control for the true DAG |
| "BN helps" = under-regularized full prefix | Per-variant hparam grid (dropout, weight decay) |
| DOMIAS unstable at n=500 | Pool seeds, bootstrap CIs, add loss-based MI |
| Stacking gain = generic ensembling | `ens_full_prefix` / `ens_bn_val` controls, criterion C3 |
