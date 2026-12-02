# Project Plan: When Does Structure Help Generative Models of Small Tables?

## Timeline at a glance

| Phase | Dates (2026) | Goal | Exit criterion |
|---|---|---|---|
| 0. Foundation | Oct 29 – Nov 2 | Repo, data, discretization, structures, masked backbone, NLL | Mask-invariance test passes; full-prefix model trains on Adult-500 |
| 1. Stage 1: graph study (RQ1–2) | Nov 3 – Nov 6 | Full-prefix vs learned BN vs random DAGs vs true DAG | Results table with mean ± CI over seeds |
| 2. Stage 2: support analysis (RQ3) | Nov 5 – Nov 8 | Per-column NLL by support bucket; support vs vulnerability | Bucket plots + correlation numbers |
| Mid-term report | Nov 9 | Write up Stages 1–2; go/no-go on SCSA as main contribution | Report submitted |
| 3. Stage 3: SCSA (RQ4) | Nov 10 – Nov 23 | SCSA model, gate, ablations; MI evaluation pipeline | SCSA trains stably; DOMIAS numbers for all neural variants |
| 4. Full experiments | Nov 24 – Dec 5 | All datasets × n × seeds, baselines | Final aggregated tables and figures |
| 5. Writing | Dec 1 – Dec 12 | Final report + presentation | Submitted |

Suggested split into two parallel workstreams (swap as you like):

- **Workstream A — data, structure, baselines, evaluation:** loaders, discretization, BN
  learning, random DAGs, BN/SMOTE/TVAE baselines, TVD/TSTR/DOMIAS, vulnerability scores.
- **Workstream B — neural models:** masked Transformer, masks, training loop, sampling,
  support counting, SCSA, ablations.

Both meet at a shared interface: `(train_df, val_df, test_df, schema, graph)` in and
`metrics.json` out (see Phase 0.7).

---

## Phase 0 — Foundation (Oct 29 – Nov 2)

### 0.1 Repo and environment
- [x] Create layout from `README.md` (`src/tabstruct/`, `configs/`, `scripts/`, `tests/`).
      Module stubs define the interfaces; tests encode the contracts (mask invariance,
      LOO support, degree matching, discretizer range) and auto-skip until implemented.
- [x] `pyproject.toml` with: `torch`, `numpy`, `pandas`, `scikit-learn`, `pgmpy`,
      `ucimlrepo`, `pyyaml`, `scipy`, `matplotlib`, `joblib`; extras `dev` (`pytest`,
      `ruff`) and `baselines` (`sdv`).
- [x] `.gitignore`: `data/`, `results/`, `*.pt`, `.venv/`, `wandb/`.
- [x] Global seeding helper `tabstruct.utils.set_seed` (`numpy`, `torch`, `random`).

### 0.2 Datasets
- [x] **Adult** (UCI, ~48k rows): load via `ucimlrepo` (id=2). Drop `fnlwgt`; treat `?` as
      its own category. Hold out a fixed **test set** and a fixed
      **reference set (5k rows)** for DOMIAS, never used for training.
      *Protocol change (2026-10-29):* the Adult test set is the **official `adult.test`
      (16,281 rows)** instead of a random 10k from all 48,842 rows, so test metrics (e.g.
      TSTR) line up with the literature. Reference (5k) and the train/val pool (27,561)
      are drawn from the official `adult.data` (32,561). bnlearn keeps test 10k.
      *Protocol change (2026-11-02):* 2,000 more `adult.data` rows form a fixed
      **binning set** (bin edges only, see 0.3), so the pool is now 25,561.
- [x] Training subsets `n ∈ {500, 1k, 5k, full}` drawn per seed from the remaining pool;
      validation set of size `max(0.25n, 200)` drawn disjointly from the same pool.
      For a fixed seed, smaller train sets are prefixes of larger ones (nested).
- [x] **bnlearn networks** CHILD (20 nodes), INSURANCE (27), ALARM (37): load with
      `pgmpy.example_models.load_model("bnlearn/<name>")`, sample train/val/test/reference with
      forward sampling. Sizes `n ∈ {500, 1k, 5k}`; test 10k, reference 5k.
- [x] For bnlearn, compute the **ground-truth test NLL** under the true BN; report
      every model's *excess NLL* over it (great sanity check and lower bound).
      `metrics.json` has `true_nll_test` and `excess_nll_test` (CHILD test: 12.17 nats/row).

### 0.3 Discretization and schema
- [x] Quantile-bin numerical columns using **training split only** (default K = 10,
      reduce to K = 5 for n ≤ 1k; record the choice in config).
      *Superseded (2026-11-02), see the decision below.*
- [x] Categorical vocabularies come from the known schema (all categories), so
      test-time categories never go out of vocabulary. Bin edges extend to ±∞.
- [x] Output: integer-coded DataFrames + column names and cardinalities (`DataSplits`).
- [x] **Bug fixed (2026-11-02): `capital-gain` and `capital-loss` were constant after
      binning.** ~92% / ~95% of values are 0, so every quantile edge was 0, `np.unique`
      left the single edge [0], and every value (0 or positive) landed in bin 1; the
      columns carried no information in every Adult run before this fix.
      *Rule now (`quantile_edges`):* if more than 1/K of the training values equal the
      column minimum, the minimum gets bin 0 to itself and the values above it are
      quantile-binned into K − 1 bins (still fit on the training split only). Adult-500:
      capital-gain 445 zeros + 55 positives over bins 1–4.
- [x] **Decided (2026-11-02): fixed bins for Adult.** Previously bin edges depended on
      the training split and K changed between n ≤ 1k and n > 1k, so Adult test NLL was
      not comparable across seeds/n. Now edges are fit **once** on the fixed binning set
      (2,000 `adult.data` rows disjoint from train/val/test/reference), with **K = 10 for
      every n**, so all Adult runs share one discrete space (CLAUDE.md invariant 4 updated).
      This follows the fixed-domain convention of the private-pgm / MST / AIM Adult
      benchmarks. `education-num` (16 levels, one per `education` value) is kept as-is
      instead of binned. NLL is still not comparable with other papers (every paper
      discretizes differently); literature comparisons go through TSTR and DOMIAS.
      NLL relative to `marginal` can be reported as a secondary number.

### 0.4 Structures
- [x] **Column order:** for each (dataset, n, seed), the generation order is a
      topological order of the learned BN. Full-prefix and random DAGs use the **same**
      order, so only the conditioning sets differ.
      `train.build_graph` re-learns the BN (deterministic) in every run, so `marginal`,
      `full_prefix`, `bn` and `random_dag_<k>` share its order. `random_dag_<k>` uses the
      k-th spawned stream of the seed's RNG, so it depends only on (seed, k).
- [x] **Learned BN:** `pgmpy` `HillClimbSearch` + `BicScore`, `max_indegree=3`, fit on
      the training split only. Uses `pgmpy.causal_discovery.HillClimbSearch` with
      `scoring_method="bic-d"` (the `pgmpy.estimators` version is deprecated in 1.1).
      Sanity check, seed 0: CHILD n=1k recovers 22/25 true skeleton edges, ALARM n=5k
      41/46; each fit takes a few seconds or less.
- [x] **Degree-matched random DAGs (≥5):** for column at position j with BN in-degree
      k_j, sample k_j parents uniformly from positions `< j`. Same in-degree
      per column by construction.
- [x] **True DAG (bnlearn only):** uses its own topological order. Also run
      full-prefix under that order as its matched control (order confound).
      Variants `true_dag` and `full_prefix_trueorder` in `build_graph`.
- [x] Represent every graph as `parents: list[list[int]]` in position space.

### 0.5 Masked Transformer backbone (capacity-controlled)
The key requirement: the prediction for column j must depend **only** on `x_{C(j)}`,
at every layer (CaTs-style). Recommended design, two token streams:

- **Content tokens** `k = 1..d`: `embed_value(x_k) + embed_col(k)`. Content tokens attend
  **only to themselves** (so no information mixes across columns in this stream).
- **Query tokens** `j = 1..d`: `embed_col(j)` only (no value). Query token j attends to
  content tokens in `C(j)` plus itself (self-attention avoids empty rows → NaNs).
- Output head on query token j → logits over column j's categories (per-column heads
  or one shared head with per-column masking of invalid classes).
- Variants differ **only** in the attention mask → identical parameter count.
- Small default: dim 64, 4 heads, 3 layers, dropout 0.1. Log parameter count per run.

Why not let content tokens attend to their own parents? Then query j would see the
ancestors of its parents, so the model would no longer be `p(x_j | x_{pa(j)})`.

- [x] `masks.py`: build `(2d × 2d)` boolean masks from a `parents` list (full prefix,
      BN, random, empty/marginal).
- [x] `masked_transformer.py`: forward returns per-column log-probs `[B, d]`.
- [x] **Unit test (must pass before any experiment):** perturb `x_m` for every
      `m ∉ C(j)` and assert the logits for column j are unchanged (to 1e-6); perturb
      some `m ∈ C(j)` and assert they change (for a randomly initialized net).
- [x] Ancestral sampler: generate columns in order, one query at a time.

### 0.6 Training loop and NLL
- [x] Loss = mean over rows of `Σ_j −log p(x_j | x_C(j))` (nats/row). AdamW,
      early stopping on validation NLL (patience 20 epochs), keep best checkpoint.
- [x] Report held-out test NLL (nats/row) and per-column NLL `[N_test, d]` saved to
      disk (Stage 2 needs it). `metrics.json` also has train/val NLL and per-column
      test NLL keyed by column name (positions differ across seeds).
- [x] Hyperparameters: a **small shared grid** (lr ∈ {1e-3, 3e-4}, weight decay ∈
      {0, 1.0}, dropout ∈ {0.1, 0.3}) selected on validation NLL **per variant**.
      This matters for RQ2: a well-regularized full-prefix model is the fair control
      for "is BN just a regularizer?".
      **Decided and implemented (2026-11-02):** the run at `train.hparam_seed` (0) trains
      every combination and keeps the lowest validation NLL; other seeds of the same
      (stage, dataset, n, variant) read its `metrics.json` and reuse that choice
      (`hparams_from` records which). `run_grid.py` runs seed 0 first. Caveat: at n = 500
      the selection uses only 200 val rows.
      *Grid change (2026-11-02): weight decay {0, 1e-2} → {0, 1.0}.* AdamW shrinks weights
      by (1 − lr·wd) per step and Adult-500 trains only ~320 steps, so 1e-2 shrank them by
      0.3% in total and gave val NLL identical to wd = 0 (the grid was effectively 4
      combinations). Sweep on Adult-500, seed 0, dropout 0.1: test NLL moves ≤ 0.05 for
      wd ∈ {0, 0.1, 1.0} for both `full_prefix` and `bn`. 1.0 is kept because it does bite
      at larger n (~1,600 steps at n = 5000 → ×0.2), and val selection falls back to 0 if
      it is too strong. Observation for RQ2: `full_prefix` overfits (train 11.7–12.0 vs
      test 13.4; `bn` gap ~0.3) and neither weight decay nor dropout 0.3 closes the gap;
      early stopping is the effective regularizer at n = 500.

### 0.7 Run interface and results layout
- [x] One entry point: `python -m tabstruct.train --config configs/....yaml
      --dataset adult --n 500 --variant bn --seed 0`.
- [x] Each run writes `results/<stage>/<dataset>/n<n>/<variant>/seed<s>/` with
      `config.yaml`, `metrics.json`, `per_column_nll.npy`, `graph.json`, `samples.csv`.
      *Added (2026-11-02):* `train_per_column_nll.npy` `[n_train, d]` (row r = row r of the
      training split), so Stage 2 loss-based MI and per-row support/vulnerability analysis
      need no reruns.
      At the Phase 0 checkpoint only neural variants were implemented; BN baselines and
      SCSA were added in later phases.
- [x] `scripts/aggregate.py` collects all `metrics.json` into one `results/summary.csv`.

**Phase 0 done when:** mask test passes; full-prefix on Adult-500 trains, early-stops,
and reports a test NLL lower than the independent-marginals model.

*Status (2026-11-02): met.* Default hyperparameters, seed 0, 1 seed only (no CI yet),
test NLL in nats/row:

| | marginal | full_prefix | bn |
|---|---|---|---|
| Adult n=500 (fixed bins K=10, grid-selected hparams) | 17.38 | 13.37 | 14.05 |
| CHILD n=500 (true BN 12.17) | 17.20 | 12.68 | 12.72 |

CHILD used default hyperparameters. Adult history: 14.99 / 11.72 / 12.28 before the
capital-column fix, 15.64 / 12.34 / 12.85 after it (per-run bins, K = 5); NLL rises with
each change because the discrete space gets finer (more information per row), not
because models got worse. With fixed bins, seed 1 (reusing seed 0's hyperparameters)
gives 17.39 / 13.37 / 14.07, within 0.02 of seed 0.
Early stopping kicked in after 32–49 epochs. Adult test NLL was 0.3–0.45 nats/row above
val NLL for every variant. *Diagnosed (2026-11-02): not a shift between `adult.data` and
`adult.test`.* Under a Laplace-smoothed marginal model fit on train, `adult.test` and
16k unused `adult.data` rows differ by only 0.02 nats/row (n=500) and 0.004 (n=5000);
raw per-column TVD between the two files is ≤ 0.012. The gap comes from the small val
set (200 rows at n=500: val 14.70 vs 14.96 on both large held-out sets; at n=5000 with
1,250 val rows the gap disappears) plus the optimistic bias of early-stopping on val.
So val NLL is not a reliable estimate at small n; report test NLL only.

---

## Phase 1 — Stage 1: graph study, RQ1–RQ2 (Nov 3 – Nov 6)

- [x] Variants: `full_prefix`, `bn`, `random_dag × 5`, `true_dag` (bnlearn),
      `marginal` (empty graph, floor reference).
- [x] Grid: Adult × {500, 1k, 5k, full}; CHILD/INSURANCE/ALARM × {500, 1k, 5k};
      5 seeds each (seed changes the training subset, BN, random DAGs and init).
      Complete (2026-11-06): every (dataset, n, variant) has 5 seeds.
- [x] Classical baselines with likelihoods, on the same splits:
  - [x] BN with Laplace / BDeu-smoothed CPTs (pgmpy `BayesianEstimator`).
        `baselines/bn_cpt.py` counts CPTs with numpy (tested equal to pgmpy's
        `BayesianEstimator` to 1e-10). Smoothing (BDeu ess ∈ {0.1, 1, 10, 100} or K2/Laplace)
        is selected on val NLL in every run, since a fit takes milliseconds.
        Seed 0, n=500: Adult 14.04 (neural `bn` 14.05), CHILD 12.71 (neural `bn` 12.72,
        default hparams); CHILD n=5000: 12.28, excess 0.11. So the neural model with BN
        masks matches counting on the same graph.
  - [x] BN with HDP smoothing (Petitjean et al., 2018). Reference code is Java;
        if wrapping it is too costly, implement hierarchical back-off smoothing of
        each CPT row toward its parent-subset/marginal and document the substitution.
        Note: this baseline is conceptually close to SCSA (back-off by support), so it
        is important for the RQ4 story.
        *Substitution (2026-11-02), `baselines/bn_hdp.py`:* deterministic hierarchical
        Dirichlet back-off, not the Java Gibbs sampler. Each CPT is a tree over its
        parents (added in decreasing mutual information with the child, train only):
        level l is smoothed toward level l − 1 with one concentration per (column, level),
        marginal toward uniform. Differences from the paper: raw counts are passed up (no
        table counts), and concentrations are point estimates maximizing the leave-one-out
        log-likelihood of the training rows, not sampled. LOO alone drives a concentration
        to ~0 when a CPT row has no singletons (unseen values then cost a lot on test), so
        its lower bound ∈ {0.01, 0.3, 1, 2} is selected on val NLL, like `bn_cpt`'s ess.
        Seed 0 test NLL, `bn_cpt` → `bn_hdp`: Adult 500 14.042 → 14.041, 5k 13.131 → 13.122;
        CHILD 500 12.705 → 12.698, 5k equal; INSURANCE 500 14.404 → 14.367, 5k 13.273 → 13.272;
        ALARM 500 11.450 → 11.493 (backing off to the marginal hurts ALARM's near-deterministic
        CPTs with rare parent configurations), 5k equal. Fits in seconds.
- [x] Analysis:
  - **RQ1:** `bn − full_prefix` test NLL, per (dataset, n), mean ± 95% CI over seeds.
  - **RQ2:** `bn − random_dag` (average over the 5 random DAGs per seed). If BN ≈ random,
        the gain is sparsity; if BN ≪ random, edges are informative. On bnlearn also
        compare `bn` vs `true_dag`.
  - Paired tests across seeds (Wilcoxon or paired bootstrap).
  - *Implemented (2026-11-03):* `eval/compare.py` + `scripts/make_figures.py` →
    `reports/tables/stage1_{variants,comparisons}.csv`. Paired per-seed differences,
    t-CI, Wilcoxon (two-sided; with 5 seeds its minimum is 0.0625, so read the CI and the
    count of seeds favouring each side). `random_dag_<k>` averaged within a seed.
  - *Results, n ∈ {500, 1k}, 5 seeds (n ≥ 5k still running):* **RQ1 is negative** —
    `bn − full_prefix` > 0 everywhere: Adult +0.70 ± 0.03 (n=500) / +0.52 ± 0.12 (1k);
    INSURANCE +0.37 / +0.17; CHILD +0.07 / ≈0; ALARM +0.14 / ≈0 (CI crosses 0).
    **RQ2: edges are informative, sparsity alone hurts** — `bn − random_dag` −2 to −7,
    `random_dag − full_prefix` +3 to +7.5 (5/5 seeds). Why BN loses: `bn − true_dag`
    +0.19 to +0.90 (the BIC-learned BN misses true edges at small n; Adult-500's BN has 7
    of 14 columns without parents), while `true_dag − full_prefix_trueorder` is −0.11 to
    −0.48 (5/5): correct sparse structure does beat the full prefix. Ranking:
    true_dag < full_prefix < bn ≪ random_dag. `bn ≈ bn_cpt` (within 0.03): the neural
    model matches counting on the same graph, so this is the graph, not training.
  - *Results, full grid, 5 seeds (2026-11-06), mean ± 95% CI (seeds favouring a):*
    **RQ1 stays negative at n ≥ 5k, no crossover.** `bn − full_prefix`: Adult +0.60 ± 0.06
    (5k) / +0.44 ± 0.04 (full), 0/5; CHILD 5k −0.01 ± 0.05 (tie); INSURANCE 5k
    +0.17 ± 0.08 (0/5); ALARM 5k +0.07 ± 0.02 (0/5). The bnlearn gap shrinks with n but
    does not reverse. **RQ2 does not shrink with n:** `bn − random_dag` −2.2 to −2.9 (Adult),
    −3.1 (CHILD), −5.6 (INSURANCE), −7.4 (ALARM) at every n, 5/5. **Structure-learning
    error closes with n:** `bn − true_dag` n = 500 → 1k → 5k: CHILD +0.37 → +0.19 → +0.05,
    INSURANCE +0.90 → +0.48 → +0.28, ALARM +0.77 → +0.33 → +0.12. `true_dag −
    full_prefix_trueorder` is negative at every n (5/5) but shrinks to −0.02 to −0.09 at 5k:
    correct sparsity matters most at small n. At 5k, excess test NLL over the true BN is
    0.04 / 0.07 / 0.06 (`true_dag`, CHILD / INSURANCE / ALARM). `bn − bn_cpt` ≤ 0.03 and
    `bn_hdp − bn_cpt` ≤ 0.05 everywhere. Train − test NLL gap at n = 500: `full_prefix`
    0.64–1.27, `bn` 0.13–0.54; at 5k: 0.09–0.22 vs ≤ 0.03.
- [x] Figure: NLL vs n, one line per variant, per dataset (`stage1_nll_vs_n.{pdf,png}`).

## Phase 2 — Stage 2: support analysis, RQ3 (Nov 5 – Nov 8)

- [x] `support.py`: for each column j and conditioning set C(j), count training rows
      that match `x_{C(j)}` (hash tuples → counts). Training rows use leave-one-out
      counts (subtract 1). Unit-test against a brute-force count.
      Full prefix on 22k rows × 37 columns takes ~3 s.
- [x] Buckets on `s_{j,1}` (support under **BN parents**, same buckets for every graph):
      zero (0), low (1–4), medium (5–19), high (≥20). Fix thresholds now; do not tune.
- [x] For every test row × column: assign bucket, then average per-column NLL per
      (bucket, variant). Plot NLL by bucket with one bar per variant.
      *Implemented (2026-11-03):* `eval/support_analysis.py` + `scripts/analyze_support.py`
      rebuild each (dataset, n, seed)'s splits from the `bn` run's `config.yaml`, map every
      variant's per-column NLL to original column order, and write
      `results/stage2/<support>/` (per-seed tables, paired `bucket_comparisons.csv`,
      train/test `generalization_gap.csv`). The figure shows the paired difference
      `bn − full_prefix` per bucket (one bar per n) rather than raw NLL bars per variant:
      buckets mix columns, so the paired difference on the same cells is the readable
      quantity; raw per-variant NLL is in `cells.csv`.
      *Protocol addition (2026-11-03): secondary view bucketed on full-prefix support
      `s_{j,2}` (`--support full_prefix`).* The learned BN at small n is so sparse that
      almost every cell has high `s_{j,1}` (Adult-500 seed 0: 0 zero-support test cells,
      97% high), so `s_{j,1}` buckets barely resolve anything on Adult. Under `s_{j,2}`
      the Adult-500 cells split 32 / 18 / 11 / 39%. The `s_{j,1}` view stays the primary,
      pre-registered analysis; thresholds unchanged.
- [x] Vulnerability: Meeus et al. (2023) score = mean cosine distance of a training
      row to its k = 5 nearest training neighbours (one-hot encoding).
      Spearman correlation between each training row's `min_j s_{j,1}` and its score.
      (`eval/privacy.vulnerability_scores`, tested against sklearn cosine distances.)
- [x] Optional cheap MI signal for likelihood models: per-row loss-based MI
      (train vs. held-out NLL) by bucket, before DOMIAS is ready.
      AUC of training rows (members) vs test rows (non-members) scored by −row NLL,
      per row bucket of `min_j s_{j,1}` (training rows LOO). Under `s_{j,2}` the row
      minimum is almost always 0, so that view's row-level MI is degenerate.
- [x] Run on the Stage 1 grid and fill in the go/no-go below.
      *Results (2026-11-06), full Stage 1 grid, 5 seeds; per-cell NLL differences
      (nats per test cell), mean ± 95% CI:*
  - **`s_{j,1}`: BN wins where parent support is low, full prefix wins in high.**
    ≥ 97% of test cells are high (≥ 20). Cells per seed below 20 at n ≤ 1k: zero 10–100,
    low 37–640, medium 1,250–6,800 (1–3% of cells); at 5k, ≤ 740 (< 0.3%). Medium
    (5–19), well powered: `bn − full_prefix` −0.02 to −0.07, mostly 4–5/5 seeds (e.g.
    INSURANCE-1k −0.053 ± 0.027, 5/5). Low: same direction on ALARM / INSURANCE / Adult
    (−0.11 to −0.87, wide CIs); CHILD low is positive but has only 37–87 cells. High:
    full prefix wins slightly (Adult +0.04 to +0.05, bnlearn +0.00 to +0.015, 0/5).
    Because the low-support cells are rare, the row-level ranking does not change.
  - **`s_{j,2}` buckets spread out** (zero 18–52% of cells). `bn − full_prefix` is
    positive in every bucket on Adult and largest where full-prefix support is zero
    (+0.05 to +0.08 in zero/low/medium vs +0.01 to +0.02 in high, 0/5); ≈ 0 in every
    bucket on bnlearn (|diff| ≤ 0.02). The neural full-prefix model does not degrade on
    unseen prefixes the way a count table would. Not a contradiction of the `s_{j,1}` view:
    the prefix contains the parents, so `s_{j,2} ≤ s_{j,1}`, and low-`s_{j,1}` cells are a
    small subset of low-`s_{j,2}` cells. A rare *parent configuration* calls for back-off;
    an unseen prefix alone does not, so the SCSA gate should rely mainly on `s_{j,1}`.
    `true_dag − full_prefix_trueorder` wins
    in every bucket (5/5), slightly more in zero (ALARM-500 −0.025 vs −0.005 in high), but
    the per-cell effect is small.
  - **Vulnerability:** Spearman(row `min_j s_{j,1}`, Meeus score) −0.45 to −0.74, CI
    ≤ ±0.11, every (dataset, n); −0.26 to −0.87 under `s_{j,2}`. Caveat: both measure how
    isolated a row is among training rows, so part of this correlation holds by construction.
  - **Loss-based MI by `s_{j,1}` row bucket:** AUC rises as support falls. `full_prefix`:
    medium 0.53–0.67 vs high 0.50–0.59; `bn`: medium 0.50–0.60 vs high 0.49–0.52. Zero/low
    buckets hold 0–44 members per seed, so their AUCs (up to 0.75–1.0) have CIs of
    ±0.1 to ±0.8. `full_prefix` has higher MI AUC than `bn` in every bucket at n ≤ 1k
    (e.g. Adult-500 high 0.59 vs 0.52), in line with its 2–4× larger train − test gap.
  - **Go/no-go (2026-11-06): go, SCSA is the headline, motivated by privacy.** Condition 1
    holds in the pre-registered `s_{j,1}` view (BN wins in medium/low, full prefix in high,
    mainly at n ≤ 1k); condition 2 holds (vulnerability and MI rise as support falls).
    Because low-`s_{j,1}` cells are 1–3% of cells, SCSA's expected NLL gain is small; the
    case for it is privacy. Full prefix wins NLL but has a 2–4× larger train − test gap and
    higher MI AUC, and the rows at risk are the low-support ones, exactly where BN
    conditionals are also better. RQ4 framing: route low-support cells to BN/marginal
    conditionals to lower MI risk (DOMIAS, loss-based) at no or small NLL cost versus full
    prefix. The controlled graph study (RQ1–RQ2) stays as the first contribution.

## Mid-term report (due ~Nov 9)

Contents: problem, setup, Stage 1 table + NLL-vs-n figure, Stage 2 bucket figure,
correlation result, and the SCSA plan.

**Go/no-go for SCSA as the main contribution** — make it the headline if both hold:
1. The full-prefix vs BN gap is concentrated in specific support buckets (e.g. BN wins
   in zero/low, full-prefix wins or ties in high), and
2. Low support is associated with higher vulnerability or loss-based MI risk.

Otherwise, make the controlled graph study (sparsity vs knowledge × support) the main
contribution and present SCSA as an exploratory extension.

---

## Phase 3 — Stage 3: SCSA, RQ4 (Nov 10 – Nov 23)

**Status (2026-11-30):** The corrected Stage 3 grid is complete on DataHub. It covers five variants (`scsa`, `scsa_const_gate`, `scsa_two_comp`, `scsa_hard_backoff`, `scsa_no_loo`), five seeds, Adult n={500, 1000, 5000, full}, and CHILD/INSURANCE/ALARM n={500, 1000, 5000}. The corrected `results/stage3/` directory contains 325 metrics and 321 checkpoints; the final resumed job reported 280/280 runs succeeded, with no failed training logs. The earlier results using the incorrect evaluation protocol remain in `results/stage3_pre_loo_fix_20261130/` and are not included below. Detailed run outputs remain on DataHub/local storage and are gitignored; this tracked summary is the shareable record.

The grid runner's `--skip-existing` skips completed runs with `metrics.json`. SCSA training also writes `scsa_resume.pt` atomically after each epoch, so restarting the same grid resumes the active hyperparameter candidate from its next epoch and continues remaining candidates. Checkpoints include optimizer, early-stopping and search state, plus random-number state. A checkpoint is validated against the run configuration before it is loaded. The checkpoint lives beside that run's outputs on DataHub; it survives pod replacement as long as the persistent course workspace is used.

SMOTE, TVAE, and the DOMIAS evaluation pipeline have since been implemented for Stage 4;
their runs and analysis remain pending.

**Protocol fix (2026-11-28): SCSA training-row NLL uses raw support.** SCSA still trains
with leave-one-out support (invariant 5). But every evaluation now feeds the gate raw
training counts, including the evaluation of training rows for `train_per_column_nll.npy` and
`nll_train`. The released model cannot tell members from non-members. So a member's
likelihood, as a loss-based MI attacker sees it, uses counts that include the member
itself: a unique member has `s = 1`, not 0. Before the fix, members were scored with LOO
support. That made them look like non-members and understated SCSA's loss-based MI risk
relative to `scsa_no_loo`. Training, validation selection, test NLL and samples, and so
DOMIAS, are unchanged. Only training-row NLL is affected. Stage 3 runs made before
this fix must be rerun for their training-row NLL.
`metrics.json` now records `scsa_train_support` and `scsa_eval_support`.
Support buckets for training rows are still assigned with LOO counts.

**Added outputs (2026-11-28), so evaluation can be redone without retraining:**
- SCSA runs save `model.pt`, the selected model (best hyperparameters, best validation
  epoch). `graph.json`, `config.yaml` and `hparams` rebuild it.
- `metrics.json` has `scsa_gate_by_support[split][bn|full_prefix][bucket]`. It holds the
  mean gate weights and the cell count per fixed support bucket. It covers test rows and
  training rows, both with raw support.

Run the corrected Stage 3 grid in a clean output directory: earlier SCSA results lack
`scsa_train_support`, and `--skip-existing` would keep them. The earlier outputs are
preserved under `results/stage3_pre_loo_fix_20261130/` for reference.

### 3.1 Model
- [x] Three components share backbone weights and differ only in masks:
      `C1 = BN parents`, `C2 = full prefix`, `C3 = ∅ (marginal)`.
      Implementation: the shared backbone is evaluated once per mask.
- [x] Gate `g_φ`: small MLP (per-column embedding + `u_j = [log(1+s_{j,1}), log(1+s_{j,2})]`)
      → softmax over 3 components → `π_j`.
- [x] Loss: `−Σ_j log Σ_r π_{j,r} p_r(x_j | x_{C_r(j)})` computed with `logsumexp`.
      Add an auxiliary term `λ · mean_r NLL_r` (λ ≈ 0.1) so every component stays a good
      model even when the gate rarely selects it.
- [x] **Training rows must use leave-one-out support.** Without it, every training row
      looks supported under the full prefix, the gate learns to trust it, and SCSA
      memorizes exactly the rows it is meant to protect.
- [x] Sampling: compute supports on the fly from the training-count tables as each
      column is generated.

### 3.2 Ablations
- [x] Gate input = constant (learned global mixture, no support) → tests whether
      *support* drives the benefit.
- [x] Two-component gate {BN, full} without the marginal.
- [x] Hard back-off rule (full if `s_{j,2} ≥ τ`, else BN if `s_{j,1} ≥ τ`, else marginal).
- [x] No-LOO support during training (expected to hurt privacy).
- [x] Inspect learned gate weights vs support: does the pattern match expectations?
      (Data logged as `scsa_gate_by_support` in each run's `metrics.json`; summary below.)

### 3.3 Membership-inference pipeline

**Implementation status (2026-11-30):** The reusable DOMIAS density-ratio, AUC/TPR, and
random/outlier target evaluation code is now in the Stage 4 pipeline. This section remains
incomplete until the pipeline runs on the experiment grid and results are aggregated.

- [ ] Targets: (a) **random** — 100 members + 100 non-members; (b) **outlier** — top
      members/non-members by vulnerability score. Non-members drawn from held-out data.
- [ ] DOMIAS (van Breugel et al., 2023): score = `p_G(x) / p_R(x)`, with `p_G` fit on
      synthetic samples and `p_R` fit on the reference set using the **same** density
      estimator. For discrete tables use a smoothed BN or KDE on one-hot encodings;
      cross-check one setting against `synthcity`'s DOMIAS implementation if feasible.
- [ ] Report **TPR @ 1% FPR** and AUC. At n = 500 the 1%-FPR point is very noisy: pool
      scores across seeds and report bootstrap CIs.

### 3.4 Corrected results and interpretation (2026-11-30)

The table reports paired test-NLL differences (ablation minus standard SCSA), averaged
over sizes and paired seeds within each dataset, in nats/row. Negative values favor the
ablation; positive values favor standard SCSA. Small differences are descriptive and do
not by themselves establish a meaningful improvement.

| Ablation minus standard SCSA | Adult | CHILD | INSURANCE | ALARM |
|---|---:|---:|---:|---:|
| Constant gate | +0.0036 | -0.0032 | +0.0048 | +0.0137 |
| Two components (no marginal) | -0.0071 | -0.0007 | -0.0152 | -0.0186 |
| Hard backoff | +0.6506 | +0.0907 | +0.3413 | +0.3095 |
| No LOO during training | -0.0003 | -0.0006 | -0.0002 | +0.0221 |

**Takeaways.** The constant gate and standard support-conditioned gate have nearly the
same test NLL, so these results do not establish an NLL benefit from conditioning the
gate on support. Removing the marginal component is slightly better on average, suggesting
that it may add little to likelihood. Hard backoff substantially worsens NLL. The no-LOO
ablation has little and inconsistent NLL effect; privacy must be evaluated separately.

For standard SCSA, pooled BN-parent-support buckets show full-prefix weight increasing
from 36% at zero support to 53% at high support, while marginal weight stays small (about
1 to 6%). When bucketed by full-prefix support, the full-prefix weight is not monotonic.
These are descriptive gate weights: the gate sees both support measures jointly, so this
does not by itself show a causal support effect.

**Direct SCSA-versus-full-prefix support analysis (2026-12-01).** Compared per-column test
NLL on the same test cells, grouped by BN-parent support, for all 40 matched groups at
n=500 and n=5,000 (four datasets × five seeds × two sizes). Within each seed, we averaged
cell NLL in each bucket and formed the paired difference `SCSA − full-prefix`; 95% t CIs
are over those seed-level differences. The detailed 30-row table, with per-dataset cell
counts, paired CIs, and mean SCSA gate weights, is
`reports/tables/scsa_support_comparison.csv`.

Equal-dataset averages show the main pattern; the per-dataset intervals in the CSV should
guide interpretation because support counts and effects vary substantially by dataset.
Negative NLL differences favor SCSA.

| n | BN-parent support | Mean cells per seed (across datasets) | Mean ΔNLL (SCSA − full-prefix) | Mean gate weights (BN / full-prefix / marginal) |
|---:|---|---:|---:|---:|
| 500 | Zero | 70 | +0.075 | 61% / 36% / 4% |
| 500 | Low (1–4) | 513 | −0.111 | 62% / 34% / 3% |
| 500 | Medium (5–19) | 3,823 | −0.047 | 59% / 38% / 3% |
| 500 | High (≥20) | 262,629 | −0.002 | 43% / 54% / 3% |
| 5,000 | Zero | 5 | Too sparse for a stable pooled estimate | 52% / 41% / 6% |
| 5,000 | Low (1–4) | 67 | −0.146 | 45% / 52% / 3% |
| 5,000 | Medium (5–19) | 352 | −0.023 | 53% / 46% / 1% |
| 5,000 | High (≥20) | 266,590 | ≈0.000 | 43% / 56% / 1% |

At n=500, paired CIs exclude zero in two of four datasets for both the low- and
medium-support buckets, and include zero for all four datasets in the high-support
bucket. At n=5,000, lower-support estimates remain sparse and mixed; high-support effects
are tiny and not consistently in SCSA's favor. The bucket-level evidence is therefore
consistent with SCSA helping on some low/medium-support cells while matching full-prefix
on the abundant high-support cells, but it is not a universal win. Zero-support cells at
n=5,000 are too rare for a reliable pooled conclusion. The gate's average weights follow
the intended direction overall—more BN weight at low support and more full-prefix weight
at high support—but dataset-level variation remains large.

Stage 3.3 DOMIAS privacy evaluation completed on DataHub on 2026-12-01 using the
updated exact-duplicate protocol. It scored 100 member and 100 non-member targets per
seed and run, with random and top-vulnerability (k=5) target groups. The complete grid
has 325/325 successful runs: five variants, five seeds, and 13 dataset/size settings
(Adult at n=500, 1,000, 5,000, and full; CHILD, INSURANCE, and ALARM at n=500, 1,000,
and 5,000). The run log records zero failures. The 65-row summary is
`reports/tables/stage3_mi_summary.csv`; raw metrics and DOMIAS scores are under
`results/stage3_mi/`.

The table gives a descriptive macro-average of pooled attack AUC across the 13
dataset/size settings. “All” includes every target; “unique” retains targets with no
other identical training row, using the same rule for members and non-members. AUC 0.5
is chance. TPR at 1% FPR is reported on all targets; unique-subset TPR is omitted because
there are fewer than one non-member per seed at that threshold. The summary CIs use 2,000 seed-cluster bootstrap draws.

| Variant | Random AUC (all) | Random AUC (unique) | High-vulnerability AUC (all) | High-vulnerability AUC (unique) | Random TPR@1% FPR (all) | High-vulnerability TPR@1% FPR (all) |
|---|---:|---:|---:|---:|---:|---:|
| SCSA | 0.529 | 0.532 | 0.559 | 0.559 | 0.0109 | 0.0145 |
| Constant gate | 0.532 | 0.534 | 0.560 | 0.560 | 0.0128 | 0.0162 |
| Two components (no marginal) | 0.532 | 0.531 | 0.561 | 0.561 | 0.0097 | 0.0145 |
| Hard backoff | 0.526 | 0.528 | 0.553 | 0.553 | 0.0106 | 0.0140 |
| No LOO during training | 0.532 | 0.534 | 0.557 | 0.557 | 0.0105 | 0.0154 |

Across the 13 settings, random targets had exact duplicates at mean rates of 15.4% for
members and 16.5% for non-members; the rate increases with sample size (for CHILD at
n=5000, 19.2% and 25.0%). The top-vulnerability targets were almost always unique. The
unique-target AUCs are very close to the all-target AUCs, so duplicate rows do not explain
the observed ranking signal. Random-target AUC is near chance, while high-vulnerability
AUC is only modestly higher (about 0.56); TPR at 1% FPR remains around 1–1.6%. Differences
between ablations are small and do not establish that any one variant is safer. Stage 3
is complete; the Stage 4 grid is complete (see Phase 4); final reporting remains.
## Phase 4 — Full experiments and baselines (completed 2026-12-01)

The complete Stage 4 grid ran on the DataHub medium GPU. The 220 missing Stage 1
source runs at n=500 were backfilled first; the existing n=5000 sources were reused.
Stage 4 then evaluated the saved Stage 1/3 samples and fit the SMOTE and TVAE baselines
for four datasets, n=500 and 5,000, and five seeds. All 740 tasks completed. The first
pass completed 700 tasks; after installing the declared `baselines` extra, the 40 TVAE
tasks completed on rerun while the other 700 reused their saved metrics. There are zero
Stage 4 error files. Per-run outputs are under `results/stage4/` (git-ignored).

The table below is a descriptive macro-average over datasets and seeds. Each learned
method and baseline averages 20 run records (four datasets × five seeds); the random-DAG
row averages its five DAG variants as well (100 records). TSTR targets are the fixed
schema targets listed under *TSTR targets* below. DOMIAS AUC is averaged over per-seed
AUCs; 0.5 is chance and higher values indicate more membership signal. These macro means
are for orientation, not a substitute for the per-dataset results or confidence intervals.

| n | Method | Mean TVD (lower is better) | TSTR accuracy (higher is better) | TSTR AUC (higher is better) | Random DOMIAS AUC (0.5 = chance) | High-vulnerability DOMIAS AUC (0.5 = chance) |
|---:|---|---:|---:|---:|---:|---:|
| 500 | SCSA | 0.0675 | 0.7843 | 0.8844 | 0.5597 | 0.5825 |
| 500 | Full-prefix | 0.0696 | 0.7852 | 0.8851 | 0.5594 | 0.5888 |
| 500 | Learned BN parents | 0.0698 | 0.7654 | 0.8780 | 0.5617 | 0.5885 |
| 500 | Random DAG (mean of five) | 0.0905 | 0.5490 | 0.6244 | 0.5131 | 0.5379 |
| 500 | SMOTE | 0.0703 | 0.7708 | 0.8770 | 0.5695 | 0.5837 |
| 500 | TVAE | 0.1078 | 0.7607 | 0.8698 | 0.5455 | 0.5690 |
| 5,000 | SCSA | 0.0306 | 0.8247 | 0.9187 | 0.5062 | 0.5427 |
| 5,000 | Full-prefix | 0.0285 | 0.8243 | 0.9183 | 0.5046 | 0.5572 |
| 5,000 | Learned BN parents | 0.0316 | 0.8122 | 0.9051 | 0.5039 | 0.5627 |
| 5,000 | Random DAG (mean of five) | 0.0586 | 0.6249 | 0.6989 | 0.5086 | 0.5324 |
| 5,000 | SMOTE | 0.0323 | 0.8187 | 0.9150 | 0.4996 | 0.5514 |
| 5,000 | TVAE | 0.0816 | 0.7830 | 0.8966 | 0.4952 | 0.5245 |

**Reading the results.** Larger training sets improved fidelity and TSTR utility across
these methods. SCSA, full-prefix, and learned BN were close on utility; random DAGs had
much weaker TSTR performance. SMOTE was competitive with the learned-structure models on
these macro averages, while TVAE had higher TVD and lower TSTR scores. Random-target
DOMIAS AUC moved from about 0.56 at n=500 to about 0.50 at n=5,000. High-vulnerability
AUC remained above chance (about 0.52–0.59), so the random-target result alone does not
show that membership risk is absent. Dataset-level variation and bootstrap intervals
should guide final claims.

The detailed 148-row table, including per-dataset means, five-seed confidence intervals,
and pooled DOMIAS confidence intervals, is `reports/tables/stage4_summary.csv`. A
descriptive equal-dataset comparison of SCSA minus full-prefix is:

| n | Test NLL difference (nats/row; lower is better) | TVD difference (lower is better) | TSTR accuracy difference (higher is better) | Random-target DOMIAS AUC difference (lower is safer) | High-vulnerability DOMIAS AUC difference (lower is safer) |
|---:|---:|---:|---:|---:|---:|
| 500 | -0.068 | -0.0022 | -0.0009 | +0.0002 | -0.0063 |
| 5,000 | -0.001 | +0.0021 | +0.0004 | +0.0016 | -0.0145 |

These are differences between macro-averaged per-seed AUCs (and equal-dataset averages
of the other metrics), not paired significance tests. The privacy pattern is mixed:
SCSA has slightly lower high-vulnerability AUC on average, especially at n=5,000, but
random-target AUC is effectively unchanged, and dataset-level signs vary. This is
limited evidence of a privacy–utility tradeoff, not proof that support conditioning
causes lower membership risk. The Stage 3 ablations reinforce that caution: the constant
gate has nearly the same NLL and similar DOMIAS scores as SCSA, so the current results do
not establish that adaptive support-based gating is responsible for the small differences.

**Reproducibility note.** The 700 non-TVAE tasks were evaluated before installing
SDV, with pandas 3.1.1. The missing 40 TVAE tasks required SDV 1.39.0, which resolved
pandas to 2.3.3. The tables above combine both passes. They used the same saved splits,
integer-coded tables, and evaluation code, but a pandas-version difference remains. For
strict environment uniformity, rerun the full Stage 4 grid under the SDV-compatible
pandas 2.3.3 environment before final publication. This consistency rerun has not been
started.

The TSTR targets are Adult `income`, CHILD `Disease`, INSURANCE `AntiTheft`, and ALARM
`TPR`. TVD compares synthetic data with the held-out test table. DOMIAS uses the same
smoothed learned-BN density estimator for synthetic and fixed reference data, with
random and top-vulnerability member/non-member targets. The reference and test splits
are not used to fit the generator.

**Protocol fixes (2026-11-30), made before any Stage 4 grid run:**
- *Outlier MI targets.* Members were the top 100 of n training rows by vulnerability,
  and non-members the top 100 of all 10,000 test rows. The top of the larger pool is far
  more isolated. So a generator that never saw `train` (fresh true-BN samples) still got
  outlier DOMIAS AUC 0.65–0.71 on INSURANCE n=500. Now both groups come from seeded
  random candidate pools of equal size m = min(n_train, n_test)
  (`privacy.select_membership_targets`). Re-checked with 12 seeds of that null
  generator, outlier AUC is 0.49–0.51 (CHILD n=500/5000, INSURANCE n=500). Random
  targets are unchanged.
- *TSTR AUC definition.* AUC used to switch between binary, multiclass and unavailable
  depending on which target classes a generator's samples contained. It is now fixed by
  the target's schema cardinality K: probabilities are padded to K classes; K=2 gives
  binary AUC of class 1; K>2 gives one-vs-rest AUC weighted by test support. A
  single-class synthetic target is scored as a constant predictor (AUC 0.5) instead of
  being dropped. `tstr_n_classes` and `tstr_n_synth_classes` are logged.
- *TVAE batch size.* With SDV's default batch of 500, n=500 gets one gradient step per
  epoch (300 in total). The batch is now min(500, ceil(n/10)), giving 10 steps per epoch
  for every n ≤ 5000. The resolved settings are saved as `baseline_settings` in
  `metrics.json`.
- *DOMIAS cardinalities.* The BN density estimators now use the schema cardinalities.
  Before, they used cardinalities inferred from the observed codes, which changed the
  BDeu pseudo-counts per generator.
- `summarize_stage4.py` now matches the `results/stage4/<dataset>/n<n>/<variant>/seed<s>/`
  layout. It previously found no runs.
- *Exact-duplicate MI targets (reporting only; main metric unchanged).* Some random
  non-members equal a training row exactly: on CHILD about 5–6% at n=500 and 22% at
  n=5000. No attack that sees only row values can separate them from members, so they
  cap the attainable AUC (about 1 − p/2) and make it fall with n for reasons unrelated
  to the generator. `domias_random` / `domias_outlier` still use **all** targets. Each
  now also logs `dup_rate_member` / `dup_rate_nonmember`: the fraction of targets with
  another identical training row (leave-one-out for members). A secondary
  `domias_<mode>_unique` AUC uses only targets with no such row, and the same rule
  applies to members and non-members. Dropping only duplicated non-members would leave
  them rarer than members, and a frequency-only attack would then reach AUC ≈ 0.8 under
  the null (`test_unique_subset_rule_is_symmetric_under_null`). Only AUC is reported
  for the unique subset (after filtering, 1% FPR is under one non-member per seed).
  Any cross-n or cross-dataset MI comparison, and the RQ3 support analysis, must be
  checked on the unique subset.
- *Stage 4 runner.* (a) A run is skipped only if its `metrics.json` holds every metric
  of the current mode, recorded as `eval_mode`. Previously, any existing `metrics.json`
  was skipped, so a `--privacy-only` run silently blocked TVD/TSTR. (b) The mode comes
  from `eval.privacy_only` in the config (`stage3_mi.yaml` sets it). A config without
  `tstr_targets` now fails with a clear message instead of `KeyError`. (c) Only source
  variants listed in `expected_sources` are evaluated, and the runner refuses to start
  if two tasks would write the same output dir. `smote`/`tvae` were removed from
  `stage3.yaml`: they were never implemented in `train.py`, and Stage 4 fits them.
  (d) Each output dir now also saves its resolved `config.yaml`.
- *TSTR targets.* The proposed ALARM `ANAPHYLAXIS` had a 1% positive rate: about 5
  positives at n=500, majority-class accuracy 0.990, and the Bayes-optimal accuracy was
  no higher than that. INSURANCE `PropCost` had a smallest class of 1.7% (about 8 rows at
  n=500) and weak signal: Bayes-optimal accuracy 0.720 against a majority-class accuracy
  of 0.563. Both are replaced. Targets were chosen using only the ground-truth networks:
  exact marginals from variable elimination, plus Bayes-optimal p(y | all other columns)
  on a fresh 50k forward sample (seed 20261130, not SPLIT_SEED or a run seed). No
  test, reference or training data was used. Criteria: smallest class ≥ 10%;
  Bayes-optimal accuracy well above both the majority class and the best single-feature
  predictor, so that the target depends on several columns.

  | Target | K | Class probabilities | Majority acc | Best single-feature acc | Bayes acc | Bayes AUC | Markov blanket size |
  |---|---|---|---|---|---|---|---|
  | ALARM `TPR` | 3 | .307/.396/.297 | .396 | .597 | .727 | .881 | 7 |
  | CHILD `Disease` (kept) | 6 | .048/.333/.291/.226/.051/.051 | .333 | .563 | .890 | .984 | 8 |
  | INSURANCE `AntiTheft` | 2 | .419/.581 | .581 | .810 | .890 | .942 | 5 |

  Rejected alternatives: ALARM `HYPOVOLEMIA` (the single feature `LVEDVOLUME` already
  reaches Bayes accuracy), ALARM `BP`, INSURANCE `DrivQuality`. `Disease` is kept
  although three of its classes are about 5% each (about 24 rows at n=500): weighted
  one-vs-rest AUC gives these classes little weight. Report TSTR accuracy next to its
  majority-class baseline.

- [x] Non-likelihood baselines on the same discretized tables: SMOTE and TVAE ran for
  all four datasets, n=500/5,000, and five seeds. TabSyn was optional and was not run.
- [x] TVD, TSTR, and DOMIAS computed for the full Stage 4 grid; likelihood models also
  retain held-out NLL from their source runs.
- [x] Stage 4 comparison grid completed: 740/740 tasks, with five seeds per setting.
- [x] Macro summary and detailed per-dataset table added. The 148-row
  `reports/tables/stage4_summary.csv` was generated from the completed
  `results/stage4/` outputs with `scripts/summarize_stage4.py`.

## Plan change (2026-12-01): support gating dropped; structure selection added

**Decision (P0).** The proposal's RQ4 mechanism, support-conditioned gating, is not
supported by our results, and we no longer frame the method around it:
- NLL: SCSA beats full prefix at n=500 on 4/4 datasets (−0.01 to −0.12 nats/row), but
  `scsa_const_gate` (gate without support) matches it everywhere (3.4).
- White-box loss MI (paired, n=500): SCSA − full prefix −0.014 AUC [−0.021, −0.008],
  17/20 pairs, largest in low/medium-support rows (−0.036 / −0.031). But SCSA −
  constant gate is −0.003 [−0.007, +0.001], and no-LOO − SCSA ≈ 0.
- So the gains come from **mixing** BN and full-prefix conditionals, not from support.
  Report SCSA as a structural mixture; support gating and LOO are hypotheses we tested
  and rejected. The support analysis (RQ3) stays: it explains *where* mixing helps.
- Black-box DOMIAS (BN density) separates none of the variants, not even `bn` vs
  `full_prefix`, which loss MI separates in 42/42 pairs: privacy conclusions depend on
  the threat model.

**New experiment (P1): does a better-selected structure recover the true-DAG gain?**
Stage 1 found that the BIC-learned BN loses to full prefix while the true DAG wins, so
the loss is structure-learning error (BIC is too sparse at small n). A counting-proxy
check (bn_cpt, n=500, 3 seeds, unconstrained order) found that choosing the structure
score on validation NLL beats full prefix on CHILD / INSURANCE / ALARM (−0.2 to −0.45)
and cuts the Adult gap from +0.68 to +0.15. P1 tests this with the neural model.
- Variants (all restricted to the BIC BN's column order, so only conditioning sets
  differ from `full_prefix`, `bn` and SCSA; invariant 3):
  - `bn_bdeu`: hill climbing with the BDeu score, ess = 10 (pgmpy default, fixed in
    advance; needs no validation set).
  - `bn_val`: one graph per score in `structure.val_candidates` (BIC, AIC, BDeu ess 1
    and 10, K2) on train; keep the graph whose smoothed-CPT BN has the lowest val NLL
    (`structure/select.py`). Train and val only (invariant 4).
  - `bn_bdeu_cpt`, `bn_val_cpt`: counting BN on the same graph (neural-vs-counting check).
  - `metrics.json` records `structure_edges`, `structure_score` and, for `bn_val`, the
    whole `structure_search`.
- Grid: `configs/stage1_struct.yaml`, 4 datasets × n ∈ {500, 5000} × 5 seeds, written to
  `results/stage1/` (new variant dirs only). Then Stage 4 metrics and loss MI.
- Comparisons added: `bn_bdeu|bn_val − full_prefix`, `bn_val − bn`, `bn_val − true_dag`,
  `bn_val − bn_val_cpt` (Stage 1 tables); `bn_val − scsa` too (MI tables).
- Order-constraint check (counting proxy, n=500, seeds 0–2, test NLL): restricting the
  search to the BIC order costs part of the gain but keeps the bnlearn wins. `bn_val`
  in BIC order vs neural `full_prefix` (5 seeds): CHILD 12.58 vs 12.67, INSURANCE 13.79
  vs 13.96, ALARM 11.01 vs 11.34; Adult 13.72 vs 13.36 (unconstrained order: 12.47 /
  13.64 / 10.90 / 13.51). If the neural grid confirms this, a free-order `bn_val` with a
  matched `full_prefix` in its order (like `true_dag` / `full_prefix_trueorder`) is the
  natural follow-up; not implemented yet.
- [x] Run the Stage 1 grid (`configs/stage1_struct.yaml`) on DataHub; NLL recorded below.
- [ ] Run Stage 4 and loss MI / paired DOMIAS for the new variants on DataHub; record here.
- Key questions: does `bn_val` beat full prefix on NLL (RQ1 flips)? Does a denser,
  better BN keep BN's lower loss-MI AUC, or is there a structure-accuracy vs privacy
  tradeoff? If time allows (P3): constant-gate mixture with the `bn_val` graph.

### P1 results: test NLL (recorded 2026-12-01)

Source: `reports/tables/stage1_comparisons.csv` and `stage1_variants.csv` (4 datasets ×
n ∈ {500, 5000} × 5 seeds). Paired differences in nats/row, mean ± 95% t-CI half-width
over seeds, then the number of seeds where the first variant is better. With 5 seeds the
smallest two-sided Wilcoxon p is 0.0625, so "5/5 and CI excludes 0" is the strongest
evidence available; do not report p < 0.05.

| `bn_val − full_prefix` | n=500 | n=5000 |
|---|---|---|
| CHILD | −0.137 ± 0.066 (5/5) | −0.035 ± 0.006 (5/5) |
| ALARM | −0.319 ± 0.106 (5/5) | −0.009 ± 0.012 (4/5) |
| INSURANCE | −0.133 ± 0.144 (4/5) | +0.053 ± 0.057 (0/5) |
| Adult | +0.318 ± 0.080 (0/5) | +0.303 ± 0.038 (0/5) |

For reference, the BIC `bn − full_prefix` was +0.07 / +0.14 / +0.37 / +0.70 at n=500
(CHILD / ALARM / INSURANCE / Adult) and won nowhere.

- **RQ1 depends on the structure learner.** With a BDeu or validation-selected graph,
  BN conditioning beats full prefix on CHILD and ALARM at n=500 (and on CHILD at 5000);
  INSURANCE n=500 points the same way but the CI includes 0. At n=5000 the gap closes
  (ALARM a tie, INSURANCE slightly favours full prefix). Adult still loses, but the gap
  halves (+0.70 → +0.32 at n=500, +0.59 → +0.30 at n=5000).
- **The BIC graph was the problem.** `bn_val − bn` is negative in 8/8 settings (5/5 seeds
  in 7, 4/5 in CHILD n=5000): −0.20 to −0.51 at n=500, −0.03 to −0.29 at n=5000.
- **About half of the true-DAG gap is recovered.** `bn_val` still loses to `true_dag`
  (0/5 everywhere: +0.16 to +0.39 at n=500, +0.02 to +0.17 at n=5000). The fraction of
  the BIC `bn − true_dag` gap that `bn_val` closes is 55–64% on CHILD and ALARM at both n
  and on INSURANCE at n=500, 41% on INSURANCE at n=5000.
- **Validation selection adds little over BDeu.** `bn_bdeu` and `bn_val` agree within
  0.02 nats/row except Adult n=5000 (12.94 vs 12.86). The gain comes from moving off
  BIC; BDeu (fixed ess = 10, no validation set) is the simpler method to report.
- **Neural ≈ counting on the same graph.** `bn_val − bn_val_cpt` is within ±0.06: neural
  better on Adult (−0.05 / −0.06, 5/5), counting slightly better on the bnlearn sets at
  n=5000 (+0.01 to +0.02, 0/5). The gain is from the structure, not the Transformer.
- **Matches the counting-proxy prediction** above (BIC-order `bn_val` CHILD 12.58,
  INSURANCE 13.79, ALARM 11.01, Adult 13.72; neural: 12.54, 13.80, 11.03, 13.68).
- **Open:** Adult has no true DAG and all these variants use the BIC BN's column order,
  so part of the remaining Adult gap may be order. The free-order `bn_val` + matched
  `full_prefix` control remains the follow-up. The privacy half of P1 (does the denser
  graph keep BN's lower loss-MI AUC?) waits on the Stage 4 / MI runs.

## Phase 5 — Final report and presentation (Dec 1 – Dec 12)

- [x] Record the Stage 4 macro results and completion status in this plan.
- [x] Generate `reports/tables/stage4_summary.csv` with per-dataset means and intervals.
- [x] Compare SCSA and full-prefix per test cell by BN-parent support, with paired seed CIs
  and gate weights in `reports/tables/scsa_support_comparison.csv`.
- [x] **Paired MI analyses completed on DataHub (2026-12-01).** These analyses read saved
  outputs only (no retraining); code is in `eval/paired_mi.py`, with the runners in
  `scripts/analyze_loss_mi.py` and `scripts/analyze_domias_paired.py`.
  - `scripts/analyze_loss_mi.py`: white-box loss-based MI on the Stage 1 and Stage 3 runs.
    Members are all training rows and non-members all test rows, scored by -row NLL.
    Cells are subset {all, unique} × row bucket of min_j s_{j,1}, with members
    leave-one-out as in Stage 2. The run covered 42 paired (dataset, n, seed) groups.
    Twenty-three additional groups were skipped because the Stage 1 BN run lacked the
    NLL arrays needed to define the paired reference (19 n=1,000 groups, plus Adult
    full seeds 1–4); see `reports/tables/loss_mi_skipped.txt`. SCSA runs without
    `scsa_eval_support: raw` are also skipped. Output:
    `reports/tables/loss_mi_paired.csv` (per-seed detail remains in git-ignored
    `results/analysis/loss_mi/`). For all rows pooled across settings, SCSA loss-AUC was
    0.5285 versus 0.5359 for full-prefix (difference −0.0073, 95% CI [−0.0110, −0.0037],
    SCSA lower in 32/42 pairs). SCSA versus BN was +0.0204 [0.0134, 0.0274], while SCSA
    versus the constant gate was −0.0014 [−0.0033, 0.0005]. Thus SCSA showed less
    loss-based signal than full-prefix but more than BN; the difference from the
    constant gate was inconclusive.
  - `scripts/analyze_domias_paired.py`: paired DOMIAS from saved `domias_scores.json`
    (`--stage stage4`; `--stage stage3_mi` for the ablations at every n). It checks that
    variants share their targets. Stage 4 covered 40 paired groups; Stage 3.3 covered 65.
    Outputs: `reports/tables/domias_paired_stage4.csv` and
    `reports/tables/domias_paired_stage3_mi.csv`. In Stage 4, SCSA minus full-prefix
    DOMIAS AUC was +0.0009 [−0.0123, 0.0141] for random targets and −0.0104
    [−0.0215, 0.0007] for high-vulnerability targets; both CIs include zero. In Stage
    3.3, SCSA minus constant-gate AUC was −0.0027 [−0.0081, 0.0028] for random targets
    and −0.0014 [−0.0069, 0.0040] for high-vulnerability targets; both are inconclusive.
  - Both report, per comparison a - b (negative = a leaks less): the mean AUC difference,
    a 95% t-CI over seeds (primary), the number of seeds where a is lower, a Wilcoxon p,
    and a hierarchical bootstrap CI (resampling seeds, then rows). The bootstrap is
    secondary because a cluster bootstrap over 5 seeds is optimistic. `dataset = ALL`
    rows pool the seed-level differences over all (dataset, n). TPR@1%FPR is paired too;
    it is left empty for cells with fewer than 100 non-members.
- [ ] Format manuscript-ready per-model × dataset tables for NLL, TVD, TSTR, and DOMIAS;
  keep the Stage 4 environment-version caveat visible.
- [ ] Generate final figures: NLL vs n; NLL by support bucket; fidelity–privacy scatter;
  gate weights vs support.
- [ ] Discuss limitations: discretization, single column order, DOMIAS noise at small n,
  and the Stage 4 pandas-version difference; decide whether the uniform-environment rerun
  is needed before finalizing claims.
- [ ] Finish slides/report, clean the README, and pin the environment/reproduction commands.

---

## Key risks and mitigations

| Risk | Mitigation |
|---|---|
| Mask leaks information across layers | Two-stream design + invariance unit test (Phase 0.5) |
| Column-order confound between variants | Same topological order for full/BN/random; matched full-prefix control for true DAG |
| "BN helps" is really "full-prefix under-regularized" | Per-variant hyperparameter grid incl. dropout/weight decay |
| HDP baseline hard to reproduce | Hierarchical back-off substitute, documented |
| DOMIAS unstable at n = 500 | Pool across seeds, report AUC + bootstrap CIs, add loss-based MI |
| Falling further behind schedule | Cut order: TabSyn → INSURANCE → n = full for Adult → extra ablations |
