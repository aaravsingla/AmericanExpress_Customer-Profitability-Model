# Phase 1-5 Summary

This document summarizes what was done in Phases 1 through 5, what outputs were produced, what results were observed, and what inferences were made at each step. It is intended to be a concise but complete handoff for continuing the competition work.

---

## Overall Objective

The competition requires ranking 500,000 cardmembers by estimated profitability, without being given the true target formula. Because the exact profitability label is hidden, the strategy across Phases 1-5 was to reverse-engineer a strong business-grounded scoring equation by combining:

- data integrity checks,
- feature profiling,
- missingness mechanism analysis,
- economic relationship analysis,
- customer segmentation,
- and profitability-led scoring design.

The core philosophy was:

1. Understand the dataset before modeling.
2. Treat missingness as signal, not just nuisance.
3. Map each feature to revenue, cost, risk, and relationship depth.
4. Build a robust profitability equation that generalizes to the hidden private leaderboard.

---

## Phase 1: Data Integrity and Schema Audit

### What we did

We audited the raw competition dataset to verify that it could be safely used for downstream analysis and scoring.

Main checks:

- validated dataset shape,
- checked `id` uniqueness and sequence,
- audited datatypes,
- examined missingness at the column and block level,
- detected value caps / winsorization,
- looked for anomalies like negatives and parsing issues.

### Files and outputs

- Script: `scripts/phase1_audit.py`
- Utility support: `src/load.py`, `src/eda.py`
- Report: `reports/data_audit.md`

### Key results

- Dataset shape: **500,000 rows**, **24 columns**, with **23 features** (`f1` to `f23`).
- `id` is clean:
  - 500,000 unique IDs,
  - no duplicates,
  - sequential from `0` to `499999`.
- The raw CSV had a **UTF-8 BOM** on the `id` column, which was fixed in `src/load.py`.
- All feature columns are numeric; no string parsing issues were found.
- **97.2% of rows have at least one missing value**, so missingness is normal in this dataset.
- All 23 features appear **upper-capped around p99**, which indicates the dataset was **winsorized before release**.
- `f7` is the only feature with negative values, which likely represent returns / credits / adjustments.

### Important structural missingness blocks found

- `f4`, `f21` missing together: rewards block
- `f6`-`f10` missing together: category spend block
- `f17`, `f18` mostly missing: lending block
- `f13`-`f16` missing together: benefits block
- `f23` extremely sparse: email-click block

### Inferences from Phase 1

1. The dataset is usable and internally consistent.
2. Missingness is not random noise; it is a structural property of the customer base.
3. Raw magnitudes cannot be trusted directly because winsorization compresses extreme values.
4. Rank-based or transformed features will be safer than raw-value scoring.
5. `f7` needs special handling because negative spend should not be interpreted the same as low spend.
6. The earliest modeling hypotheses were:
   - create flags from major missingness blocks,
   - avoid treating every missing value as literal zero without interpretation,
   - avoid direct use of raw capped values.

---

## Phase 2: Univariate Analysis

### What we did

We profiled every feature independently to understand its distribution, scale, sparsity, zero-inflation, skewness, and likely business meaning.

Main checks:

- summary statistics per feature,
- percent missing,
- percent zero,
- min / median / p95 / max,
- skewness and kurtosis,
- feature type classification,
- per-feature diagnostic plots,
- overall missingness matrix,
- overall Spearman correlation heatmap.

### Files and outputs

- Script: `scripts/phase2_univariate.py`
- Utility support: `src/eda.py`
- Report: `reports/univariate_report.md`
- Plots: `reports/plots/p2_*`

### Key results

#### Revenue-side features

- `f1` (average revolve balance):
  - **53.2% zeros**
  - median = 0
  - strong heavy tail
  - interpretation: a split between non-revolvers and revolvers

- `f5` (total spend):
  - only **1.27% missing**
  - median about **2166**
  - mean about **3465**
  - strong but manageable skew
  - likely one of the cleanest revenue signals

- `f6` / `f9` (airlines / lodging):
  - both premium travel categories
  - heavy-tailed and partially sparse
  - likely high-revenue but also high-reward-cost categories

- `f7` (other spend):
  - largest raw scale among category-like spend variables
  - includes negative values
  - likely captures a broad spend universe outside premium travel

- `f10` (dining):
  - lower zero rate than `f8` and `f9`
  - good engagement / lifestyle signal

#### Risk-side features

- `f2` (cancellation calls):
  - binary
  - **17.4%** positive
  - churn / servicing cost signal

- `f3` (collection-related cancellation calls):
  - binary
  - **10.9%** positive
  - more severe than `f2`

- `f11` (risk score):
  - bounded from 0 to about **0.326**
  - **33.2% exactly zero**
  - very skewed
  - natural candidate for a continuous risk penalty

#### Cost-side features

- `f4` (rewards points balance):
  - **51.45% missing**
  - when present, very large values
  - rewards liability / future cost

- `f21` (rewards redeemed):
  - **51.45% missing**
  - among present rows, many zeros but also very large values
  - realized rewards cost

- `f13` / `f14` / `f15` / `f16`:
  - all benefit-cost features
  - bounded and structured
  - direct cost signals with different scales

#### Relationship-depth features

- `f17` and `f18`:
  - over **58% / 62% missing**
  - when present, meaningful credit-line values
  - likely indicate the existence and depth of a lending relationship

- `f19`:
  - nearly complete
  - ranges from 1 to 4
  - supplementary-account depth signal

- `f20`:
  - simple binary-like relationship feature
  - likely weaker than `f19`

#### Engagement features

- `f12` (website logins):
  - only **5% missing**
  - good engagement proxy

- `f22` (email opens):
  - **18.9% missing**
  - moderate engagement proxy

- `f23` (email clicks):
  - **87.8% missing**
  - too sparse to trust broadly

### Important overall observations

- Most missing features:
  - `f23`, `f18`, `f17`, `f4`, `f21`
- Most zero-inflated features:
  - `f3`, `f2`, `f13`, `f14`, `f1`
- Most skewed features:
  - `f11`, `f3`, `f1`, `f9`, `f8`

### Inferences from Phase 2

1. `f5` is a strong primary revenue anchor.
2. `f1` is important, but its revenue meaning depends on risk.
3. `f3` is a severe adverse signal and should likely carry a heavy negative weight.
4. Rewards and benefits cannot be ignored because they represent real cost leakage.
5. `f23` is too sparse to be a primary signal.
6. Heavy skew and winsorization confirmed the need for rank-normalization or similar transformations.
7. Category spend and total spend both appear useful, but they clearly should not be naively merged.

---

## Phase 3: Missingness Mechanism Analysis

### What we did

We analyzed whether missing values were random or economically meaningful, then translated those findings into an imputation and feature-engineering policy.

Main checks:

- grouped exact co-missing blocks,
- analyzed cross-block co-missingness,
- compared customers with missing vs present data using always-available anchor features,
- tested whether zeros and missing values mean the same thing,
- proposed imputation rules,
- decided which missingness indicators should become explicit features.

### Files and outputs

- Script: `scripts/phase3_missingness.py`
- Utility support: `src/eda.py`
- Report: `reports/missingness_report.md`
- Plots: `reports/plots/p3_*`

### Key results

#### Core verdict

Most major missingness blocks are **MNAR** (Missing Not At Random), meaning the absence of data itself carries customer-information value.

#### Strongest block findings

- `f6`-`f10` category-spend block:
  - not equivalent to zero spend
  - when missing, `f3` jumps massively:
    - `0.00196` when present vs `0.463` when missing
    - about **+23,554%**
  - inference: this block strongly separates healthier vs structurally riskier / less trackable customers

- `f4`, `f21` rewards block:
  - missing customers spend less and have more cancellation/collection signals
  - `f5` mean: **3.97e+03 present vs 2.98e+03 missing**
  - inference: reward-program presence is a positive engagement/value signal

- `f17` lending block:
  - present customers have much deeper relationships
  - `f19` mean: **2.69 present vs 1.17 missing**
  - point-biserial with `f19`: about **-0.774**
  - inference: lender-status is one of the strongest structural signals in the dataset

- `f23` click data:
  - 87.79% missing
  - useful when present, but too sparse for broad scoring

#### Zeros vs missing are not the same

Examples:

- `f6` / `f10`: zero means observed non-spend; missing means category data absent
- `f21`: zero means rewards member who redeemed nothing; missing means likely no rewards account
- `f5`: zero means inactive spender; missing means data gap or closed account

### Imputation and feature-engineering decisions from Phase 3

- `f11` missing -> fill with population mean
- `f5` missing -> fill with median or zero; median chosen later in Phase 5
- `f4`, `f21` missing -> zero-fill
- `f13`-`f16` missing -> zero-fill
- `f12`, `f22`, `f23` missing -> zero-fill with caution for `f23`
- `f17`, `f18` missing -> zero-fill, but preserve original missingness as lender-status

### High-value missingness flags identified

- `is_lender`
- `has_rewards`
- `has_category_spend`

### Inferences from Phase 3

1. Missingness is a modeling asset, not just a cleaning issue.
2. A score that ignores missingness flags will likely miss a large part of the hidden target.
3. `is_lender` is especially powerful and should be explicitly modeled.
4. `has_rewards` and `has_category_spend` are also valuable, but secondary to `is_lender`.
5. We should not collapse observed zeros and structural missingness into the same meaning.

---

## Phase 4: Bivariate Structure and Customer Segmentation

### What we did

We analyzed how features relate to one another, which features are redundant, which economic relationships matter most, and whether distinct customer archetypes exist.

Main checks:

- tested whether total spend equals category spend sum,
- measured pairwise Spearman correlations,
- identified redundant features,
- explored key risk/revenue/cost relationships,
- performed customer segmentation with K-means,
- interpreted segment personas economically.

### Files and outputs

- Script: `scripts/phase4_bivariate.py`
- Report: `reports/bivariate_report.md`
- Plots: `reports/plots/p4_*`

### Key results

#### 1. `f5` is not the sum of `f6`-`f10`

- rows with both present: **380,164**
- Spearman(`f5`, category sum) = **0.0125**
- **88.44%** of rows have `f5 < category sum`

Inference:

- `f5` and category spends are not the same spend universe.
- Both should be used as separate signals.
- This was a major modeling decision.

#### 2. Major redundancy findings

- `f17` vs `f18`: **r = 0.9333**
  - near-duplicate
  - keep `f17`, drop `f18`

- `f17` vs `f19`: **r = 0.8311**
  - both reflect relationship depth

- Category features are highly correlated:
  - `f6` vs `f9`: **0.7893**
  - `f7` vs `f10`: **0.8031**
  - several others between about `0.64` and `0.80`

Inference:

- do not independently assign large full weights to every category variable,
- use `f5` as primary spend anchor,
- add selective category bonuses rather than naive additive stacking.

#### 3. Key economic relationships

- `f1` vs `f11`: **+0.5770**
  - revolvers are riskier
  - raw revolve cannot be rewarded without discounting for risk

- `f5` vs `f11`: **-0.0457**
  - slightly lower risk among higher spenders
  - supports positive spend weighting

- `f6` vs `f13`: **+0.2579**
  - premium travelers also consume expensive benefits
  - travel revenue and benefit cost must be modeled together

### Customer segmentation results

Five segments emerged:

- Segment 0: **Profitable Revolver** (9.8%)
- Segment 1: **High-Risk / Churner** (66.7%)
- Segment 2: **High-Risk / Churner** (4.5%)
- Segment 3: **Premium Traveller** (10.4%)
- Segment 4: **High-Risk / Churner** (8.6%)

Most important segment-level observations:

- Segment 0:
  - strong revolve,
  - good lend line,
  - relatively low risk,
  - high profitability potential

- Segment 3:
  - high travel and dining activity,
  - high lounge and airline-credit usage,
  - expensive but still attractive

- Segment 4:
  - `f11` around **0.28**
  - `f3` around **0.631**
  - low spend and weak economics
  - effectively catastrophic risk

### Inferences from Phase 4

1. `f5` and category spend must both be used, but separately.
2. `f18` should be dropped from the final score.
3. The relationship between revolve and risk is fundamental:
   - reward `f1` only via a risk-adjusted form.
4. Premium travel customers are valuable, but only after explicit cost deductions.
5. Segment-aware thinking is useful even if the final model is a single score.
6. Any winning equation must aggressively suppress high-risk / collection-heavy customers.

---

## Phase 5: Profitability Equation Design and Candidate Comparison

### What we did

We translated the findings from Phases 1-4 into explicit profitability equations, tested multiple variants, compared their top-20% selections, ran sensitivity analysis, and selected the strongest business-grounded candidate.

Main steps:

- engineered features using the Phase 3 imputation policy,
- created `is_lender`, `has_rewards`, and `has_category_spend`,
- clipped `f7` at zero for scoring,
- created risk-adjusted revolve: `f1 * (1 - f11)`,
- rank-normalized continuous features,
- built 5 scoring variants,
- compared top-20% overlaps,
- ran weight sensitivity tests,
- selected the final scoring equation.

### Files and outputs

- Script: `scripts/phase5_scoring.py`
- Report: `reports/phase5_scoring_report.md`
- Plots:
  - `reports/plots/p5_variant_overlap.png`
  - `reports/plots/p5_score_distributions.png`
  - `reports/plots/p5_sensitivity.png`
  - `reports/plots/p5_feature_importance.png`
- Output:
  - `outputs/top20_per_variant.csv`

### The 5 variants tested

1. `V1_spend_only`
   - spend-only baseline

2. `V2_spend_minus_costs`
   - spend minus rewards / benefits costs

3. `V3_risk_adjusted`
   - V2 plus revolve, lender, and risk/churn penalties

4. `V4_full_ledger`
   - revenue + relationship depth - costs - risk

5. `V5_full_flags`
   - V4 plus MNAR missingness flags
   - selected as the best variant

### Key quantitative results

#### Top-20% overlap between variants

- `V1` vs `V5`: **47.2%**
- `V4` vs `V5`: **70.3%**
- `V3` vs `V4`: **84.0%**

Interpretation:

- Adding costs, risk, and missingness changes the ranking dramatically.
- A naive spend-only solution would disagree with the final approach on more than half of the top-20%.
- The MNAR flags alone materially changed the ranking, which validates the Phase 3 work.

#### Robust-customer result

- Customers in all 5 top-20% sets: **34,853**
- Customers in any top-20% set: **173,536**

Interpretation:

- There is a core set of clearly strong customers.
- A large gray zone exists where the exact score design matters a lot.

#### Sensitivity analysis

Most fragile weights:

- `is_lender`: **12.7% sensitivity**
- `f5_rn`: **9.8%**
- `f11_rn`: **8.0%**
- `f1_risk_adj_rn`: **6.7%**
- `f13_rn`: **5.5%**
- `has_rewards`: **5.2%**

Most robust weights:

- `f3`: **0.1% sensitivity**
- `has_category_spend`: **0.3%**
- `f22_rn`: **1.0%**
- `f12_rn`: **1.6%**
- `f16_rn`: **1.8%**

Interpretation:

- `is_lender`, total spend, risk score, and risk-adjusted revolve are the most important tuning levers.
- `f3` is so clearly negative that changing its weight barely changes who stays in the top-20%; it is a stable penalty.

### Final recommended scoring design

Selected winner: **`V5_full_flags`**

Core structure:

- positive revenue signals:
  - `f5`
  - risk-adjusted `f1`
  - `f7` clipped at zero
  - `f6`, `f10`, `f9`
- positive relationship/engagement signals:
  - `f17`
  - `f19`
  - `f12`
  - `f22`
- positive MNAR flags:
  - `is_lender`
  - `has_rewards`
  - `has_category_spend`
- negative cost signals:
  - `f13`
  - `f21`
  - `f14`
  - `f15`
  - `f4`
  - `f16`
- negative risk/churn signals:
  - `f3`
  - `f11`
  - `f2`

### Features deliberately excluded

- `f18`
  - redundant with `f17`
- `f8`
  - adds category overweighting without enough extra value
- `f20`
  - weaker than `f19` for relationship depth
- `f23`
  - too sparse to be reliable at population scale

### Inferences from Phase 5

1. The best-performing business-grounded score is not spend-only; it is a net-profit style ledger.
2. Missingness flags materially improve the ranking and should stay in the final approach.
3. The final score should be rank-based, not raw-value based.
4. Risk must be modeled explicitly, especially via `f3`, `f11`, and the interaction with `f1`.
5. The lender relationship is one of the most valuable signals in the entire dataset.
6. Premium-travel behavior is valuable only after subtracting the associated benefits and rewards costs.

---

## Cross-Phase Summary of the Most Important Learnings

These were the biggest conclusions that survived all five phases:

1. **This is not a pure spend-ranking problem.**
   - Costs, risk, and structural customer type matter heavily.

2. **Missingness is one of the strongest hidden signals in the dataset.**
   - Especially lender-status, rewards-status, and category-spend-status.

3. **`f5` and category spend are different universes.**
   - We should use both, but never force one to explain the other.

4. **Revolve is only good when risk is controlled.**
   - Raw `f1` is misleading.
   - `f1 * (1 - f11)` is the correct business form.

5. **`f3` is a severe red flag.**
   - Customers with collection-related cancellation behavior should be strongly penalized.

6. **`f17` matters, `f18` does not add enough beyond it.**
   - Final model should keep `f17` and drop `f18`.

7. **High-value travelers are not automatically the most profitable.**
   - Their benefits and rewards costs are real and must be netted out.

8. **Rank-normalization is the right transformation for this competition.**
   - It handles skew, caps, and scale differences well.

---

## Final Status After Phase 5

### Completed

- Phase 1 audit completed
- Phase 2 univariate profiling completed
- Phase 3 missingness analysis completed
- Phase 4 relationship analysis and segmentation completed
- Phase 5 scoring design and comparison completed

### Best current score

Current best candidate: **`V5_full_flags`**

Why it is the current best:

- incorporates revenue,
- subtracts benefits and rewards costs,
- penalizes risk and churn,
- uses relationship-depth signals,
- explicitly captures MNAR missingness information,
- is grounded in the product economics described in the competition materials.

### Recommended next step

Proceed to **Phase 6**:

- generate the final ranked predictions using `V5_full_flags`,
- write them into the official submission template,
- complete the explanation sheet using the inferred profitability framework,
- then use leaderboard submissions strategically to calibrate the fragile weights:
  - `is_lender`
  - `f5`
  - `f11`
  - `f1_risk_adj`
  - `f13`
  - `has_rewards`

---

## Reference Reports

- `reports/data_audit.md`
- `reports/univariate_report.md`
- `reports/missingness_report.md`
- `reports/bivariate_report.md`
- `reports/phase5_scoring_report.md`

