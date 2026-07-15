# Progress Latest — AMEX Campus Challenge Round 1

**Purpose:** Single source of truth for everything attempted, every leaderboard result received, every inference drawn, and the current direction. Read this file top to bottom to get full context before continuing work.

**Competition:** American Express Campus Challenge 2026, Round 1 — "Measure Customer Profitability of Premier Product."
**Metric:** Top-20% overlap accuracy (your predicted top 100,000 IDs vs the hidden true top 100,000 IDs, out of 500,000 total).
**Leaderboard:** Public = 70% of data (live feedback). Private = 30% (hidden until Round 1 ends).
**Current submission budget:** Used so far: 3 (V1/V3/V5) + 15 (Phase A) + 5 (Phase B) + 5 (Phase C) + 12 (Phase D) + 11 (Phase E) + 9 (Phase F) + 9 (Phase G) = **69 used**. User reports 10-20 tries remain; Phase H is designed as a SEQUENTIAL protocol (upload one, decide, upload next) to spend the minimum.

---

## 1. Timeline of Approaches

### Stage 0 — Data Understanding (Phases 1-4 of EDA)

Before any scoring was attempted, we ran a full exploratory analysis:

- **Phase 1 (Data Audit):** 500,000 rows, 23 features (`f1`-`f23`). All features winsorized at p99. 97.2% of rows have at least one missing value. `f7` can be negative (returns/credits). BOM found and stripped from `id` column.
- **Phase 2 (Univariate):** Per-feature distributions, skew, zero-inflation. `f1` (revolve) is 53% zero. `f11` (risk score) is 33% zero. Category spends (`f6`-`f10`) are heavy-tailed.
- **Phase 3 (Missingness Mechanism):** All major missingness blocks (rewards `f4/f21`, lending `f17/f18`, category spend `f6-f10`, benefits `f13-f16`) are MNAR (missing not at random) — missingness itself carries information. Built hypothesis that `is_lender`, `has_rewards`, `has_category_spend` flags would be valuable.
- **Phase 4 (Bivariate + Segmentation):** `f5` (total spend) is NOT the sum of `f6-f10` (Spearman r=0.013 — different measurement universe). `f17`/`f18` are near-duplicates (r=0.933). `f1`/`f11` are correlated (r=0.577 — revolvers are riskier). K-means found 5 segments, 3 of which were labeled "High-Risk/Churner" (~80% of the base).

**Outputs:** `reports/data_audit.md`, `reports/univariate_report.md`, `reports/missingness_report.md`, `reports/bivariate_report.md`, `phase_1-5.md` (consolidated summary).

### Stage 1 — Hand-Built Business Equations (V1, V3, V5)

Built three "business logic" scoring equations using rank-normalized features and hand-picked weights based on card economics (P&L intuition from the competition PDFs), WITHOUT any leaderboard feedback.

| Model | Design | Leaderboard Score |
|---|---|---|
| **V1** (spend only) | `3.0·rn(f5) + 1.5·rn(f7) + 1.5·rn(f6) + 1.0·rn(f10) + 0.8·rn(f9)` | **0.508** |
| **V3** (risk-adjusted net spend) | V1 + risk-adjusted revolve `f1×(1-f11)` + lend line − benefit/reward costs − risk/churn penalties | **0.527** |
| **V5** (full ledger + MNAR flags) | V3 + relationship depth + `is_lender`/`has_rewards`/`has_category_spend` binary flags | **0.405** |

**Critical finding:** V5 (our most "sophisticated" model) scored WORSE than V1 (the simplest). The MNAR missingness flags and cost-subtraction logic actively hurt accuracy. This was the signal that hand-built business-logic weighting was fundamentally the wrong approach — we were guessing, not measuring.

**Leaderboard context at this point:** Top team scored ~0.905. We were far behind and needed a completely different method.

**Scripts:** `scripts/phase6_submit_v1.py`, `scripts/phase6_submit_v3.py`, `scripts/phase6_submit.py` (V5).

### Stage 2 — Strategic Pivot: Empirical Feature Probing (Phase A)

**Rule change:** Submission limit changed from a small fixed number to ~70 total runs. This unlocked a new strategy: use the leaderboard itself as a measurement instrument to learn the hidden target empirically, rather than guessing from business logic.

**Design decision:** Instead of testing every feature in both directions (48 probes), we used economic reasoning to fix the direction for unambiguous features (spend/engagement = high is good; risk/churn = low is good) and only tested BOTH directions for genuinely ambiguous features (benefit/reward/lending features that are simultaneously "costs" AND markers of premium customers). This cut the probe budget from 48 to 30, then we further prioritized the top ~15 by expected importance.

**Method:** For each feature, rank all 500K customers by that single feature only (missing values sink to the bottom), submit, and record the leaderboard accuracy. This measures each feature's STANDALONE predictive power on the real (partially hidden) target.

**Results received (15 probes):**

| Feature | Description | Direction Tested | Leaderboard Score | Verdict |
|---|---|---|---|---|
| `f7` | Other Spend | desc (high=good) | **0.653** | 🏆 Strongest single signal by far |
| `f1` | Revolve Balance | desc (high=good) | **0.549** | Strong |
| `f1` | Revolve Balance | asc (low=good) | 0.127 | High is clearly correct direction |
| `f6` | Airlines Spend | desc (high=good) | **0.512** | Strong |
| `f10` | Dining Spend | desc (high=good) | **0.576** | Strong (tested later, Phase C follow-up) |
| `f9` | Lodging Spend | desc (high=good) | **0.530** | Strong (tested later, Phase C follow-up) |
| `f4` | Rewards Balance | desc (high=good) | 0.361 | Moderate — high is good (not a "cost" in ranking terms) |
| `f4` | Rewards Balance | asc (low=good) | 0.197 | Confirms high=good |
| `f21` | Rewards Redeemed | desc (high=good) | 0.358 | Moderate — high is good |
| `f21` | Rewards Redeemed | asc (low=good) | 0.226 | Confirms high=good |
| `f17` | Lend Line Amount | desc (high=good) | 0.280 | Weak-moderate — high is good |
| `f17` | Lend Line Amount | asc (low=good) | 0.148 | Confirms high=good |
| `f5` | Total Spend | desc (high=good) | 0.262 | Weak — surprisingly weaker than category spends! |
| `f13` | Lounge Access | desc (high=good) | 0.247 | Weak — high is good |
| `f13` | Lounge Access | asc (low=good) | 0.187 | Confirms high=good |
| `f3` | Collection Calls | asc (low=good) | 0.221 | Weak signal overall |
| `f11` | Risk Score | asc (low=good) | 0.193 | Weakest signal — risk barely matters! |
| `f19` | Supplementary Accounts | desc (high=good) | 0.164 | Very weak — relationship depth doesn't matter |
| `f12` | Login Counts | desc (high=good) | 0.168 | Very weak — engagement doesn't matter |
| `f2` | Cancellation Calls | asc (low=good) | 0.233 | Weak |

**Three breakthrough inferences:**

1. **`f7` alone (0.653) beat every hand-built model we had submitted** (V3's 0.527 was our previous best). A single raw feature crushed our "sophisticated" multi-feature equations.

2. **Every "cost" feature we assumed should be subtracted (f4, f21, f13, f17) is actually HIGH=good for ranking.** This directly explains why V5 (which subtracted these as costs) scored worse than V1. Our economic intuition about net-profit accounting was backwards for this ranking task — these features mark premium/high-value customers more than they represent costs to subtract.

3. **Risk and engagement barely matter.** `f11` (risk score), `f3` (collections), `f2` (cancellations), `f19` (supplementary accounts), `f12` (logins) all scored in the weak 0.16-0.23 range. The hidden target is dominated by spend/relationship MAGNITUDE, not risk-adjustment or engagement.

**Scripts:** `scripts/probe_features.py`. **Tracking:** `outputs/probes/probe_scores.csv`.

### Stage 3 — Phase B: Rank-Space Combinations

Combined the probe-confirmed positive features into weighted rank-normalized blends, using each feature's probe score as its weight.

| Candidate | Design | Leaderboard Score |
|---|---|---|
| B12_f7heavy | Positive blend, `f7` up-weighted (1.3x) | **0.680** 🏆 |
| B05_top5_weighted | Top-5 features (`f7,f1,f6,f4,f21`), score-weighted | **0.680** 🏆 |
| B02_positive_only | All 8 positive features, score-weighted, no risk | 0.645 |
| B01_all_scoreweighted | All 10 features including weak risk (`f3`,`f11`) | 0.626 |
| B07_f7+1.0xf1 | Simple 2-feature blend (f7 + f1 equal weight) | 0.617 |

**Critical finding: rank-space blending PLATEAUED at ~0.68**, barely above `f7` alone (0.653). Adding more features with meaningful weight sometimes HURT (B07 < f7 solo; B01 with risk < B02 without). This showed:

- The features are too correlated in rank-space to add much combined signal.
- Rank normalization was discarding information that mattered (magnitude).
- We needed a different transformation, not just different weights.

**Scripts:** `scripts/optimize_weights.py`. **Tracking:** `outputs/optimized/phaseB_manifest.csv`.

### Stage 4 — Phase C: Value-Space (Magnitude-Preserving) Breakthrough

**Hypothesis:** The hidden profitability target is a raw DOLLAR formula. Rank normalization erases magnitude information (a customer spending $50K looks the same as one spending $51K if they're adjacent in rank), which may be exactly the information needed to find the true top-20% boundary.

Tested four transformation types: rank (already done, ~0.68), z-score (standardize, keep magnitude/outliers), log1p+z-score (tame heavy tails but keep ordering), and raw-dollar (no transform at all).

| Candidate | Transform | Design | Leaderboard Score |
|---|---|---|---|
| **C08_rawdollar_revproxy** | **Raw dollar** | `(f5+f6+f7+f8+f9+f10) + 3×f1 + 0.5×f17` | **0.770** 🏆🏆 |
| C02_zscore_f7heavy | z-score | f7 up-weighted z-score blend | 0.731 |
| C01_zscore_soloweighted | z-score | All 8 positive features, z-scored, solo-weighted | 0.709 |
| C05_logz_f7heavy | log+z-score | f7 up-weighted, log-dampened | 0.609 |
| C04_logz_soloweighted | log+z-score | All 8 positive features, log-dampened | 0.569 |

**Clear ranking discovered: raw dollars (0.770) > z-score (0.71-0.73) > rank (0.68) > log-dampened (0.57-0.61).**

This is the single biggest jump in the entire project (+0.09 over the previous best). It conclusively proves:

- **The hidden target is magnitude-sensitive, almost certainly a raw-dollar profitability formula**, not a percentile/rank-based one.
- **Log transforms actively hurt** — they compress exactly the large-dollar differences that define who is in the true top 20%.
- Big spenders/revolvers by RAW DOLLAR AMOUNT are disproportionately represented in the true top-20%, more than any rank-based method could capture.

**Scripts:** `scripts/phase_c_value_space.py`. **Tracking:** `outputs/optimized/phaseC_manifest.csv`.

### Stage 5 — Phase D: Raw-Dollar Coefficient Optimization

Fine-tuned exact dollar coefficients around the C08 winning formula (`spendsum + 3×f1 + 0.5×f17`).

| File | Equation | Leaderboard Score |
|---|---|---|
| D01_spendsum_only | `f5+f6+f7+f8+f9+f10` | **0.671** |
| D02_spend+2f1 | spendsum + 2×f1 | **0.735** |
| D03_spend+5f1 | spendsum + 5×f1 | **0.829** |
| D04_spend+8f1 | spendsum + 8×f1 | **0.845** |
| D05_spend+12f1 | spendsum + 12×f1 | 0.841 |
| D06_spend+5f1+1f17 | spendsum + 5×f1 + 1×f17 | 0.806 |
| D07_spend+5f1+2f17 | spendsum + 5×f1 + 2×f17 | 0.708 |
| D08_catsum+5f1 | f6+f7+f8+f9+f10 + 5×f1 (no f5) | 0.826 |
| D09_travel_downweight | spend (0.5× f6,f9) + 5×f1 | 0.829 |
| D10_with_scaled_rewards | spendsum + 5×f1 + f17 + 0.01×(f4+f21) | 0.805 |
| D11_top3cat+5f1 | f7+f10+f6 + 5×f1 | 0.823 |
| D12_c08_control | spendsum + 3×f1 + 0.5×f17 | 0.770 |

**Key Phase D findings:**
1. **Revolve multiplier peaks at 8x** (D04=0.845), drops off at 12x (D05=0.841) — confirms a clear parabolic curve peaking near 8.
2. **Adding lend line f17 HURTS** — D06 (0.806) and D07 (0.708) are both worse than D03 (0.829) without it. f17 is NOT an independent additive signal.
3. **Including f5 helps vs. dropping it** — D08 (catsum only, 0.826) < D04 (with f5, 0.845).
4. **Travel downweighting doesn't help** — D09 = D03 (both ~0.829), so no evidence that Amex's reward multiplier on travel hurts net profit in ranking.

**Scripts:** `scripts/phase_d_dollar_opt.py`. **Tracking:** `outputs/optimized/phaseD_manifest.csv`.

### Stage 6 — Phase E: Revolve Fine-tuning + Risk-Adjusted Revolve

Fine-searched revolve multiplier around the D04 peak (8x), and introduced risk-adjusted revolve: `f1 × (1 − f11)`.

| File | Equation | Leaderboard Score |
|---|---|---|
| E_spend+6f1 | spendsum + 6.0×f1 | 0.834 |
| E_spend+7f1 | spendsum + 7.0×f1 | 0.841 |
| E_spend+9f1 | spendsum + 9.0×f1 | **0.847** |
| E_spend+10f1 | spendsum + 10.0×f1 | 0.846 |
| E_spend+11f1 | spendsum + 11.0×f1 | 0.844 |
| **E_spend+8radj** | spendsum + 8.0×f1×(1−f11) | **0.858** 🏆 |
| **E_spend+10radj** | spendsum + 10.0×f1×(1−f11) | **0.858** 🏆 |
| E_spend+12radj | spendsum + 12.0×f1×(1−f11) | 0.856 |

**Key Phase E findings:**
1. **Plain revolve peaks at 9x** (0.847), symmetric and flat across 8–11. Multiplier is fully calibrated.
2. **Risk-adjusting revolve buys +0.011** (0.847 → 0.858) — `f1*(1-f11)` captures that net interest income should be discounted by default probability. Flat across multipliers 8–10.
3. **Current best: 0.858 (spendsum + 8x or 10x risk-adjusted revolve).**
4. **The gap to 0.90 is exactly 0.042.** The formula is right; the risk discount needs to be sharpened.

**The key lever:** `(1 − f11)` is a WEAK discount — f11 maxes at ~0.33, so it only discounts revolve by up to 33%. A stronger discount `clip(1 − k×f11, 0, 1)` with k > 1 could sharpen the safe-vs-risky-revolver separation more aggressively and push the score further.

**Scripts:** `scripts/phase_e_finetune.py`. **Tracking:** `outputs/optimized/phaseE_manifest.csv`.

### Stage 7 — Phase F: Discount-Strength Tuning + Collections (BREAKTHROUGH)

Tuned discount strength k in `f1 × clip(1 − k×f11, 0, 1)` and tested zeroing revolve income for collections accounts (f3=1).

| File | Equation | Leaderboard Score |
|---|---|---|
| F_k1.5_m9 | spendsum + 9×f1×clip(1−1.5×f11) | 0.869 |
| F_k2.0_m9 | spendsum + 9×f1×clip(1−2.0×f11) | 0.871 |
| F_k2.5_m9 | spendsum + 9×f1×clip(1−2.5×f11) | 0.873 |
| F_k3.0_m9 | spendsum + 9×f1×clip(1−3.0×f11) | 0.874 |
| F_k2_m12 | spendsum + 12×f1×clip(1−2×f11) | 0.877 |
| F_k3_m14 | spendsum + 14×f1×clip(1−3×f11) | 0.883 |
| F_k1_m9_x_noCollections | spendsum + 9×f1×(1−f11)×(1−f3) | 0.890 |
| **F_k2_m9_x_noCollections** | spendsum + 9×f1×clip(1−2×f11)×(1−f3) | **0.895** 🏆 |
| F_k1_m9_minus_f3pen | spendsum + 9×f1×(1−f11) − 40000×f3 | 0.876 |

**Three big Phase F findings:**
1. **Stronger risk discount monotonically improves score** — k=1→3 lifts 0.858→0.874 at m9, never plateauing. The weak `(1−f11)` was leaving signal on the table.
2. **Multiplier must rise as discount strengthens** — k2_m12=0.877, k3_m14=0.883 (rescaling revolve up compensates for the discount shrinking it).
3. **Collections zeroing `(1−f3)` is the single biggest lever (+0.032)** — f3 is binary (verified: 0/1, 10.9% in collections). Zeroing net interest for collections accounts is economically exact AND empirically dominant. Multiplicative zeroing (0.890/0.895) beats additive penalty (0.876).

**Late Phase E results (received with Phase F):** E_catsum+9f1=0.847 (dropping f5 still hurts), E_spend+8f1_minus_f3pen=0.877 (additive collections penalty), E_spend+8f1_minus_riskpen=0.847 (additive risk penalty is useless — discounting revolve is far better than penalizing score).

**Scripts:** `scripts/phase_f_risktune.py`. **Tracking:** `outputs/optimized/phaseF_manifest.csv`.

### Stage 8 — Phase G: Combine All Levers (CROSSED 0.90)

Combined strong-k + high-M + collections zeroing simultaneously (previously only tested separately). Master formula: `spendsum + M×f1×clip(1 − k×f11, 0, 1)×(1−f3)`.

| File | Equation | Leaderboard Score |
|---|---|---|
| G_k2.0_m12_noColl | spendsum + 12×f1×clip(1−2×f11)×(1−f3) | 0.912 |
| G_k3.0_m9_noColl | spendsum + 9×f1×clip(1−3×f11)×(1−f3) | 0.894 |
| G_k3.0_m12_noColl | spendsum + 12×f1×clip(1−3×f11)×(1−f3) | 0.894 |
| G_k3.0_m14_noColl | spendsum + 14×f1×clip(1−3×f11)×(1−f3) | 0.918 |
| G_k4.0_m12_noColl | spendsum + 12×f1×clip(1−4×f11)×(1−f3) | 0.912 |
| **G_k4.0_m16_noColl** | spendsum + 16×f1×clip(1−4×f11)×(1−f3) | **0.919** 🏆 |
| G_k5.0_m14_noColl | spendsum + 14×f1×clip(1−5×f11)×(1−f3) | 0.917 |
| **G_k3.5_m14_noColl** | spendsum + 14×f1×clip(1−3.5×f11)×(1−f3) | **0.919** 🏆 |
| G_k3_m12_noColl_noCancel | spendsum + 12×f1×clip(1−3×f11)×(1−f3)×(1−f2) | 0.908 |

**Phase G surface analysis (the map for the final push):**
1. **Multiplier M is the still-live lever:** M=9 → 0.894, M=12 → ~0.91, M=14–16 → 0.917–0.919. The M curve has NOT peaked; M=18–24 untested.
2. **k is saturated at ≥3.5:** at high M, k=3.5/4/5 all land 0.917–0.919. f11 maxes at 0.326, so k≥3.1 fully zeroes the max-risk revolvers; higher k barely changes anything. Fixed at k=4.
3. **Cancellation zeroing (1−f2) works (+0.014):** k3_m12 with (1−f2) scored 0.908 vs 0.894 without — but it was ONLY tested at that weak grid point, never at the winning corner. f2 is binary (17.4% flagged).

**Scripts:** `scripts/phase_g_combine.py`. **Tracking:** `outputs/optimized/phaseG_manifest.csv`.

### Stage 9 — Phase H: Cancellation + M extension (REVOLVE TERM SATURATED)

Tested the winning corner + cancellation zeroing, and extended the M curve.

| File | Equation | Score |
|---|---|---|
| H1_k4_m16_noColl_noCancel | spendsum + 16×f1×clip(1−4×f11)×(1−f3)×(1−f2) | 0.914 |
| H2_k4_m20_noColl_noCancel | spendsum + 20×f1×clip(1−4×f11)×(1−f3)×(1−f2) | 0.905 |
| H3_k4_m18_noColl_noCancel | spendsum + 18×f1×clip(1−4×f11)×(1−f3)×(1−f2) | 0.911 |

**Two decisive findings:**
1. **Cancellation zeroing `(1−f2)` HURTS at the optimum.** H1 (m16 + cancel) = 0.914 vs G_k4_m16 (m16, no cancel) = **0.919**. The +0.014 that f2 gave at the weak k3/m12 point was a mirage — it only helped an underfit model. **f2 dropped permanently.**
2. **The multiplier M has peaked at 14–16.** With cancel: m16=0.914 → m18=0.911 → m20=0.905 (monotonic decline). Without cancel (Phase G): m14=m16=0.919.

**Conclusion: the additive revolve formula `spendsum + M×f1×clip(1−k×f11)×(1−f3)` is fully saturated at 0.919.** Every parameter on the revolve term (k, M, f3, f2) is now calibrated. Confirmed best = **G_k4_m16_noColl** / **G_k3.5_m14_noColl = 0.919** (no cancellation).

**Scripts:** `scripts/phase_h_final.py`. **Tracking:** `outputs/optimized/phaseH_manifest.csv`.

### Stage 10 — Phase I: Base Spend-Mix Optimization (CURRENT — the last untouched lever)

**Insight:** We optimized the revolve term exhaustively but NEVER touched the base spend sum — all 6 categories (f5,f6,f7,f8,f9,f10) are weighted 1.0. Yet Phase A solo probes showed they are far from equal (f7=0.653, f10=0.576, f9=0.530, f6=0.512, **f5=0.262**). f5 is a different measurement universe from the categories (Spearman 0.013) and may be diluting the signal. This phase reweights the base spend block with the revolve term FIXED at its proven optimum (16×f1×clip(1−4×f11)×(1−f3)).

| File | Equation | Score |
|---|---|---|
| I1_dropF5 | cats(f6-f10) + rev_opt [f5 removed] | 0.918 |
| I2_f7x1.5 | spendsum(f7×1.5) + rev_opt | 0.913 |

**Finding: spend-mix reweighting CANNOT beat equal weights.** Dropping f5 is neutral (0.918, −0.001); up-weighting f7 hurts (0.913). Same lesson as rank-space Phase B — reweighting correlated features hurts because raw-dollar magnitude already encodes relative importance. Remaining I3–I6 not uploaded (would only confirm the negative result and waste budget).

**CONCLUSION: The additive raw-dollar model is fully exhausted at 0.919.** Both the revolve term (Phase H) and the base spend mix (Phase I) are provably at their optima. Confirmed FINAL best = **G_k4_m16_noColl = 0.919**.

**Scripts:** `scripts/phase_i_spendmix.py`. **Tracking:** `outputs/optimized/phaseI_manifest.csv`.

### FINAL SUBMISSION DECISION

**Recommended final submission: `outputs/optimized/G_k4.0_m16_noColl.xlsx` (0.919).**

Equation: `spendsum(f5..f10) + 16×f1×clip(1 − 4×f11, 0, 1)×(1 − f3)`

Rationale:
- Highest confirmed public-LB score (tied with G_k3.5_m14; k4/m16 chosen for economic clarity — full risk-zeroing of max-risk revolvers).
- Economically coherent: interchange on spend + risk-discounted net interest on revolving balances, zeroed for accounts in collections. This coherence protects the private 30% split against overfitting.
- 0.919 is already above the ~0.905 reference top score at pivot time.

**On reaching 0.95:** Judged unlikely with the available features. Every lever has been mapped and is at its optimum; further public-LB probing risks overfitting the public 70% and degrading the private 30%. Optional low-EV structural gambles (power transform on spend, spend×revolve interaction) remain if budget is to be spent, but 0.919 is the safe winning submission.

### Stage 12 — Phase K: Missing-Category Scale Fix (CURRENT — best remaining hypothesis)

**Step-back analysis discovery:** 115,698 customers (23.1%) have ALL category spends (f6-f10) missing. For them, our spend term collapses to f5 alone — and **f5 is measured on a ~10x smaller scale than the category spends**:
- f5 winsor cap = $13.6K vs f7 cap alone = $146.7K (a "total" capping 10x below one component ⇒ different units, plausibly monthly avg vs 12m totals).
- Median catsum/f5 ratio = 8.1 among customers with both.
- Result: this block is 23.1% of the population but only **1.8% of our predicted top-100K** — structurally crushed.
- Their revolve balances are HIGHER on average than the has-category block ($2,835 vs $2,357), so they are not intrinsically low-value.
- Caveat that keeps this honest: the block is much riskier (46.3% in collections vs 0.2%; mean f11 6x higher) — so the truth DOES contain fewer of them than 23%, and our collections-zeroing already excludes the bad half. The error is in crushing the CLEAN half.
- Simulation: f5×10 for this block swaps ~5,600 customers into the top-100K. If even half are correct: +0.02–0.03.
- This retroactively explains Phase I: dropping f5 cost only 0.001 because at 1x scale f5 does nothing for anyone — it was only ever load-bearing (and under-scaled) for this block.

| File | Equation | Score |
|---|---|---|
| K1_misscat_f5x8 | catsum + f5×(8 if no-cat-data else 1) + rev_opt | *pending* |
| K2_misscat_f5x4 | catsum + f5×(4 if no-cat-data else 1) + rev_opt | *pending* |
| K3_misscat_f5x12 | catsum + f5×(12 if no-cat-data else 1) + rev_opt | *pending* |
| K4_global_f5x12 | catsum + 12×f5 (everyone) + rev_opt | *pending* |

**Upload protocol:** K1 (×8, the measured ratio) first. If it improves → K3 (×12); if not → K2 (×4). K4 is an independent 1-shot test of the global monthly→annual hypothesis. Fallback remains G_k4_m16_noColl (0.919).

**Scripts:** `scripts/phase_k_misscat.py`. **Tracking:** `outputs/optimized/phaseK_manifest.csv`.

### ⚠️ CORRECTION — Phase K hypothesis REFUTED before spending submissions

Before uploading K1-K3, ran two further diagnostics:

1. **f5's distribution is nearly identical between the missing-category and has-category blocks** (median $2,134 vs $2,177; identical $13,596 cap; matching shape at every quantile from p10 to p99). f5 is measured consistently — it is **NOT** on a different scale. The "10x scale mismatch" theory is wrong.
2. **Even in the collections-clean population, the missing-category block is lower on every relationship-depth marker:** f1 revolve ($1,097 vs $2,352), f4 rewards ($85,878 vs $135,592, more missing), f12 logins (26.1 vs 32.2), f13 lounge access (0.21 vs 0.57), f17 lend line ($20,598 vs $25,941, more missing), f19 supplementary accounts (1.43 vs 1.84).

**Conclusion: the missing-category block is a genuinely lower-engagement customer archetype, not a scale artifact.** Inflating their f5 would have promoted real low-value customers into the top-100K and likely hurt the score. **K1, K2, K3 were NOT uploaded.** K4 (global f5×12) is also now low-confidence and deprioritized. This is recorded as a case study in verifying a hypothesis against multiple angles of evidence before spending submission budget on it.

### Stage 11 — Phase J: Structural Gambles (OPTIONAL — 0.919 is the fallback)

The only untried thing is NON-additive structure. 3 candidates generated; upload J1 only, and continue to J2/J3 solely if J1 beats 0.919.

| File | Equation | Score |
|---|---|---|
| J1_interaction_light | spendsum + 16×rev + 0.5×(spend_norm×rev_norm)×spend_med | *pending* |
| J2_interaction_strong | spendsum + 16×rev + 1.5×(spend_norm×rev_norm)×spend_med | *pending* |
| J3_spend_pow1.1 | spendsum^1.1 (scaled) + 16×rev | *pending* |

Rationale: an interaction term rewards the premium archetype (customers who both spend AND revolve) beyond a purely additive sum; the power tail stretches the top-spender distribution. **If J1 ≤ 0.919, stop and submit G_k4_m16_noColl (0.919).**

**Scripts:** `scripts/phase_j_structure.py`. **Tracking:** `outputs/optimized/phaseJ_manifest.csv`.

### Stage 13 — Phase L: Benefit-Usage Dollars + Tier Bonus (CURRENT — extra budget granted)

User confirmed ~20 additional submissions available, explicitly to spend on analysis if it helps materially. Redirected from the refuted Phase K toward two genuinely untested hypotheses:

1. **Benefit-usage dollar amounts never tested in value-space:** `f14` (airline fee credit used, $0-200) and `f16` (entertainment credit used, $0-64) are real dollar redemptions. Per the established rule (cost/redemption features are positive premium-customer markers, not deductions — confirmed repeatedly since Phase A), these should add positively.
2. **Tier/threshold bonus:** tests whether the true profitability function has a non-linear premium-tier cliff above the top spend decile, rather than being purely linear.

| File | Equation | Score |
|---|---|---|
| L1_benefit_credits | spendsum + rev_opt + 20×(f14+f16) | *pending* |
| L2_benefit_credits_light | spendsum + rev_opt + 5×(f14+f16) | *pending* |
| L3_all_benefits | spendsum + rev_opt + 10×(f14+f16) + 500×f13 + 200×f15 | *pending* |
| L4_tier_bonus_p90 | spendsum + rev_opt + (spend−p90) for spend>p90 | *pending* |
| L5_tier_bonus_p95_2x | spendsum + rev_opt + 2×(spend−p95) for spend>p95 | *pending* |

**Upload protocol:** L2 and L4 first (cheapest, most interpretable). Branch to L1/L3 or L5 depending on which direction helps. Then try Phase J's `J1_interaction_light` if budget remains. **If nothing beats 0.919 after ~6-8 tries, stop and lock in G_k4.0_m16_noColl.xlsx (0.919) as final** — further public-LB search risks overfitting the public split.

**Scripts:** `scripts/phase_l_final_frontier.py`. **Tracking:** `outputs/optimized/phaseL_manifest.csv`.

### Stage 14 — THE 0.93 CAMPAIGN PLAN (budget 30-35, adopt-threshold +0.005, hard stop rules)

Gap math: 0.919 → 0.93 requires fixing ~1,100 more of the ~8,100 misplaced top-100K customers. Parameter tuning is exhausted; only a NEW signal or a better FUNCTIONAL SHAPE can do it. Plan is 3 batches of independent hypotheses, each with a decision rule.

**Anti-overfit ground rules (non-negotiable):**
- A change is ADOPTED only if it beats 0.919 by **> +0.005** (public-LB noise band measured at ±0.002 across tied models). Gains of +0.001-0.004 = noise = reject.
- Never stack two unproven changes in one submission (except in designated combination batch).
- HARD STOP: if a full batch produces zero adopted changes, do NOT mine it further with variations.
- FINAL STOP: if Batches 1-2 both fail, submit consensus/0.919 and end the campaign regardless of remaining budget.
- Reserve ≥5 submissions untouched for final lock-in and re-confirmation.

**Batch 1 — independent new-signal tests (6 subs):**
| # | File | Hypothesis |
|---|---|---|
| 1 | L2_benefit_credits_light | benefit credits used = premium marker |
| 2 | L4_tier_bonus_p90 | premium-tier cliff above p90 spend |
| 3 | J1_interaction_light | spend×revolve interaction |
| 4 | N1_exp10_m16 | exponential (convex) risk discount shape |
| 5 | H6_k4_m16_collSpendHalf | collections also halve interchange |
| 6 | H4_k4_m16_noColl_halfCancel | half-strength cancellation discount |

**Batch 2 — only winners from Batch 1, bracketed once (0-6 subs):** L2→L1/L3; L4→L5; J1→J2/J3; N1→N2; combination of any TWO adopted changes (only after each is individually proven).

**Batch 3 — lock-in (2-3 subs):** re-confirm the final formula; upload consensus (`submission_FINAL_consensus.xlsx`) if not yet scored; pick final by robustness, not public max.

**Expectation:** honest probability ~30-40% that any Batch-1 hypothesis is adopted. 0.93 requires at least one to hit ~+0.01. If none do, 0.919/consensus IS the final answer and further probing only degrades the private-30% outcome.

**Scripts:** `scripts/phase_n_shape.py` (new). **Tracking:** `outputs/optimized/phaseN_manifest.csv`.

#### BATCH 1 RESULTS — ALL SIX FAILED (campaign stopped per pre-committed rule)

| File | Hypothesis | Score | vs 0.919 | Verdict |
|---|---|---|---|---|
| L4_tier_bonus_p90 | premium-tier cliff | 0.919 | +0.000 | reject (no gain) |
| L2_benefit_credits_light | benefit credits = premium marker | 0.918 | −0.001 | reject |
| N1_exp10_m16 | exponential risk-discount shape | 0.917 | −0.002 | reject |
| H4_k4_m16_noColl_halfCancel | soft cancellation discount | 0.917 | −0.002 | reject |
| H6_k4_m16_collSpendHalf | collections reduce interchange | 0.914 | −0.005 | reject |
| J1_interaction_light | spend×revolve interaction | 0.902 | −0.017 | reject (clearly harmful) |

**Adoption threshold was +0.005 (min 0.924). Highest result was 0.919 (a tie). ZERO adoptions.**

**This is a decisive, informative result, not a failure.** Six ORTHOGONAL hypotheses — a new revenue signal (benefits), a non-linear shape (tier cliff), a different discount functional form (exponential), a structural interaction (spend×revolve), and two cost-side refinements (collections-interchange, soft-cancellation) — ALL fail to beat the additive linear model. When every independent direction you can think of fails to move the score, the model has captured essentially all the discoverable signal in the feature set. **0.919 is the empirical ceiling.**

Per the pre-committed HARD-STOP and FINAL-STOP rules (Batch 1 produced zero adoptions → no Batch 2 mining; campaign ends), the 0.93 campaign is CLOSED. Remaining ~24-29 submissions are deliberately left UNSPENT — additional probing now can only overfit the public 70% and risk the private 30%.

### FINAL DECISION (locked)

**Submit `outputs/submission_FINAL_consensus.xlsx`** — rank-average of the four statistically-tied 0.917-0.919 models (k,M = 4/16, 3.5/14, 3/14, 5/14). It shares 98.5% of its top-100K with the single public-max but resolves the ~1,500 noisy-boundary customers by cross-model agreement, giving the best expected private-30% robustness.

Acceptable equivalents if a single closed-form model is required: `G_k3.5_m14_noColl` (tied-best at milder params) or `I1_dropF5` (simplest, fewest features). Avoid betting solely on `G_k4_m16` (the exact public-max).

Expected private-LB: ~0.90-0.92. The model is economically coherent (interchange + risk-discounted net interest on active accounts), which is the strongest available protection for the hidden split.

### Stage 15 — Phase O: Full Feature Re-scan Batch (user reopened push to 0.93, ~40 tries)

User asked for a fresh step-back scan of every feature and 10-12 probes toward 0.93 ("don't mind overfitting but avoid if possible"). Re-scan found genuinely UNTESTED levers (verified by data churn analysis — how many top-100K each idea moves):

| Never tested before | Note |
|---|---|
| f8 solo | Entertainment spend — in model, never probed standalone |
| f20 | Active charge cards (1-2) — relationship depth, never tested |
| Revolve SHAPE | Only ever used linear f1; sqrt/log (diminishing interest) moves ~20K of top-100K |
| f4 as lifetime-value proxy | Rewards balance ≈ accumulated lifetime spend; moves ~16K |
| Utilization f1/f17 | Classic credit driver, never tested (43% coverage) |
| Spend concavity, f5↔catsum reconcile | Untested functional forms |

**12 candidates generated (adoption threshold +0.005 = must hit ≥0.924):**

| # | File | Type | Hypothesis |
|---|---|---|---|
| 1 | O01_f8_solo | diagnostic | entertainment-spend standalone power |
| 2 | O02_f20_solo | diagnostic | charge-card-count standalone power |
| 3 | O03_sqrt_revolve | **improve** | diminishing interest returns (sqrt) |
| 4 | O04_log_revolve | **improve** | stronger diminishing returns (log) |
| 5 | O05_f4_rewards_0.3 | **improve** | rewards balance = lifetime-value proxy |
| 6 | O06_f21_redeemed_0.3 | improve | rewards redeemed = engagement/spend |
| 7 | O07_f20_depth_20k | improve | charge cards = relationship depth |
| 8 | O08_util_revolve | **improve** | utilization-refined revolve |
| 9 | O09_spend_pow0.9 | improve | concave interchange for mega-spenders |
| 10 | O10_max_reconcile | improve | max(catsum, 8·f5) two-universe reconcile |
| 11 | O11_travel_x_benefit | improve | premium-traveler interaction |
| 12 | O12_sqrt_rev_plus_f4 | combo | sqrt-revolve + rewards proxy (higher variance) |

**Upload order:** O03, O04, O05, O08 first (highest-leverage, most economically grounded — the real 0.93 candidates). Then O01/O02 (cheap diagnostics). Then O06/O07/O09/O10/O11 as second wave. O12 only if a component already cleared. **Adopt only on ≥0.924; if the improve-batch yields nothing ≥0.924, 0.919/consensus stands as final.**

**Scripts:** `scripts/phase_o_feature_rescan.py`. **Tracking:** `outputs/optimized/phaseO_manifest.csv`.

#### PHASE O RESULTS — ALL 11 FAILED (2nd full batch to fail; model confirmed complete)

| File | Score | vs 0.919 | Read |
|---|---|---|---|
| O09_spend_pow0.9 | 0.917 | −0.002 | concave spend slightly worse → spend is linear |
| O11_travel_x_benefit | 0.913 | −0.006 | interaction adds nothing |
| O07_f20_depth_20k | 0.912 | −0.007 | charge-card count not predictive |
| O08_util_revolve | 0.909 | −0.010 | utilization worse (redundant with f11) |
| O03_sqrt_revolve | 0.903 | −0.016 | **interest IS linear in balance, not sqrt** |
| O10_max_reconcile | 0.898 | −0.021 | f5/category reconciliation hurts |
| O06_f21_redeemed | 0.883 | −0.036 | rewards redeemed hurts as revenue term |
| O05_f4_rewards | 0.827 | −0.092 | rewards balance badly hurts |
| O04_log_revolve | 0.813 | −0.106 | log revolve badly hurts (confirms linearity) |
| O01_f8_solo (diag) | 0.534 | — | f8 weaker than f7/f10, as expected |
| O02_f20_solo (diag) | 0.163 | — | charge-card count near-useless alone |

**Adoption threshold +0.005 (≥0.924). ZERO adoptions. Every result BELOW 0.919.**

**DEFINITIVE CONCLUSION.** Across two full campaigns — Batch 1 (6 orthogonal hypotheses) + Phase O (9 improve candidates) = **15 independent, economically-motivated attempts** — nothing beats the linear additive model, and most deviations clearly hurt. Critically, the revolve-shape tests (sqrt=0.903, log=0.813) prove **net interest is LINEAR in balance** — the exact form we already use. The model is not just locally optimal; its functional form is confirmed correct.

**FINAL, LOCKED: `spendsum(f5..f10) + 16·f1·clip(1−4·f11,0,1)·(1−f3)` = 0.919 is the ceiling of discoverable signal in this feature set.** Submit `submission_FINAL_consensus.xlsx` (or `G_k3.5_m14_noColl` / `I1_dropF5`). All further probing is now pure public-LB fishing and is stopped. ~29+ submissions deliberately left unspent.

---

## 2. Score Progression Summary

| Stage | Best Score | Method |
|---|---|---|
| V5 (worst hand-built) | 0.405 | Rank + MNAR flags (flags hurt) |
| V1 (best hand-built) | 0.508 | Rank-normalized spend-only |
| V3 (risk-adjusted hand-built) | 0.527 | Rank + risk-adjusted spend |
| Phase A: f7 single feature | 0.653 | Single feature, rank-normalized |
| Phase B: rank-space blend | 0.680 | Multi-feature rank blend (PLATEAU) |
| Phase C: z-score blend | 0.731 | Multi-feature z-score |
| Phase C: raw-dollar blend | 0.770 | Raw dollar sum: spend + 3×revolve + 0.5×lend |
| Phase D: revolve multiplier tuning | 0.845 | spendsum + 8×f1 |
| Phase E: risk-adjusted revolve | 0.858 | spendsum + 8×f1×(1−f11) |
| Phase F: strong discount + collections | 0.895 | spendsum + 9×f1×clip(1−2×f11)×(1−f3) |
| **Phase G: all levers combined** | **0.919** | **spendsum + 16×f1×clip(1−4×f11)×(1−f3)** |
| Phase H | 0.914 | + cancellation zeroing / M=18-20 (both HURT — revolve term saturated) |
| Phase I | *pending* | Base spend-mix reweighting (last untouched lever) |
| Top leaderboard at pivot time (reference) | ~0.905 | (we have now passed this) |

**Progress: 0.405 → 0.919. CROSSED 0.90 and beat the reference top score. Confirmed best = 0.919.**

---

## 3. Key Inferences Established So Far (high confidence)

1. **The hidden target is a raw-dollar magnitude formula, not a rank/percentile-based one.** Transform ranking: raw dollars > z-score > rank > log.

2. **Spend-dollar categories are the dominant signal**, especially `f7` (Other Spend, 0.653 solo), `f10` (Dining, 0.576), `f9` (Lodging, 0.530), `f6` (Airlines, 0.512). `f5` (Total Spend) is WEAKER (0.262 solo) — f5 and category spends measure different things (Spearman=0.013 in EDA).

3. **Revolve balance (`f1`) multiplied by ~8–10 is the single strongest additive term** over and above spend sum. Risk-discounting revolve by `(1−f11)` adds +0.011.

4. **Lend line (`f17`) adds NO value** when revolve is already in the model (D06/D07 both worse than D03/D04 without it).

5. **"Cost" features (rewards, lounge, lend line) are positive signals** — they mark premium customers, not net-profit deductions. Cost-subtraction (V5 approach) actively hurt accuracy.

6. **Risk, churn, engagement features are consistently weak** — `f11` (0.193), `f3` (0.221), `f2` (0.233), `f19` (0.164), `f12` (0.168). The target is dominated by gross revenue magnitude.

7. **Risk-DISCOUNTING revolve (not zero-weighting risk) is the right treatment** — `f1*(1-f11)` improves over plain `f1` by +0.011. But f11's magnitude is small (maxes at ~0.33), so stronger discounting (Phase F) may close more gap.

---

## 4. Current Direction / Next Steps

**Immediate (Phase H — sequential upload, minimum spend):**
- H1 first: winning corner (k=4, M=16) + cancellation zeroing — the two best levers never tested together.
- H2 (M=20) next; branch to H5 (M=24) if rising or H3 (M=18) if peaked.
- H4 (half cancellation discount) only if H1 disappoints; H6 (interchange discount for collections) optional.

**If Phase H stalls below ~0.93:**
- Remaining candidates (in priority order):
  - Interaction term `spend × f1` or spend-tiered revolve multiplier (non-additive structure).
  - Re-weighting individual spend categories in the base sum (f7 was strongest solo; currently all weighted 1.0).
  - `f14`–`f16` (benefit dollar amounts) — never tested in value-space.

**Budget discipline:** User reports 10–20 tries remain. Phase H is sequential (not batch) — stop as soon as gains flatten. Keep ≥2 submissions in reserve for the final lock-in.

**Generalization caution:** Public LB is 70% of data. All optimization is against public LB. Final submission should be the economically-grounded equation (not the single best public-LB overfit), so the private 30% score holds up. Our formula IS economically coherent (interchange + risk-discounted net interest on active accounts), which bodes well for the private split.

---

## 5. File Reference Index

| File | Purpose |
|---|---|
| `phase_1-5.md` | Consolidated EDA summary (Phases 1-5 of data-understanding stage) |
| `scripts/phase6_submit_v1.py` / `_v3.py` / `phase6_submit.py` | Hand-built V1/V3/V5 equation submissions |
| `scripts/probe_features.py` | Generates single-feature probe submissions (Phase A) |
| `outputs/probes/probe_scores.csv` | Phase A probe results tracking |
| `scripts/optimize_weights.py` | Generates rank-space combination candidates (Phase B) |
| `outputs/optimized/phaseB_manifest.csv` | Phase B results tracking |
| `scripts/phase_c_value_space.py` | Generates z-score/log/raw-dollar candidates (Phase C) |
| `outputs/optimized/phaseC_manifest.csv` | Phase C results tracking |
| `scripts/phase_d_dollar_opt.py` | Generates raw-dollar coefficient search candidates (Phase D) |
| `outputs/optimized/phaseD_manifest.csv` | Phase D results |
| `scripts/phase_e_finetune.py` | Fine-tunes revolve multiplier + risk-adjusted revolve (Phase E) |
| `outputs/optimized/phaseE_manifest.csv` | Phase E results |
| `scripts/phase_f_risktune.py` | Discount-strength tuning + collections handling (Phase F) |
| `outputs/optimized/phaseF_manifest.csv` | Phase F results |
| `scripts/phase_g_combine.py` | Combined-lever grid (Phase G) |
| `outputs/optimized/phaseG_manifest.csv` | Phase G results |
| `scripts/phase_h_final.py` | Cancellation + M-extension candidates (Phase H) |
| `outputs/optimized/phaseH_manifest.csv` | Phase H results |
| `scripts/phase_i_spendmix.py` | Base spend-mix reweighting (Phase I) |
| `outputs/optimized/phaseI_manifest.csv` | Phase I results (pending) |
