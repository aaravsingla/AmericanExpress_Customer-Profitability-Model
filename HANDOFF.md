# AMEX Campus Challenge — Handoff Document

> **Purpose:** Complete, self-contained context for another LLM/analyst to continue this competition and push a validated **0.919** solution higher **without repeating what has already failed**. Read this top to bottom first. The deepest running log is `progress_latest.md`; this doc is the distilled, action-oriented version.

---

## 0. TL;DR (read this first)

- **Task:** Rank 500,000 customers by hidden "profitability of a premier card product"; predict the top 100,000 (top 20%). **Metric = overlap accuracy** of your predicted top-100K vs the hidden true top-100K.
- **Leaderboard:** Public = 70% of customers (live feedback), Private = 30% (decides final result).
- **Best validated model (0.919 public):**
  ```
  score = (f5+f6+f7+f8+f9+f10) + 16 * f1 * clip(1 - 4*f11, 0, 1) * (1 - f3)
  ```
  i.e. **interchange spend + risk-discounted net interest on revolving balances, zeroed for accounts in collections.**
- **Status:** The additive raw-dollar model is **exhausted at 0.919**. ~2 full batches (15+ orthogonal hypotheses) failed to beat it. Getting >0.919 almost certainly requires a genuinely new idea, NOT re-tuning the existing knobs.
- **Journey:** 0.405 (over-engineered) → 0.508 (spend) → 0.770 (raw dollars) → 0.858 (risk-adj revolve) → 0.895 (collections) → **0.919** (tuned).

---

## 1. Competition specifics

- **Deliverable per submission:** an `.xlsx` from the template with (a) a **Predictions** sheet — column A = `id`, column B = a profitability score for all 500,000 customers (only the RANK matters, not the scale); and (b) a **Profitability Framework** sheet — 10 required text sections (Variables Used, Profitability Equation, Prediction Logic, Variable Selection Logic, Coefficient/Weight Derivation, Feature Transformations, Business Logic, Assumptions, Validation Approach) + optional Additional Notes. **Files fail validation if any required section is blank.**
- **Metric mechanics:** only the top-100K SET matters. Monotonic transforms of the score (rank, z-score, min-max) do not change the result. So improving = swapping the *right* customers across the 80th-percentile boundary.
- **Template path:** `data/campus_challenge_r1_submission_template.xlsx`.
- **Data:** `data/*.csv`, 500,000 rows, columns `id` + `f1`..`f23`. All features winsorized at p99. 97% of rows have ≥1 missing value. The `id` column has a UTF-8 BOM that must be stripped (handled in `src/load.py`).

---

## 2. Feature dictionary (f1–f23)

| Feature | Meaning | Role in best model |
|---|---|---|
| f1 | Avg revolving balance (12m) | **Interest-bearing asset — core term (×16)** |
| f2 | Cancellation calls (12m), binary 0/1 | Tested, HURTS — excluded |
| f3 | Cancellation calls due to collection, **binary 0/1** | **Collections flag — zeroes interest (×(1−f3))** |
| f4 | Rewards points balance | Tested, hurts — excluded |
| f5 | Total spend (12m) | In spend sum (weak solo; nearly droppable) |
| f6 | Airlines spend (12m) | In spend sum |
| f7 | **Other spend (12m)** | In spend sum — **strongest single feature** |
| f8 | Entertainment spend (12m) | In spend sum |
| f9 | Lodging spend (12m) | In spend sum |
| f10 | Dining spend (12m) | In spend sum |
| f11 | Avg risk score (0–0.326, default prob.) | **Risk discount clip(1−4·f11)** |
| f12 | Login counts | Weak — excluded |
| f13 | Lounge access count | Weak — excluded |
| f14 | Airline credits used ($0–200) | Tested, no help — excluded |
| f15 | Cab benefit usage count | Excluded |
| f16 | Entertainment credit used ($) | Tested, no help — excluded |
| f17 | Total lend line amount | Tested, HURTS as additive term — excluded |
| f18 | Total consumer lend line | ~duplicate of f17 (r=0.93) — excluded |
| f19 | # supplementary accounts | Weak — excluded |
| f20 | # active charge cards (1–2) | Tested, no help — excluded |
| f21 | Rewards points redeemed (12m) | Tested, hurts — excluded |
| f22 | Emails opened (6m) | Excluded |
| f23 | Emails clicked (6m) | 88% missing — excluded |

**Key data facts:**
- `f5` is NOT the sum of f6–f10 (Spearman ≈ 0.01) — different measurement universe. Its distribution is identical across the has-category and missing-category blocks (NOT a scale artifact — this was investigated and confirmed).
- `f7` can be negative (returns); clipped to 0 in the model.
- `f3` and `f2` are binary. `f11` caps at 0.326 (so k≥~3.1 fully zeroes the highest-risk revolvers).
- 23.1% of customers have ALL category spends (f6–f10) missing — a genuinely lower-engagement segment (lower on every relationship marker), not a data error.

---

## 3. The winning model (exact)

```python
def score(df):
    v = lambda c: df[c].clip(lower=0).fillna(0.0)
    spend = v('f5')+v('f6')+v('f7')+v('f8')+v('f9')+v('f10')
    f1   = v('f1')
    f11  = df['f11'].clip(0,1).fillna(df['f11'].mean())
    nocoll = 1 - df['f3'].fillna(0)
    return spend + 16*f1*np.clip(1 - 4*f11, 0, 1)*nocoll   # public LB = 0.919
```

**Economic reading:** profit = interchange on spend + net interest on revolving balances, where interest is discounted by default probability (f11) and removed for accounts in collections (f3). Every term is a real P&L line — this coherence is the main protection for the private 30%.

**Tied alternative (also 0.919):** `spend + 14*f1*clip(1 - 3.5*f11)*(1-f3)`.

---

## 4. Confirmed inferences (high confidence — do not re-test)

1. **Target is a RAW-DOLLAR magnitude formula, not rank/percentile.** Transform ranking measured: raw dollars (0.77) > z-score (0.73) > rank (0.68) > log (0.57–0.61). Log/sqrt transforms HURT.
2. **Net interest is LINEAR in balance.** sqrt(f1)=0.903, log(f1)=0.813 both far below linear f1. The functional form is confirmed linear.
3. **Revolve multiplier peaks ~8–16×; risk-discount k saturates ≥3.5.** Flat plateau 0.917–0.919 across k∈{3.5,4,5}, M∈{14,16}.
4. **Collections zeroing (1−f3) is the single biggest post-spend lever (+0.03).** Multiplicative zeroing >> additive penalty.
5. **"Cost"/redemption features are NOT deductions.** Subtracting rewards/benefits/lend-line (the V5 approach) scored 0.405 — worst of all. These features are weak-positive premium markers at best.
6. **Risk/engagement/relationship features are weak-to-useless:** f11 solo 0.19, f3 0.22, f2 0.23, f12 0.17, f19 0.16, f20 0.16.
7. **Cancellation zeroing (1−f2) HELPS a weak model but HURTS the strong one** — a classic overfitting tell. Excluded.
8. **f17 (lend line) as an additive term HURTS** once revolve is present.
9. **Spend-category reweighting can't beat equal weights** (raw-dollar magnitude already encodes importance).
10. **f5 is nearly droppable** (dropping it costs ~0.001; it is only ever load-bearing for the 23% missing-category block).

---

## 5. What has been TRIED AND FAILED (do NOT repeat — saves credits)

Every item below was submitted and scored **below 0.919**:

| Idea | Result | Lesson |
|---|---|---|
| MNAR missingness flags, cost subtraction (V5) | 0.405 | Over-engineering hurts |
| Rank-space blends | plateau 0.68 | Need magnitude |
| z-score / log blends | 0.57–0.73 | Raw dollars win |
| Lend line f17 additive | 0.71–0.81 | Redundant w/ revolve |
| Cancellation zeroing (1−f2) at optimum | 0.914 | Overfit knob |
| M > 16 | 0.905–0.911 | M peaked |
| Spend reweight (f7×1.5, ×2) | 0.913 | Equal weight best |
| Drop f5 | 0.918 | Neutral |
| Missing-cat f5 boost (K1–K3) | not uploaded — refuted in-data | Not a scale artifact |
| Benefit credits f14+f16 | 0.918 | No help |
| Tier/threshold cliff bonus | 0.919 (tie) | No help |
| spend×revolve interaction | 0.902 | Hurts |
| Exponential risk discount | 0.917 | Linear clip better |
| sqrt / log revolve | 0.903 / 0.813 | Interest is linear |
| f4 / f21 / f20 / f8 additive | 0.83–0.92 | No help |
| Utilization f1/f17 | 0.909 | Redundant w/ f11 |
| Concave spend^0.9 | 0.917 | Spend is linear |
| max(catsum, 8·f5) reconcile | 0.898 | Hurts |

---

## 6. Overfitting analysis (important for final selection)

- Public LB = 350K customers → a +0.005 change ≈ 1,750 customers, well above noise. **Real gains are detectable.** Differences < ~0.005 between models are noise.
- The model has only ~4 tuned parameters over ~74 submissions and every term is economically grounded → **intrinsically low overfitting risk.**
- The four tied top models (k,M ∈ {4/16, 3.5/14, 3/14, 5/14}) share **96.8%** of their top-100K. The 0.917–0.919 spread is noise.
- **Anti-overfit rule used:** adopt a new term ONLY if it beats 0.919 by **> +0.005**. Anything less = reject.
- **Recommended final submission = the consensus** (`outputs/submission_FINAL_consensus.xlsx`, rank-average of the four tied models) for best private-30% robustness; or the milder single model `G_k3.5_m14`.

---

## 7. Where >0.919 might realistically come from (for the next LLM)

The additive linear P&L is exhausted. Genuinely untested / speculative directions, roughly ranked by promise. **None is guaranteed; treat each as a hypothesis with the +0.005 adoption rule.**

1. **Segment-specific models (highest-potential, hardest).** Amex likely applies different profitability logic to transactors vs revolvers vs the 23% missing-category segment. Fit/calibrate a separate revolve-multiplier or structure per segment and stitch the rankings. We only ever fit ONE global formula. This is the most likely source of a real jump but needs care to avoid overfitting per-segment.
2. **A better treatment of the 23% missing-category block.** They're crushed to ~2% of our top-100K. They ARE lower-value on average, so inflating them naively fails — but a segment-calibrated score for them (rather than the global one) might recover real high-value customers we're missing. Needs its own calibration signal.
3. **Non-linear risk boundary near the 80th percentile.** The metric only cares about the top-20% cut. A model that sharpens ranking specifically AROUND that boundary (e.g., learn where the true cut sits) could help. Hard without labels.
4. **Two-feature interactions we haven't tried** beyond spend×revolve (which failed): e.g., revolve×tenure-proxy, or spend×(1−risk). Low prior, but cheap.
5. **A supervised model as a RE-RANKER, not a replacement.** We never trained a GBM. With no labels we can't train directly — BUT one could use the current 0.919 score as a pseudo-label / use leaderboard-probing to fit a tiny blend. High overfitting risk; use sparingly.

**What NOT to do:** re-tune k/M, re-test single features, add cost/reward/benefit/engagement features, try log/sqrt/exp shapes, or reweight spend categories. All exhaustively falsified above.

---

## 8. File & script index — WHAT TO GIVE THE NEXT LLM

**Give these first (essential context), in priority order:**
1. **`HANDOFF.md`** (this file) — everything distilled.
2. **`progress_latest.md`** — full chronological log of every phase, score, and inference. The authoritative record.
3. **`knowledge.md`** — competition rules, feature dictionary, data profiling details.
4. **`src/load.py`** — the data loader (BOM handling, caching). Any new script should import `load_data` from here.

**Give these if the LLM will write/modify models:**
5. **`scripts/build_final_submissions.py`** — the clean reference implementation of the 0.919 model and the growth-story submissions. **Best single code example of the winning formula + how to write a valid submission file.**
6. **`scripts/phase_g_combine.py`** — how the 0.919 was found (the winning grid).
7. **`outputs/optimized/phase*_manifest.csv`** — the complete table of every equation tried and its exact leaderboard score. Critical for not repeating failures.

**Reference outputs (submission-ready files):**
- `outputs/submission_FINAL_consensus.xlsx` — recommended final (robust).
- `outputs/final_submissions/submission_1..6_*.xlsx` — growth-narrative set.
- `outputs/resubmission/model_*.xlsx` + `model_final_0919.xlsx` — distinct 0.919-family variants.

**You usually do NOT need:** the raw EDA phase scripts (`phase1`–`phase4`), the probe generators, or `chatgpt.md` (an external brainstorm that is largely stale/superseded).

---

## 9. Environment / how to run

```bash
cd /Users/aaravsingla/Desktop/amex
source .venv/bin/activate          # Python venv already set up
python scripts/build_final_submissions.py   # regenerates the 0.919 submission set
```
- Stack: pandas, numpy, scipy, scikit-learn, openpyxl (Excel I/O).
- Data caching is handled in `src/load.py` (`load_data(use_cache=True)`).
- Submissions must fill BOTH the Predictions sheet (col B, all 500K ids) and all 10 Profitability Framework sections, else they fail validation.

---

## 10. One-paragraph brief to paste into another LLM

> I'm competing in the AMEX Campus Challenge: rank 500,000 customers by a hidden "premier-card profitability" metric and predict the top 20%; scored by top-100K overlap accuracy (public LB = 70%, private = 30%). My best validated model scores 0.919 on public: `score = (f5+f6+f7+f8+f9+f10) + 16*f1*clip(1-4*f11,0,1)*(1-f3)` — interchange spend + risk-discounted net interest on revolving balances, zeroed for collections accounts. The additive linear model is exhausted (15+ orthogonal ideas failed to beat 0.919; details in HANDOFF.md §5). I need to exceed 0.919 WITHOUT overfitting the public split (adopt only gains > +0.005). The most promising untested direction is segment-specific profitability models (transactors vs revolvers vs the 23% missing-category segment). Read HANDOFF.md and progress_latest.md for the full record of what's confirmed and what's already failed before proposing anything.

---
*Generated as the credit-limited handoff. Best model = 0.919 (public). Recommended final = consensus ensemble. Next frontier = segmentation.*
