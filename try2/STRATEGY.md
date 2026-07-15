# try2 — Strategy to Win AMEX Campus Challenge R1

**Goal:** maximize top-20% overlap accuracy (your predicted top 100,000 IDs vs the hidden true top 100,000, out of 500,000).
**Best so far (try1):** `0.770` with a raw-dollar formula. Target: `~0.90` (leaderboard leader).
**Budget assumption:** **10 submissions total** (per official rules in `knowledge.md` and your instruction).

> ⚠️ **Budget conflict to resolve before you submit.** `progress_latest.md` assumed a ~70-run budget; the official rules and your message say **10**. This plan is built for the hard cap of 10. If you actually have more, treat candidates 02–08 as a wider search and keep 01/10 as your safe anchors. **Confirm your real limit on Unstop first — it changes nothing about the files, only how freely you can spend them.**

---

## 1. What we already know (evidence from try1)

All measured on the public leaderboard (70% of data):

| Finding | Evidence | Implication |
|---|---|---|
| Target is a **raw-dollar magnitude** function | raw \$ `0.770` > z-score `0.73` > rank `0.68` > log `0.57` | Score in raw dollars. Do **not** normalize/rank/log. |
| **Spend categories dominate** | `f7` solo `0.653`, `f10` `0.576`, `f9` `0.530`, `f6` `0.512` | Category spends are the backbone. |
| **Total spend `f5` is weak** | `f5` solo `0.262`; corr with category-sum ≈ `0.013` | `f5` is a different/noisier universe — down-weight it. |
| **Revolve `f1` is strong** | `f1` solo `0.549` | Interest income proxy; weight it heavily. |
| **"Cost" features are HIGH=good** | `f4`,`f21`,`f13`,`f17` all rank positively | Rewards/lounge/lend mark premium customers — add, don't subtract. |
| **Risk/churn/engagement are weak** | `f11` `0.193`, `f3` `0.221`, `f2` `0.233`, `f12` `0.168`, `f19` `0.164` | Exclude them; they only dilute the dollar signal. |

**Proven champion:** `score = (f5+f6+f7+f8+f9+f10) + 3·f1 + 0.5·f17` → **0.770**.

## 2. Why we're stuck at 0.77 and the thesis to break out

The champion treats every spend dollar and 3 revolve dollars as equal profit. But issuer P&L isn't flat:

- **Interest ≫ interchange per dollar.** Interchange ≈ 2% of spend; interest ≈ ~20% APR on a revolving balance. Per dollar, revolve is worth **~10×** interchange. → the revolve multiplier is probably closer to **8–10**, not 3. This is the single biggest untested lever.
- **Rewards points are real dollars.** `f4`/`f21` probed positive but were never added to the dollar formula. At ~1.5¢/point they're the size of a spend category — untapped magnitude signal.
- **Travel spend nets less.** The card pays 5× points on airlines/lodging, so a travel dollar costs ~5× more in rewards → lower *net* interchange. Worth one test.

The 0.77→0.90 gap is most likely **correct dollar coefficients**, not a fancier model. There is no target label, so supervised ML can't help; this is coefficient calibration + robustness.

## 3. The 10 files and the order to submit them

Each `run_XX_*.py` writes a valid template to `try2/submissions/`. Generate all with `python try2/run_all.py`, or run any one individually.

| # | Submit order | File | Formula (raw dollars) | Role |
|---|---|---|---|---|
| 01 | **1st** | `run_01_champion_lock.py` | `spend + 3·f1 + 0.5·f17` | **Safety** — locks in the known 0.770 |
| 05 | **2nd** | `run_05_full_ledger.py` | `spend + 8·f1 + 1·f17 + 0.015·(f4+f21)` | **Top pick** — best-guess winner |
| 02 | 3rd | `run_02_econ_interest.py` | `spend + 10·f1 + 0.5·f17` | Lever: revolve = 10× |
| 04 | 4th | `run_04_rewards_dollars.py` | `champion + 0.015·(f4+f21)` | Lever: rewards-in-dollars, isolated |
| 06 | 5th | `run_06_category_focus.py` | `0.5·f5 + cats + 8·f1 + 0.5·f17` | Lever: down-weight `f5` |
| 03 | 6th | `run_03_revolve_mid.py` | `spend + 6·f1 + 1·f17` | Triangulate revolve optimum |
| 07 | 7th | `run_07_net_interchange.py` | `f5 + 0.7·f6 + f7 + f8 + 0.7·f9 + f10 + 8·f1 + 0.5·f17` | Lever: net-of-rewards travel discount |
| 08 | 8th | `run_08_aggressive_econ.py` | `cats + 10·f1 + 1·f17 + 0.015·(f4+f21)` | Swing for 0.90 (all levers max) |
| 09 | 9th | `run_09_ensemble_core.py` | `mean(pctrank(01,05,08))` | Robust 3-way consensus |
| 10 | **Final** | `run_10_ensemble_robust.py` | `mean(pctrank(01..08))` | Reserved private-LB safe pick |

Submissions **01 → 08** are ordered so each isolates one lever against a known baseline — every score you get back teaches you something. **09/10 are ensembles** you compute after; keep 10 as your last, most-defensible submission.

## 4. Decision rules (adapt as scores come in)

1. **Always submit 01 first.** It floors you at ~0.77.
2. **Submit 05 second.** If it beats 0.77, the economic thesis is right and you're on track.
3. **Read the levers (02, 04, 06):**
   - If 02 (`10·f1`) > 01 → revolve wants a high weight; lean toward 05/08.
   - If 04 (rewards) > 01 → keep the `0.015·(f4+f21)` term everywhere.
   - If 06 (down-weight `f5`) > 01 → drop/shrink `f5` (favor 08).
4. **Triangulate revolve with 03 (6×) vs 02 (10×) vs 01 (3×)** — fit the peak; if the best is at an edge, the true optimum is beyond it.
5. **08 is your high-variance swing.** Submit it only after 02/04/06 signal that its levers each help.
6. **Never let your *reported* final score come from a fragile public-LB overfit.** Between two formulas within ~0.01 on public, pick the ensemble (10) or the more economically coherent one for the private split.

## 5. Guardrails / integrity (Amex reviews the framework sheet)

- `id` is never used as a feature. No rows added/removed/reordered.
- Missing spend/reward/benefit/lend → `0` (no activity); negatives (returns in `f7`) clipped to `0`. Documented in every file's framework sheet.
- Every submission is a transparent, explainable dollar equation — defensible under integrity review.
- Public LB = 70% (feedback), Private LB = 30% (decides). Don't chase the last 0.005 of public score at the cost of generalization; that's exactly what candidate 10 protects against.

## 6. If you want to push past what's here (beyond 10 tries)

- Fine-grid the revolve multiplier once 01/02/03 bracket the peak (e.g. 5,7,9).
- Test `f18` (consumer lend line, near-duplicate of `f17`) as a substitute.
- Try a spend×revolve interaction term only if additive formulas plateau again.
- Re-probe `f8` (entertainment) and benefit-dollar fields `f14`/`f16` in value space (never tested at magnitude).

---

### How to run

```bash
source .venv/bin/activate
python try2/run_all.py          # builds all 10 into try2/submissions/
# or one at a time:
python try2/run_05_full_ledger.py
```

Track results by filling the `leaderboard_score` column in `try2/candidates.csv` as you submit.
