# American Express Campus Challenge 2026 Round 1 Knowledge Base

This document consolidates all competition information found in the repository at `/Users/aaravsingla/Desktop/amex`. It is written so an LLM can understand the competition, available resources, dataset, required deliverables, judging criteria, constraints, and what should be optimized to compete strongly.

## 1. Repository Inventory

The repository is a data-only competition starter pack. There is no existing code, notebook, package config, README, or model pipeline.

Files present:

| File | Size | Purpose |
| --- | ---: | --- |
| `.DS_Store` | 6,148 bytes | macOS metadata; no competition content. |
| `PowerPoint Presentation.pdf` | 487,193 bytes | 12-page competition overview and Round 1 brief. |
| `round1_intro.pdf` | 185,287 bytes | 3-page Round 1 problem statement and guidelines. |
| `campus_challenge_r1_data.csv` | 55,685,245 bytes | Main dataset with 500,000 cardmembers and 23 masked features. |
| `feature_description.csv` | 768 bytes | Feature dictionary mapping `f1`-`f23` to business meanings. |
| `campus_challenge_r1_submission_template.xlsx` | 3,942,937 bytes | Required Excel submission template. |

No source code files were found. No `requirements.txt`, `pyproject.toml`, `package.json`, `README.md`, notebooks, scripts, or git metadata were found.

## 2. Competition Overview

Competition name: American Express Campus Challenge 2026.

Theme: "It's about Premier Card."

Round 1 title: "Measure Customer Profitability of Premier Product" / "Measuring the Customer Profitability for Premier Product."

Organizer context:

- American Express India Centre of Excellence is described as an analytics powerhouse supporting Decision Science, Strategy, Product, Risk, Fraud, and Marketing decisions.
- The competition is meant to test analytics, strategy, product thinking, and real-world business problem solving.

Incentives mentioned:

- Exciting prizes for winners and top performers.
- Pre-placement interviews for top performers.
- Amex merchandise and participation certificates.

Competition stages:

| Round | Name | Format |
| --- | --- | --- |
| Round 1 | Measuring Customer Profitability for Premier Product | Data-driven analytical round. |
| Round 2 | Elevating the Premier Card Experience | Case study competition. |
| Round 3 | Deck Submission and Presentation | Case study presentation. |

Only Round 1 materials are present in this repository.

## 3. Round 1 Problem Statement

The task is to identify the most profitable Premier Cardmembers using masked cardmember attributes such as:

- Spend behavior.
- Revolving behavior.
- Riskiness.
- Benefit utilization.
- Engagement.
- Profile/card relationship characteristics.

The stated objective is:

> Design a framework or equation to quantify cardmember profitability to the issuer by incorporating revenues and costs, in order to identify and prioritize the most profitable customers.

The required model output is a profitability score/ranking for every cardmember in the dataset.

Important: the dataset does not include the true profitability target. This is an unsupervised/proxy-modeling problem where the participant must design a business-grounded profitability equation.

## 4. Premier Card Product Economics From Brief

The PDFs describe the Premier Card as an ultra-premium product. These details are important because they hint at which features should represent revenue and cost.

Product positioning:

- Flagship personal ultra-premium card.
- Annual fee: USD 500-750.
- Target customer: high-income, frequent travelers.
- No preset spending limit; charge card positioning.

Rewards:

- 5x CC points on flights booked directly / travel.
- 5x CC points on prepaid hotels via Travel.
- 1x CC points on all other purchases.
- 1 CC point is approximately worth 1-2 cents when transferred to partners.
- Transfer to 20+ airline and hotel partners.

Welcome and renewal:

- Welcome bonus: 80,000-150,000 CC points after a spending threshold in the first 6 months.
- No renewal bonus; value is delivered through annual credits.
- Retention offers may be available on request.

Travel benefits:

- Ultra-premium lounge access for cardholder plus 2 guests.
- Priority airport services and travel conveniences.
- Premier Airlines.
- USD 150-250 airline fee credit per selected airline/year.
- Trip cancellation/interruption insurance.
- Car rental loss and damage insurance.

Hotel and loyalty:

- Elite status with a luxury hotel loyalty program.
- Premium hotel room upgrades and credits.
- Hotel stay credits and special offers, for example USD 50-150 credit on 2-night stays.

Lifestyle annual credits:

- USD 150-250 cab credit.
- USD 180-280 digital entertainment credit.
- USD 105-205 commerce-store credits.
- USD 250-350 fitness credits.
- USD 50-150 clothing credit.

Protection and insurance:

- Purchase protection for 120 days, up to USD 5K-15K.
- Extended warranty by up to 2 years.
- Return protection for 90 days, up to USD 250-350 per item.
- Fraud protection with zero liability.
- Emergency card replacement worldwide.

Digital/app experience:

- Real-time spend notifications and alerts.
- Points tracker and transfer in-app.
- Virtual card numbers.
- Installment flexibility via Plan It.
- Targeted merchant offers.

Business implication: a profitable Premier cardmember is not just a high spender. The ideal cardmember generates enough revenue through spend, interchange, interest/revolve behavior, relationship depth, and retention to offset rewards, credits, lounge usage, servicing, churn risk, and credit risk.

## 5. Official Dataset Details

Official facts from the briefs:

- Dataset size: 500K records.
- Contains only cardmember attributes.
- Attribute names are masked.
- No PII is shared.
- There are approximately 23 attributes across several categories.
- Objective: develop a profitability framework to rank-order cardmembers by estimated profitability.

Observed facts from `campus_challenge_r1_data.csv`:

- Rows: 500,000.
- Columns: 24 total: `id` plus `f1`-`f23`.
- IDs are sequential from 0 to 499,999.
- Unique IDs: 500,000.
- Duplicate IDs: 0.
- The CSV header has a UTF-8 BOM on `id`. Some parsers may read it as `﻿id`; strip BOM before processing.
- There is no target/label/profitability column.
- Total missing feature cells: 2,317,105.
- Rows with at least one missing value: 485,847, or 97.1694% of rows.

## 6. Feature Dictionary

| Feature | Meaning |
| --- | --- |
| `id` | Identifier. Must not be used as a model variable. |
| `f1` | Average Revolve Balance in last 12m. |
| `f2` | Cancellation Calls in last 12m. |
| `f3` | Cancellation Calls due to Collection. |
| `f4` | Rewards Points Balance. |
| `f5` | Total Spend in last 12m. |
| `f6` | Airlines Spend in 12m. |
| `f7` | Other Spend in 12m. |
| `f8` | Entertainment Spend in 12m. |
| `f9` | Lodging Spend in 12m. |
| `f10` | Dining Spend in 12m. |
| `f11` | Average Risk Score in 12m. |
| `f12` | Login Counts to website. |
| `f13` | Lounge Access Count. |
| `f14` | Credits used in airlines. |
| `f15` | Cab benefits usage. |
| `f16` | Entertainment Credit Used Amount. |
| `f17` | Total Lend Line Amount. |
| `f18` | Total Consumer Lend Line Amount. |
| `f19` | Number of Supplementary Accounts. |
| `f20` | Count of Active Charge Cards. |
| `f21` | Rewards point redeemed in 12 months. |
| `f22` | Emails Open in Last 6 months. |
| `f23` | Emails Clicked in Last 6 months. |

Feature categories inferred from documentation:

| Category | Features |
| --- | --- |
| Spend and balance | `f1`, `f5`, `f6`, `f7`, `f8`, `f9`, `f10` |
| Risk/churn/servicing | `f2`, `f3`, `f11` |
| Rewards | `f4`, `f21` |
| Benefit usage | `f13`, `f14`, `f15`, `f16` |
| Engagement | `f12`, `f22`, `f23` |
| Profile / relationship depth | `f17`, `f18`, `f19`, `f20` |

## 7. Dataset Profile

Compact feature statistics from `campus_challenge_r1_data.csv`:

| Feature | Non-missing | Missing % | Zero % of non-missing | Min | Median | Mean | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `id` | 500000 | 0.0000 | 0.0002 | 0.000000 | 249999.500000 | 249999.500000 | 474999.050000 | 499999.000000 |
| `f1` | 500000 | 0.0000 | 53.1954 | 0.000000 | 0.000000 | 2467.312088 | 17249.017280 | 17967.726330 |
| `f2` | 500000 | 0.0000 | 82.6052 | 0.000000 | 0.000000 | 0.173948 | 1.000000 | 1.000000 |
| `f3` | 500000 | 0.0000 | 89.1392 | 0.000000 | 0.000000 | 0.108608 | 1.000000 | 1.000000 |
| `f4` | 242772 | 51.4456 | 0.0000 | 2.000000 | 50705.190000 | 126607.131109 | 669983.376000 | 697899.350000 |
| `f5` | 493660 | 1.2680 | 6.5488 | 0.000000 | 2165.850798 | 3464.813312 | 13052.428700 | 13596.279900 |
| `f6` | 384302 | 23.1396 | 14.6091 | 0.000000 | 4022.766000 | 10032.050115 | 50110.494720 | 52198.432000 |
| `f7` | 384302 | 23.1396 | 0.1642 | -274.646000 | 14396.270950 | 30821.546800 | 140832.531800 | 146700.554000 |
| `f8` | 384302 | 23.1396 | 31.2444 | 0.000000 | 303.993300 | 1522.992929 | 9043.079040 | 9419.874000 |
| `f9` | 384302 | 23.1396 | 36.5275 | 0.000000 | 264.746000 | 1651.736560 | 10395.834240 | 10828.994000 |
| `f10` | 384302 | 23.1396 | 9.5646 | 0.000000 | 1801.797000 | 4536.375279 | 20784.558720 | 21650.582000 |
| `f11` | 497490 | 0.5020 | 33.1703 | 0.000000 | 0.000643 | 0.033902 | 0.312716 | 0.326310 |
| `f12` | 474995 | 5.0010 | 0.1549 | 0.000000 | 19.000000 | 30.893567 | 113.000000 | 116.000000 |
| `f13` | 486284 | 2.7432 | 73.0067 | 0.000000 | 0.000000 | 0.481025 | 3.000000 | 3.000000 |
| `f14` | 486284 | 2.7432 | 67.0715 | 0.000000 | 0.000000 | 43.062608 | 200.000000 | 200.000000 |
| `f15` | 486284 | 2.7432 | 32.6858 | 0.000000 | 3.000000 | 3.992842 | 11.000000 | 11.000000 |
| `f16` | 486284 | 2.7432 | 0.0000 | 8.876771 | 63.115330 | 53.406679 | 64.403398 | 64.403398 |
| `f17` | 207746 | 58.4508 | 0.0000 | 1000.000000 | 21728.000000 | 24164.757131 | 61875.000000 | 63800.000000 |
| `f18` | 190556 | 61.8888 | 0.0000 | 1000.000000 | 19998.000000 | 21976.069885 | 52839.000000 | 54800.000000 |
| `f19` | 499978 | 0.0044 | 0.0000 | 1.000000 | 2.000000 | 1.800955 | 4.000000 | 4.000000 |
| `f20` | 499899 | 0.0202 | 0.0000 | 1.000000 | 1.000000 | 1.192771 | 2.000000 | 2.000000 |
| `f21` | 242772 | 51.4456 | 42.8353 | 0.000000 | 11186.360000 | 62730.261250 | 350559.504000 | 365166.150000 |
| `f22` | 405346 | 18.9308 | 12.8202 | 0.000000 | 3.000000 | 4.575804 | 15.000000 | 15.000000 |
| `f23` | 61035 | 87.7930 | 0.0000 | 1.000000 | 1.000000 | 1.309904 | 3.000000 | 3.000000 |

Missingness groups:

| Missing rows | Missing % | Features |
| ---: | ---: | --- |
| 438965 | 87.7930 | `f23` |
| 309444 | 61.8888 | `f18` |
| 292254 | 58.4508 | `f17` |
| 257228 | 51.4456 | `f4`, `f21` |
| 115698 | 23.1396 | `f6`, `f7`, `f8`, `f9`, `f10` |
| 94654 | 18.9308 | `f22` |
| 25005 | 5.0010 | `f12` |
| 13716 | 2.7432 | `f13`, `f14`, `f15`, `f16` |
| 6340 | 1.2680 | `f5` |
| 2510 | 0.5020 | `f11` |
| 101 | 0.0202 | `f20` |
| 22 | 0.0044 | `f19` |
| 0 | 0.0000 | `id`, `f1`, `f2`, `f3` |

Important observed data notes:

- `f2` and `f3` are binary 0/1 indicators.
- `f13` is capped at 3.
- `f14` is capped at 200.
- `f15` is capped at 11.
- `f16` is bounded between about 8.88 and 64.40.
- `f20` is 1 or 2.
- `f19` ranges from 1 to 4.
- `f23` is very sparse and only ranges 1 to 3 when present.
- `f7` can be negative, likely due to returns/adjustments/credits in "Other Spend."
- `f6`-`f10` have identical missingness, suggesting category spend fields are present/missing as a block.
- `f4` and `f21` have identical missingness, suggesting rewards point balance and redeemed points are present/missing as a block.
- `f13`-`f16` have identical missingness, suggesting benefit usage/credit fields are present/missing as a block.
- `f5` is not equal to `f6 + f7 + f8 + f9 + f10`. Among rows where all these fields exist, exact equality occurred only 3 times out of 380,164 rows. The median value of `f5 - (f6+f7+f8+f9+f10)` was -23,663.688346. Therefore, do not assume the category spend features sum to total spend.

## 8. Submission Template

File: `campus_challenge_r1_submission_template.xlsx`.

Workbook structure:

| Sheet | Dimensions | Purpose |
| --- | --- | --- |
| `Predictions` | `A1:B500001` | Contains all IDs and a blank `Prediction` column to fill. |
| `Profitability Framework` | `A1:B11` | Contains required explanatory sections. |

`Predictions` sheet:

- Column A header: `ID`.
- Column B header: `Prediction`.
- IDs are prefilled from 0 to 499999.
- Last row is row 500001 with ID 499999.
- The participant must fill `Prediction` for every ID.
- The prediction can be a profitability score. Since scoring uses top-20% overlap, any monotonic ranking score is acceptable as long as high score means more profitable.

`Profitability Framework` sheet sections:

| Row | Section |
| ---: | --- |
| 1 | Headers: `Section`, `Response` |
| 2 | `Variables Used` |
| 3 | `Profitability Equation` |
| 4 | `Prediction Logic` |
| 5 | `Variable Selection Logic` |
| 6 | `Coefficient/Weight Derivation` |
| 7 | `Feature Transformations` |
| 8 | `Business Logic` |
| 9 | `Assumptions` |
| 10 | `Validation Approach` |
| 11 | `Additional Notes (Optional)` |

Only one file is required for Round 1, and it must follow the exact submission template from Unstop.

## 9. Evaluation And Judging Criteria

Official metric: Accuracy.

The accuracy is measured as the percentage overlap between:

- Actual top 20% most profitable cardmembers.
- Participant-identified top 20% most profitable cardmembers.

For 500,000 rows, the top 20% corresponds to 100,000 cardmembers.

Operational interpretation:

- You submit a score for every ID.
- The evaluator likely ranks all rows by your `Prediction`.
- Your predicted top 100,000 IDs are compared with the hidden true top 100,000 IDs.
- Score is the overlap percentage.
- Example: if 63,000 of your top 100,000 are also in the true top 100,000, accuracy is 63%.

Leaderboard split:

| Leaderboard | Split | Visibility |
| --- | --- | --- |
| Public leaderboard / Leaderboard 1 | 70% of data | Live and publicly rank-ordered. |
| Private leaderboard / Leaderboard 2 | 30% of data | Hidden until Round 1 completion. |

Teams are rank ordered by the maximum final score attained. The public leaderboard can be used for feedback, but private leaderboard performance is what matters at the end.

## 10. Official Rules And Constraints

Participants must:

- Use only existing variables in formulating the equation.
- Not use identifier variables (`id`) in the solution.
- Not add new rows.
- Not alter the shared data.
- Run the solution on all unique identifiers.
- Submit one file in Round 1.
- Use the exact submission template from Unstop.
- Create an equation that is scalable in the real world, keeping the evaluation criteria in mind.

Submission limits:

- Maximum submissions allowed per team in Round 1: 10.
- Erroneous submissions do not count toward the limit.

Integrity:

- Amex will evaluate solutions for integrity and guard against misuse/gaming.
- Plagiarism leads to disqualification for all involved teams.
- Amex decisions are final and binding.

## 11. What Must Be Optimized

The actual optimization objective is not to predict exact dollars of profit. It is to maximize overlap with the hidden true top 20% profitable cardmembers.

Practical objective:

- Build a score that ranks the highest-profit cardmembers above the rest.
- The absolute score scale does not matter; the ordering matters.
- Focus especially on correctly identifying the top 100,000 rows.

Because there is no target variable:

- This is not a standard supervised ML problem.
- The solution should be a business-proxy profitability equation.
- Public leaderboard submissions can be used to tune weights, but overfitting to public LB may hurt private LB.
- The best equation should be explainable, scalable, and economically plausible.

## 12. Profitability Logic For A Strong Solution

The core business equation should approximate:

`estimated_profitability = revenue_components - cost_components - risk_components - churn/servicing_components`

Potential positive/revenue signals:

- `f5` total spend: higher spend generally drives interchange and relationship value.
- `f6` airlines spend and `f9` lodging spend: premium travel categories align with product positioning and 5x travel rewards.
- `f10` dining spend and `f8` entertainment spend: lifestyle engagement and interchange signals.
- `f1` average revolve balance: potential interest income, but only profitable if risk is controlled.
- `f17` total lend line and `f18` consumer lend line: capacity/relationship depth indicators.
- `f19` supplementary accounts: household/account expansion and additional spend potential.
- `f20` active charge cards: broader card relationship.
- `f12`, `f22`, `f23`: engagement/retention and responsiveness.
- Moderate `f21` rewards redemption: engaged customer who uses points, but also creates redemption cost.

Potential negative/cost/risk signals:

- `f11` average risk score: expected credit loss or default risk.
- `f3` cancellation calls due to collection: strong adverse risk/collections signal.
- `f2` cancellation calls in last 12m: churn/retention risk and servicing cost.
- `f13` lounge access count: direct benefit cost.
- `f14` airline credits used: direct credit cost.
- `f15` cab benefits usage: direct credit cost.
- `f16` entertainment credit used amount: direct credit cost.
- High `f4` rewards points balance: outstanding liability/cost if redeemed.
- High `f21` rewards redeemed: reward cost already incurred, though it also indicates engagement.

Important ratio/interaction ideas:

- Benefit usage should be evaluated relative to spend. Heavy benefits with low spend is likely unprofitable.
- Revolve balance should be risk-adjusted. High revolve with high `f11`/`f3` may be bad despite interest income.
- Travel spend can be valuable but may also generate higher rewards cost because travel earns 5x.
- Missingness can carry information. For example, missing rewards fields or benefit fields may indicate no activity/eligibility/record, not random blanks.
- Engagement should be useful mainly when paired with spend or relationship depth. Engagement alone is not profit.

## 13. Data Treatment Recommendations

Use care with missing values:

- Do not blindly median-impute every missing value without thinking. Missingness is structured by feature groups.
- For spend/benefit/reward amount fields, zero-fill may be economically plausible if missing means no activity, but this is an assumption and should be stated.
- Consider adding missingness indicators in the scoring logic if allowed as transformations from existing variables. If the submission framework emphasizes an equation using existing variables, document missing-value treatment clearly.
- Strip the BOM from the `id` column before processing.

Use robust transformations:

- Winsorize or rank-normalize large monetary fields to avoid extreme features dominating.
- Use log transforms for heavy-tailed monetary features such as `f4`, `f6`, `f7`, `f17`, `f18`, and `f21`.
- Use percentile/rank scaling to combine fields with different units.
- Treat capped count/credit fields as bounded cost indicators.

Avoid invalid assumptions:

- Do not use `id` as a predictive variable.
- Do not assume `f5` equals the sum of category spends.
- Do not assume blanks and zeros mean the same thing unless explicitly chosen as part of the framework.
- Do not optimize only for public leaderboard feedback; maintain business logic for private leaderboard generalization.

## 14. Suggested High-Level Scoring Framework

A strong first-principles equation could have these blocks:

1. Gross revenue proxy:
   - Spend revenue from `f5`, `f6`, `f7`, `f8`, `f9`, `f10`.
   - Interest revenue proxy from risk-adjusted `f1`.
   - Relationship value from `f17`, `f18`, `f19`, `f20`.

2. Cost proxy:
   - Benefit costs from `f13`, `f14`, `f15`, `f16`.
   - Rewards liability/reward cost from `f4` and `f21`.

3. Risk and churn penalty:
   - Credit risk penalty from `f11` and `f3`.
   - Cancellation/servicing penalty from `f2`.

4. Engagement adjustment:
   - Positive adjustment from `f12`, `f22`, `f23`, especially when paired with spend/relationship value.

5. Efficiency ratios:
   - Benefit-cost-to-spend ratio.
   - Rewards-cost-to-spend ratio.
   - Revolve-to-risk adjusted profitability.

Example conceptual formula:

```text
score =
  gross_spend_value
  + risk_adjusted_revolve_value
  + relationship_depth_value
  + engagement_value
  - benefit_cost_value
  - reward_cost_value
  - credit_risk_penalty
  - churn_and_servicing_penalty
```

This is conceptual only. The actual coefficients should be tuned using business reasoning, leaderboard feedback, stability checks, and sensitivity analysis.

## 15. What A Winning Team Likely Needs To Do

To compete strongly:

- Build a clean, reproducible pipeline that reads the CSV, handles the BOM, transforms features, computes scores for all 500,000 IDs, and writes the exact Excel template.
- Use a business-first profitability equation, not a generic unsupervised clustering approach.
- Focus on top-20% ranking quality, not exact score calibration.
- Treat benefits and rewards as costs, not just engagement.
- Risk-adjust revolve income.
- Penalize churn/cancellation and collections signals.
- Use missingness thoughtfully because it is highly structured.
- Tune weights through controlled public leaderboard submissions without overfitting.
- Keep the `Profitability Framework` sheet clear and credible because Amex may review it for integrity and business plausibility.

## 16. Deliverable Checklist

Before submission:

- `Predictions` sheet has 500,000 predictions, one for every ID.
- IDs remain unchanged and in the template.
- No added/deleted/reordered rows unless the template explicitly allows it. Safest approach: preserve the template order.
- `Prediction` values are numeric and non-empty.
- Higher `Prediction` means more profitable.
- `id` was not used as a model feature.
- Framework sheet is filled with:
  - Variables used.
  - Profitability equation.
  - Prediction logic.
  - Variable selection logic.
  - Coefficient/weight derivation.
  - Feature transformations.
  - Business logic.
  - Assumptions.
  - Validation approach.
  - Optional notes.
- Missing value policy is documented.
- Feature transformations and all assumptions are documented.
- The equation is scalable and explainable.

## 17. Key Takeaway

This competition is about ranking cardmembers by issuer profitability. The hidden target likely reflects a net-profit view, not just spend. The strongest approach should balance revenue from spend/revolve/relationship depth against costs from rewards, credits, lounge benefits, risk, servicing, and churn. The public leaderboard can help tune weights, but private leaderboard success likely depends on a robust and economically coherent profitability framework.
