# Analysis Results (REAL outcomes, Sample A)

- **Games analyzed:** 1,071 across 30 dates (2026-11-01 to 2026-11-30)
- **Primary model (M1):** DeepSeek-V4-Pro-0813 | **Exploratory model (M2):** Qwen3.8-Max
- **Fixed seed:** `20261201`

## 1. Sample Flow, Missingness & Descriptives

- Examined: **2,507** → Capped (`league_day_cap`): **1,382** → Excluded: **invalid_quote=39**, **no_quote_at_t_star=8**, **spread_gt_0.05=6** → Selected: **1,072** → Void/scalar settlement: **1** → Binary-settled analyzed: **1,071**.

| League group | Games | M1 BLIND ok | M1 MARKET ok | Mean $y$ | Mean $q$ | Mean spread | Median 24h vol | Mean $p^B$ | Mean $p^M$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| american_football | 196 | 192 | 196 | 0.566 | 0.521 | 0.0109 | 10,378 | 0.538 | 0.521 |
| basketball | 488 | 486 | 487 | 0.480 | 0.485 | 0.0124 | 3,282 | 0.499 | 0.485 |
| hockey | 188 | 188 | 188 | 0.532 | 0.502 | 0.0111 | 2,972 | 0.505 | 0.502 |
| soccer | 199 | 199 | 199 | 0.417 | 0.404 | 0.0107 | 7,841 | 0.398 | 0.405 |

**Missingness & Fallbacks:**
- `M1 blind`: 1065/1071 ok (0.56% missing), fallbacks = 0, served = {'DeepSeek-V4-Pro-0813': 1065}
- `M1 market`: 1070/1071 ok (0.09% missing), fallbacks = 0, served = {'DeepSeek-V4-Pro-0813': 1070}
- `M2 blind`: 1047/1071 ok (2.24% missing), fallbacks = 0, served = {'Qwen3.8-Max': 1047}
- `M2 market`: 1071/1071 ok (0.00% missing), fallbacks = 0, served = {'Qwen3.8-Max': 1071}

## 2. Primary Analysis (H1: Forecast-Encompassing Regression)

Model: $\text{logit}\,\pi_i = \beta_0 + \beta_1 x_i + \beta_2 z_i$ on Sample A, M1 ($N = 1,065$, 30 date clusters, CR1 SEs).

| Parameter | Estimate | Clustered SE | z-stat | p-value | 95% CI |
|---|---:|---:|---:|---:|---|
| β₀ (intercept) | 0.0853 | 0.0815 | 1.046 | 0.2954 | [-0.0745, 0.2452] |
| β₁ (market log-odds) | 1.0490 | 0.1058 | 9.915 | 3.57e-23 | [0.8417, 1.2564] |
| **β₂ (BLIND LLM log-odds)** | 0.0621 | 0.1255 | 0.494 | 0.6210 | [-0.1840, 0.3082] |

- **Collinearity:** $\text{corr}(x, z) = 0.7790$, $\text{VIF}(z) = 2.544$
- **H1-joint** $H_0: (\beta_0, \beta_1, \beta_2) = (0, 1, 0)$: $\chi^2_3 = 1.412$, $p = 0.7027$
- **Power / MDE (80%, α=0.05):** analytic SE = 0.1027 (MDE = 0.2878); realized clustered SE = 0.1255 (MDE = 0.3517)
- **LODO-CV:** Recalibrated market LS = 0.55125, Combined (x+z) LS = 0.55231, diff (b - a) = **+0.00106** (SE = 0.00060, p = 0.0768, 95% CI [-0.00011, +0.00224]). Brier diff = +0.00043 (p = 0.0769).

## 3. Secondary Analysis (H2: Paired Diebold-Mariano Accuracy)

| Condition | Score | N | LLM Mean | Market Mean | Diff (LLM - Mkt) | Clustered SE | p (raw) | p (Holm) | 95% CI | Skill |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| M1 BLIND | BRIER | 1065 | 0.21643 | 0.18915 | +0.02728 | 0.00496 | 3.86e-08 | **1.16e-07** | [+0.01755, +0.03701] | -0.1442 |
| M1 BLIND | LOG | 1065 | 0.61578 | 0.55013 | +0.06565 | 0.01083 | 1.36e-09 | **5.44e-09** | [+0.04442, +0.08688] | -0.1193 |
| M1 MARKET | BRIER | 1070 | 0.18982 | 0.18975 | +0.00006 | 0.00004 | 0.0686 | **0.0686** | [-0.00000, +0.00013] | -0.0003 |
| M1 MARKET | LOG | 1070 | 0.55174 | 0.55145 | +0.00029 | 0.00012 | 0.0124 | **0.0249** | [+0.00006, +0.00051] | -0.0005 |

- Realized BS MDE (80% power): BLIND = 0.01390, MARKET = 0.00010

## 4. Secondary Analysis (H5: Market Calibration)

- $\hat\alpha = 0.0761$ (SE = 0.0801, p = 0.3418, 95% CI [-0.0808, 0.2331])
- $\hat\gamma = 1.0753$ (SE = 0.0839, p vs 1 = 0.3695, 95% CI [0.9108, 1.2398])
- Joint Wald test $H_0: (\alpha, \gamma) = (0, 1)$: $\chi^2_2 = 1.066$, $p = 0.5870$
- **LODO-CV Recalibrated Market vs Raw Market:** BS diff = +0.00060 (p = 0.2230), LS diff = +0.00127 (p = 0.3160)
- **M1 BLIND vs Recalibrated Market:** BS diff = +0.02676 (p = 1.16e-07), LS diff = +0.06456 (p = 8.05e-09)
- **M1 MARKET vs Recalibrated Market:** BS diff = -0.00055 (p = 0.2629), LS diff = -0.00102 (p = 0.4194)

## 5. Robustness Checks

| Check | N | $\hat\beta_2$ | SE | p-value | 95% CI |
|---|---:|---:|---:|---:|---|
| Primary (CR1 cluster) | 1065 | 0.0621 | 0.1255 | 0.6210 | [-0.1840, 0.3082] |
| 1. Last trade price | 912 | 0.0216 | 0.1445 | 0.8814 | [-0.2616, 0.3047] |
| 2a. HC1 SEs | 1065 | 0.0621 | 0.1117 | 0.5783 | [-0.1568, 0.2810] |
| 4a. Clip ε = 0.005 | 1065 | 0.0622 | 0.1255 | 0.6200 | [-0.1837, 0.3081] |
| 4b. Clip ε = 0.02 | 1065 | 0.0629 | 0.1256 | 0.6165 | [-0.1832, 0.3090] |
| 5. Excl. NCAAMB | 781 | 0.1155 | 0.1973 | 0.5583 | [-0.2711, 0.5021] |
| 2b. Score Wild Cluster Bootstrap (9,999 Rademacher) | 1065 | 0.0621 | - | 0.6299 | score t = 0.493 |

- **Check 3 (spread <= 0.10):** Only 4 games had spread in (0.05, 0.10] and were excluded during market collection prior to LLM forecasting.
- **Check 6 (fallbacks):** Identical to primary specification because 0 fallback rows occurred in M1.
- **Check 7 (Sample B / pooled):** Only Sample A (Nov 1-30, 2026) is present in this dataset.
- **Verdict:** All applicable checks 1-5 match primary sign and alpha=0.05 decision = **True**.

## 6. Exploratory Analyses (E1-E5)

### E1. 3-Way Betting Profitability Comparison ($1 stake, Yes at ask, No at 1 - bid, before fees; common N = 1,064)

| Rule | Strategy | Bet rate | Total P&L ($) | Mean return / $ staked (95% CI) | Mean return / game (95% CI) | Daily Sharpe |
|---|---|---:|---:|---|---|---:|
| Favorite ($p > 0.5$) | Market Price ($q$) | 99.8% | -10.49 | -0.99% [-6.05%, +4.17%] | -0.99% [-6.03%, +4.16%] | -0.182 |
| Favorite ($p > 0.5$) | M1 MARKET ($p^M$) | 99.8% | -10.49 | -0.99% [-6.05%, +4.17%] | -0.99% [-6.03%, +4.16%] | -0.182 |
| Favorite ($p > 0.5$) | M1 BLIND ($p^B$) | 99.1% | -2.26 | -0.21% [-7.04%, +6.87%] | -0.21% [-6.94%, +6.80%] | -0.048 |
| Edge ($p >$ ask / $<$ bid) | Market Price ($q$) | 0.0% | +0.00 | - (abstain) | +0.00% [+0.00%, +0.00%] | - |
| Edge ($p >$ ask / $<$ bid) | M1 MARKET ($p^M$) | 0.1% | -1.00 | -100.00% [-100.00%, -100.00%] | -0.09% [-0.31%, +0.00%] | -0.183 |
| Edge ($p >$ ask / $<$ bid) | M1 BLIND ($p^B$) | 93.4% | -84.92 | -8.54% [-17.79%, +1.46%] | -7.98% [-16.66%, +1.37%] | -0.313 |

**Paired 3-Way Return Differences per Game (CR1 date-clustered SEs & 95% cluster-bootstrap CIs):**

| Rule | Comparison | Diff / game | Clustered SE | p-value | 95% Boot CI | Most profitable |
|---|---|---:|---:|---:|---|---|
| Favorite ($p > 0.5$) | M1 BLIND - Market ($q$) | +0.77% | 4.21% | 0.8542 | [-6.55%, +9.65%] | **M1 BLIND** |
|  | M1 MARKET - Market ($q$) | +0.00% | 0.00% | 1.0000 | [+0.00%, +0.00%] |  |
|  | M1 MARKET - M1 BLIND | -0.77% | 4.21% | 0.8542 | [-9.65%, +6.55%] |  |
| Edge ($p >$ ask / $<$ bid) | M1 BLIND - Market ($q$) | -7.98% | 4.90% | 0.1034 | [-16.66%, +1.37%] | **Market ($q$)** |
|  | M1 MARKET - Market ($q$) | -0.09% | 0.09% | 0.3192 | [-0.31%, +0.00%] |  |
|  | M1 MARKET - M1 BLIND | +7.89% | 4.88% | 0.1059 | [-1.47%, +16.42%] |  |

### E2. Heterogeneity (Subgroup H1 by Sport & Interactions)

| Sport | N | $\hat\beta_2$ | Clustered SE | p-value | 95% CI | corr(x, z) |
|---|---:|---:|---:|---:|---|---:|
| american_football | 192 | 0.3846 | 0.3131 | 0.2193 | [-0.2291, 0.9983] | 0.569 |
| basketball | 486 | -0.0072 | 0.1206 | 0.9526 | [-0.2436, 0.2293] | 0.811 |
| hockey | 188 | 0.8504 | 0.4533 | 0.0606 | [-0.0379, 1.7388] | 0.429 |
| soccer | 199 | -0.6372 | 0.3552 | 0.0728 | [-1.3334, 0.0590] | 0.875 |

- Interaction $z \times |x|$ (favorite strength): coef = 0.1833 (SE = 0.1176, p = 0.1189)
- Interaction $z \times \text{spread}$: coef = -19.0019 (SE = 11.6169, p = 0.1019)

### E3. Lead Time (Common sample N = 1,042)

| Lead Time | Market BS | M1 BLIND BS | DM Diff (BS) | DM p | $\hat\beta_2$ | Clustered SE | p-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| T-27h | 0.18987 | 0.21698 | +0.02711 | 4.31e-08 | 0.0550 | 0.1286 | 0.6686 |
| T-15h | 0.18954 | 0.21698 | +0.02744 | 2.72e-08 | 0.0389 | 0.1306 | 0.7660 |
| T-5h | 0.18906 | 0.21698 | +0.02792 | 2.32e-08 | 0.0688 | 0.1235 | 0.5776 |

### E4. Test-Retest Noise (4 BLIND Draws on 10% Subsample)

- **M1** ($N = 78$ games): ICC(1,1) on $z$ = **0.9491** (within-game SD: 0.2185 logit / 0.0357 prob). Single draw BS = 0.20854, 4-draw prob avg BS = 0.20452 (diff = -0.00402, p = 0.2061); 4-draw logit avg BS = 0.20437 (diff = -0.00416, p = 0.1918).
- **M2** ($N = 73$ games): ICC(1,1) on $z$ = **0.9418** (within-game SD: 0.1995 logit / 0.0349 prob). Single draw BS = 0.21604, 4-draw prob avg BS = 0.21481 (diff = -0.00123, p = 0.6785); 4-draw logit avg BS = 0.21480 (diff = -0.00124, p = 0.6728).

### E5. Second Model (M2: Qwen3.8-Max) and M1+M2 Log-Odds Ensemble

- **M2 H1:** $\hat\beta_2 = -0.0730$ (SE = 0.1600, p = 0.6484, 95% CI [-0.3867, 0.2407]), corr(x, z) = 0.7767, LODO-CV LS diff = +0.00131 (p = 0.0861)
- **M2 H2:** BLIND BS = 0.22205 (diff +0.03292, p_Holm = 7.90e-13); MARKET BS = 0.18972 (diff +0.00000, p_Holm = 1.0000)
- **M1+M2 Ensemble** (corr($z_{M1}, z_{M2}$) = 0.9230): $\hat\beta_2 = -0.0027$ (SE = 0.1548, p = 0.9861, 95% CI [-0.3061, 0.3007]); BLIND BS = 0.21698 (diff +0.02844); MARKET BS = 0.18979 (diff +0.00003)
