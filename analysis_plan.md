# Analysis Plan: Do LLM Forecasts Add Information Beyond Prediction-Market Prices?

**Course:** Economics and Computation (Fall 2026), final project  
**Paper under review:** Yang, Mahns, Li, Gu, Wu & Xu, *LLM-as-a-Prophet: Understanding Predictive Intelligence with Prophet Arena* (arXiv 2510.17638, v2, Dec 2025)  
**Status:** DRAFT v0.1 (2026-12-01). Freeze as v1.0 before any outcome data is merged (see §11).

This document fixes the research questions, data, forecasts, tests and decision rules *before* the outcomes are looked at. Anything changed after that point is reported as a deviation (§11).

---

## 0. Summary

|                  |                                                                                                                                                                                                      |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Question**     | Do LLM probability forecasts made *without* seeing the market price contain information about outcomes that the price doesn't already contain? How much do LLMs defer to the price once they see it? |
| **Data**         | Sports games on Kalshi between Nov 1 and Dec 31, 2026. One binary market per game. Historical bid/ask at a fixed lead time. Settled outcome.                                                         |
| **Forecasts**    | Each game gets two forecasts per model: BLIND (no price shown) and MARKET (price shown). No web access. The model's training cutoff is before Nov 1, 2026.                                           |
| **Primary test** | Logistic forecast-encompassing regression of the outcome on logit(price) and logit(BLIND forecast); test whether the LLM coefficient is zero (standard errors clustered by date).                    |
| **Secondary**    | Paired Diebold–Mariano tests (Brier score and log score); an anchoring regression; CORP reliability diagrams and Murphy decomposition; market calibration.                                           |
| **Exploratory**  | Betting returns, heterogeneity by league and lead time, test–retest noise, a second model.                                                                                                           |
| **Samples**      | **A** = games Nov 1 to Dec 10 (presentation, Dec 18). **B** = games Dec 11 to Dec 31 (independent replication for the final report, Jan 7).                                                          |

---

## 1. Motivation and link to the paper

The paper evaluates 23 LLMs on 1,367 Kalshi events. Every model sees the **same context, which includes the current market price**. Its headline findings:

- The best LLMs roughly tie the market on Brier score: GPT-5 (high) scores 0.184 ± 0.006 against 0.187 ± 0.006 for the market.
- LLMs have lower ECE than the market (0.042 vs 0.069).
- No model earns a positive betting return.

Four weaknesses motivate this project:

1. **No independent forecast.** The LLMs see the price, so their forecast is mostly the price plus a perturbation. A Brier score close to the market's is expected and says little about whether the LLM *knows* anything. The relevant question, whether LLM forecasts contain information beyond the price, is a forecast-encompassing question, and the paper never asks it.
2. **No paired inference.** The paper gives one bootstrap confidence interval per model, although all models forecast the same events. Paired tests on loss differences (Diebold & Mariano, 1995) are the appropriate comparison and have far more power. The bootstrap also treats events as independent.
3. **Fragile calibration comparison.** The paper uses binned ECE with 10 equal-width bins, pools markets (so events with many longshot markets dominate), and reports no uncertainty. It mentions the Murphy decomposition but doesn't compute it.
4. **Weak market baseline and return metric.** Raw prices carry known biases, such as the favorite–longshot bias. Under the paper's betting rule, the market baseline buys Yes on every market, so its return mostly reflects that bias. Bets are priced at the implied probability, without paying the bid–ask spread.

This project addresses 1–3 directly and 4 in exploratory analyses.

---

## 2. Research questions and hypotheses

Notation is defined in §5.

| ID       | Question                                                                            | Null hypothesis                                               | Status      |
| -------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------- | ----------- |
| **H1**   | Does the BLIND LLM forecast carry information beyond the price?                     | $\beta_2 = 0$ in the encompassing regression (§6.1)           | **Primary** |
| H1-joint | Is the price an efficient, calibrated forecast with nothing to add?                 | $(\beta_0,\beta_1,\beta_2) = (0,1,0)$                         | Secondary   |
| H2       | Does the LLM have lower expected loss than the market?                              | $E[d_i] = 0$ for Brier and log score, BLIND and MARKET (§7.1) | Secondary   |
| H3       | Does the LLM weight the market optimally once it sees the price?                    | $w_{\text{LLM}} = w^\*$ (§7.2)                                | Secondary   |
| H4       | How do market, BLIND and MARKET forecasts differ in calibration and discrimination? | Descriptive, with consistency bands (§7.3)                    | Secondary   |
| H5       | Is the market itself miscalibrated (e.g., the favorite–longshot bias)?              | $\gamma = 1$, $\alpha = 0$ in $y \sim \text{logit}(q)$ (§7.4) | Secondary   |
| E1–E5    | Betting, heterogeneity, lead time, test–retest noise, second model                  | None (no confirmatory claims)                                 | Exploratory |

**Multiplicity.** H1 is the single confirmatory test at α = 0.05, on Sample A, model M1, two-sided. H2 uses Holm's correction across its four comparisons (2 conditions × 2 scores) within M1. Everything else is reported with 95% confidence intervals and no significance claims.

---

## 3. Data

### 3.1 Why a retrospective design is valid here

The forecasts are made *after* the games have been played, but this doesn't leak outcomes, for two reasons:

- **No model has seen the results.** Every model used has a published training cutoff before Nov 1, 2026, so it cannot have seen them in training.
- **No model has tools.** None gets web search, browsing or retrieval.

This is also why we **don't give the models news sources**, unlike the paper. Any search run today would return post-game articles. The BLIND condition therefore measures the information in the model's **internalized knowledge** plus the game description. That makes it a *lower bound* on what an LLM with live retrieval could add (see Limitations).

The market price is taken from Kalshi's historical record at a fixed time before each game, so the MARKET condition reproduces exactly what a live forecaster would have seen at that moment.

### 3.2 Source

Kalshi's public REST API, base URL `https://api.elections.kalshi.com/trade-api/v2`. No key is needed for market data. Endpoints, all checked on 2026-11-30:

| Purpose                           | Endpoint                                                                                                                                                                                                                                                                                                                                                   |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| List settled markets in a league  | `GET /markets?series_ticker={S}&status=settled&min_close_ts=…&max_close_ts=…` (close window from 1 day before the first game date to 5 days after the last; paginate with `cursor`). Fields used: `event_ticker`, `occurrence_datetime`, `rules_primary`, `yes_sub_title`, `result` (`"yes"`/`"no"`), `status` (`"finalized"`), `settlement_value_dollars` |
| Event title (selected games only) | `GET /events/{event_ticker}`; fields `title`, `sub_title`                                                                                                                                                                                                                                                                                                  |
| Hourly price history              | `GET /series/{S}/markets/{ticker}/candlesticks?start_ts=…&end_ts=…&period_interval=60`; fields `yes_bid.close_dollars`, `yes_ask.close_dollars`, `price.close_dollars`, `volume_fp`, `end_period_ts`                                                                                                                                                       |
| Live/historical boundary          | `GET /historical/cutoff` (currently `2026-10-01`, so all our games use the live endpoints above)                                                                                                                                                                                                                                                           |

### 3.3 Leagues

These are game-winner series that exist on Kalshi (checked 2026-11-30):

`KXNBAGAME` (NBA), `KXNHLGAME` (NHL), `KXNFLGAME` (NFL), `KXNCAAFGAME` (college football), `KXNCAAMBGAME` (college basketball, men's), `KXEPLGAME` (Premier League), `KXLALIGAGAME` (La Liga), `KXSERIEAGAME` (Serie A), `KXBUNDESLIGAGAME` (Bundesliga), `KXLIGUE1GAME` (Ligue 1), `KXUCLGAME` (Champions League).

For heterogeneity analyses, leagues are grouped as **basketball** (NBA, NCAAMB), **American football** (NFL, NCAAF), **hockey** (NHL) and **soccer** (the rest).

### 3.4 Sampling windows

- **Sample A (presentation):** games with reference time $T_i$ in **[2026-11-01, 2026-12-10]**. Collected Dec 11–12.
- **Sample B (replication):** games with $T_i$ in **[2026-12-11, 2026-12-31]**. Collected Jan 1–2.

Sample B is an **independent replication**: the same code and the same specification, run once with nothing changed after Sample A's results are seen.

### 3.5 Unit of analysis and market selection

- **One market per game (event).** Two-way games list one market per team, and soccer adds a "Tie" market. Using both sides of a game would add perfectly dependent observations.
- **Which market.** Exclude the "Tie" market. Among the remaining $k$ markets, take the one with index $\text{int}(\text{sha256}(\texttt{event\_ticker}), 16) \bmod k$ (tickers sorted alphabetically). This is deterministic, reproducible, and unrelated to the outcome or to home/away status.
- **League-day cap (cost and balance).** If a league has more than **10** eligible games on a date, keep the 10 with the smallest sha256 hash of the event ticker. Without the cap, NCAAMB would dominate the sample.

### 3.6 Forecast time and market price

- **Reference time.** $T_i$ is the market's `occurrence_datetime`. It appears to be scheduled start + 3 h:
  - NFL, Nov 8: games in the standard kickoff slots (1:00, 4:05, 4:25 and 8:20 pm ET) have $T$ = 21:00Z, 00:05Z, 00:25Z and 04:20Z, i.e. exactly start + 3 h.
  - **Check before freezing** for the other leagues: run `collect.py check-times` and compare 20 random games with their real start times. If the offset differs by league, define $t^\*$ per league so that it is about 12 h before start, and record the rule here.
- **Snapshot time.** $t^\*_i = T_i - 15\text{h}$, about 12 hours before start. Use the last hourly candle with `end_period_ts` ≤ $t^\*_i$. A candle ending more than 2 h before $t^\*_i$ counts as no quote.
- **Market price** $q_i$ = (yes_bid + yes_ask) / 2 from that candle's `close_dollars` values.
- **Spread** $s_i$ = yes_ask − yes_bid.
- **Also recorded:** last trade price, volume in the 24 h before $t^\*$, and the bid/ask at $T_i - 27\text{h}$ and $T_i - 5\text{h}$ (for E3).

### 3.7 Outcome

$y_i = 1$ if `result == "yes"`, $y_i = 0$ if `result == "no"`. Markets with any other settlement (voided, "fair price") are excluded.

### 3.8 Inclusion and exclusion (decided before forecasts are made)

A game is included if all of the following hold:

1. Both bid and ask exist at $t^\*$, with $0 < \text{bid} < \text{ask} < 1$.
2. Spread $s_i \le 0.05$.
3. The market settled to Yes or No.
4. $T_i$ falls inside the sampling window.

Every filter uses only information available at $t^\*$, except (3), which excludes voids regardless of direction. Selection therefore cannot favor the LLM or the market.


Excluded counts are reported with a flow diagram (eligible → excluded by rule → analyzed).

### 3.9 Expected sample size

Roughly 30–45 eligible games a day after the caps, which gives about **1,200–1,800 games in Sample A** and **600–900 in Sample B**. The exact counts will be reported.

---

## 4. LLM forecasts

### 4.1 Models

|                  | Model                                                                                                                        | Notes                                                                                                                                                                                                                                                                                                                             |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **M1 (primary)** | DeepSeek-V4-Pro-0813 (`DeepSeek-V4-Pro-0813`), via the Paratera OpenAI-compatible gateway (`https://llmapi.paratera.com/v1`) | Dated snapshot, so the weights are fixed and its training data ends no later than its release date. Provider-default temperature, `max_tokens` 8,192, JSON output mode. Its release date must be confirmed on the provider's model page as before 2026-11-01.                                                                     |
| M2 (exploratory) | Qwen3.8-Max (`Qwen3.8-Max`), same gateway and settings                                                                       | Release date 2026-08-03 per the Paratera model page. It is **not** a dated snapshot, and its description says it "keeps evolving" (持续进化), so the provider may update it. Mitigation: log the served model on every call, re-check the release date after collection, and report it. Used only for E5, never for the primary test. |

**Rules for every model:**

- **No tools and no web search.** Gateway options that turn on search are never sent.
- **Fixed versions only.** Undated aliases (e.g., `DeepSeek-V4-Pro`, `Qwen3.8-Max`) can be repointed by the provider to newer versions at any time, including ones trained on November data. A dated snapshot avoids this, and its release date bounds its training cutoff from above.
- **Log what was actually served:** the requested model ID, the served model ID and the provider's request ID.
- **Fallback responses are excluded.** If a provider-side fallback answers instead of the requested model (e.g., after a refusal), the row is flagged and excluded from the primary analysis, and the count is reported.
- **Sampling noise.** Temperature is left at the provider's default, so forecasts are stochastic. This noise is quantified in E4 rather than suppressed.
- **Reasoning text.** If a model returns its reasoning inline (`<think>…</think>`), only the text after it is parsed. A cut-off answer (`finish_reason = length`) counts as a failed call and is retried.

### 4.2 Conditions

Each game gets two **independent** calls per model, with no shared context:

- **BLIND:** league, the two teams as Kalshi lists them, scheduled date, the exact resolution rule (`rules_primary`) and the forecast date $t^\*$. No price.
- **MARKET:** the same, plus "On a prediction market, this contract is currently bid at {bid} and offered at {ask} (midpoint {q})."

Prompts are fixed (Appendix A). The model returns JSON `{"rationale": string, "probability": number}` through the provider's structured-output feature.

### 4.3 Parsing and missing data

- **Validation and retries.** A probability must be in [0, 1]. If a call fails, a parse fails or the value is out of range, retry up to 2 times. After that, the forecast is missing.
- **Missing forecasts.** Report the missing rate by condition and league. The primary analysis is complete-case. If more than 5% are missing, add a sensitivity analysis comparing the market price and league mix of missing and non-missing games.

### 4.4 Cost control

Run the first 50 games, record token usage, and extrapolate the total cost before running the rest. If the projected cost is too high, lower the league-day cap (§3.5) **before** any outcome is looked at, and record the change here.

---

## 5. Notation and transformations

| Symbol                                                                                       | Meaning                                                               |
| -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| $i$                                                                                          | game; $d(i)$ = calendar date of $T_i$ (UTC); $\ell(i)$ = league group |
| $y_i \in \{0,1\}$                                                                            | outcome                                                               |
| $q_i$                                                                                        | market midpoint at $t^\*_i$                                           |
| $p^B_i$, $p^M_i$                                                                             | BLIND and MARKET forecasts of model M1                                |
| $c(p) = \min(\max(p, 0.01), 0.99)$                                                           | clipping, applied before every logit and log                          |
| $x_i = \text{logit}\,c(q_i)$, $z_i = \text{logit}\,c(p^B_i)$, $m_i = \text{logit}\,c(p^M_i)$ | log-odds                                                              |

**Scoring rules** (negatively oriented, so lower is better; both strictly proper):

$\text{BS}(p,y) = (p-y)^2, \qquad \text{LS}(p,y) = -\big[y\log c(p) + (1-y)\log(1-c(p))\big].$

**Why log-odds?** Bayesian updating is additive in log-odds, and logistic pooling of forecasts is linear in log-odds (Satopää et al., 2014). Regression coefficients on this scale are therefore weights in an optimal combination.

---

## 6. Primary analysis (H1)

### 6.1 Model

$y_i \sim \text{Bernoulli}(\pi_i), \qquad \text{logit}\,\pi_i = \beta_0 + \beta_1 x_i + \beta_2 z_i .$

Fit by maximum likelihood on Sample A for M1.

- **Test:** $H_0: \beta_2 = 0$ against $\beta_2 \ne 0$, using a Wald z-test with a cluster-robust (sandwich) covariance **clustered by date** $d(i)$, with the CR1 small-sample correction. α = 0.05.
- **Why cluster by date:**
  - Games on the same date share prompt dates and market-wide conditions.
  - Clustering by date is conservative compared with game-level independence.
  - With about 40 dates there are enough clusters for the usual asymptotics. A wild cluster bootstrap (Rademacher weights, 9,999 draws) serves as a check (§8).
- **Report:** $\hat\beta_2$ with its 95% CI, $\hat\beta_0$, $\hat\beta_1$, $\text{corr}(x,z)$, and the variance inflation factor (VIF) of $z$.

**Interpretation.**

| Outcome                                          | Reading                                                                               |
| ------------------------------------------------ | ------------------------------------------------------------------------------------- |
| $\hat\beta_2 > 0$, CI excludes 0                 | The LLM knows something the price doesn't.                                            |
| CI includes 0 and is narrow (e.g., within ±0.15) | No meaningful incremental information.                                                |
| $\hat\beta_2 < 0$, CI excludes 0                 | Where the LLM disagrees with the market it is systematically wrong: contrarian noise. |

$\beta_2$ is identified only by the part of $z$ that is orthogonal to $x$. If the LLM mostly agrees with the market (high correlation), the CI will be wide, and that is reported as a finding, not hidden.

### 6.2 Out-of-sample check

An in-sample likelihood can only improve when a regressor is added, so H1 is complemented by **leave-one-date-out cross-validation**. For each date $d$:

1. Fit both models on all other dates: (a) $y \sim x$, the recalibrated market, and (b) $y \sim x + z$.
2. Predict the games on date $d$.

Report the mean log-score difference (b) − (a) across all games, with a standard error clustered by date. A negative difference means the LLM helps out of sample. This is supporting evidence, not a second confirmatory test.

### 6.3 Rough power for H1

Let $\sigma^2_{z\mid x}$ be the variance of $z$ left after regressing on $x$, and let $\bar w = \overline{\pi(1-\pi)}$. Then $\text{SE}(\hat\beta_2) \approx 1/\sqrt{n\,\bar w\,\sigma^2_{z\mid x}}$.

|                                                                                                                                                                                                                   |         |                |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | -------------- |
| Plausible values are $n = 1{,}500$, $\bar w \approx 0.2$, $\text{SD}(z) \approx 1$ and $\text{corr}(x,z) \approx 0.8$, so $\sigma^2_{z\mid x} \approx 0.36$. That gives SE ≈ 0.10, so 80% power at α = 0.05 for $ | \beta_2 | \gtrsim 0.27$. |

Recompute this with the observed $n$ and correlation and report it as the minimum detectable effect.

---

## 7. Secondary analyses

### 7.1 H2: accuracy, with the Diebold–Mariano test

For forecast $p \in \{p^B, p^M\}$ and score $S \in \{\text{BS}, \text{LS}\}$:

$d_i = S(p_i, y_i) - S(q_i, y_i).$

- **Estimate:** the mean $\bar d$, from an OLS regression of $d_i$ on a constant with standard errors clustered by date. $\bar d < 0$ means the LLM is better.
- **Also report** the skill score $1 - \bar S_{\text{LLM}} / \bar S_{\text{market}}$.
- **Correction:** Holm across the four (p, S) combinations.

**Why paired.** $\text{Var}(d) = \text{Var}(S_p) + \text{Var}(S_q) - 2\,\text{Cov}(S_p, S_q)$, and the covariance is large because both forecasters face the same games. Separate confidence intervals, as in the paper, ignore this.

**Rough minimum detectable effect.** If $\text{SD}(d_{\text{BS}}) \approx 0.1$ and $n = 1{,}500$, then SE ≈ 0.0026 and MDE ≈ 0.007 at 80% power. The paper's GPT-5 vs market gap (0.003) would *not* be detectable. This is stated up front.

### 7.2 H3: anchoring

Fit by OLS, with standard errors clustered by date:

$m_i = a + b\,x_i + c\,z_i + e_i .$

- **LLM's implied weight on the market:** $w_{\text{LLM}} = b/(b+c)$.
- **Optimal weight, from §6.1:** $w^\* = \hat\beta_1/(\hat\beta_1 + \hat\beta_2)$.
- **Test:** estimate $w_{\text{LLM}} - w^\*$ with a 95% CI from a **cluster bootstrap over dates**, refitting both models in each of 2,000 replicates.
  - $w_{\text{LLM}} > w^\*$: the LLM *over-defers* to the market and throws away its own information.
  - $w_{\text{LLM}} < w^\*$: it under-defers.  
    |  |  |  |  |  |  |  |  
    | --- | --- | --- | --- | --- | --- | --- |
- **Descriptive:** the mean $|p^M - q|$ against the mean $|p^B - q|$, and the share of $|p^M - q| \le 0.01$ (the "copying" rate).

If $\hat\beta_2 \le 0$, then $w^\* \ge 1$ and the comparison is reported only descriptively.

### 7.3 H4: calibration and discrimination

- **CORP reliability diagrams** (Dimitriadis, Gneiting & Jordan, 2021) for $q$, $p^B$ and $p^M$. They use isotonic (PAV) recalibration and 90% consistency bands under the hypothesis of calibration.
- **Murphy decomposition** of the mean score, for both BS and LS:

  $\bar S = \text{MCB} - \text{DSC} + \text{UNC}$
  - **MCB** (miscalibration): how much the score would improve after optimal recalibration.
  - **DSC** (discrimination): the ability to separate outcomes.
  - **UNC** (uncertainty): fixed by the outcomes, identical for all forecasters.
- **Why CORP rather than binned ECE:** binned ECE depends on the binning and is biased upward in small samples. CORP chooses bins optimally and automatically, and the decomposition is exact.
- **Link to the paper:** also report the paper-style ECE with 10 equal-width bins, plus 5 and 20 bins, to show how sensitive it is to the binning.
- **Uncertainty:** a cluster bootstrap over dates (2,000 replicates) for the differences in MCB and DSC between each LLM condition and the market.
- **Tools:** R package `reliabilitydiag`.

### 7.4 H5: market calibration

$\text{logit}\,P(y_i = 1) = \alpha + \gamma\,x_i .$

- $\gamma > 1$: prices are not extreme enough. Favorites win more often and longshots less often than priced, which is the favorite–longshot pattern.
- $\gamma < 1$: prices are too extreme.

Test $(\alpha, \gamma) = (0, 1)$ jointly, with standard errors clustered by date. Show the CORP diagram for $q$ alone. This tells us whether "LLMs are better calibrated than the market" (the paper's claim) survives against a **recalibrated market**: compare the LLM's MCB with the market's MCB, and the LLM's score with that of the recalibrated market $\text{logit}^{-1}(\hat\alpha + \hat\gamma x)$ under leave-one-date-out CV.



---

## 8. Robustness checks (apply to H1 and H2)

1. Last trade price instead of the midpoint.
2. Game-level heteroskedasticity-robust (HC1) standard errors instead of clustering by date; wild cluster bootstrap.
3. Spread up to 0.10 instead of 0.05.
4. Clipping $\varepsilon \in \{0.005, 0.02\}$.
5. Excluding NCAAMB (largest and least liquid league).
6. Including rows answered by a fallback model.
7. Sample B on its own, and Samples A and B pooled.

A conclusion is called **robust** if the sign of $\hat\beta_2$ and the decision at α = 0.05 stay the same in checks 1–5.

---

## 9. Exploratory analyses (no confirmatory claims)

- **E1. Betting.** A $1 stake per game, buying Yes at the ask and No at 1 − bid (Kalshi's No price), before exchange fees. Three strategies:
  - **Edge rule:** buy Yes if $p > \text{ask}$, buy No if $p < \text{bid}$, otherwise abstain.
  - **The paper's rule:** always bet on the side the model favors relative to the midpoint.
  - **Log-utility (Kelly) allocation:** stake $p$ on Yes and $1-p$ on No, as in the paper's appendix with risk aversion 1.
  
  Report the mean return per dollar, the mean log return and the bet rate, with cluster-bootstrap CIs. Returns are noisy, so this is descriptive only.
|  |  |  |
| --- | --- | --- |
- **E2. Heterogeneity.** Add interactions of $z$ with league group, with favorite strength $|x|$, and with spread to the H1 model.
- **E3. Lead time.** Repeat H1 and H2 with $q$ measured at $T-27$h, $T-15$h and $T-5$h, keeping the same $p^B$. The paper reports that the market's advantage grows close to resolution; this checks that on clean data.
- **E4. Test–retest noise.** On a random 10% of games, make 3 extra BLIND calls. Report:
  - the intraclass correlation of $z$;
  - how much averaging 4 draws improves the scores.
- **E5. Second model and ensemble.** Repeat H1 and H2 for M2 and for the average of M1 and M2 in log-odds.

---

## 10. Software and reproducibility

- **Collection (Python):** `collect.py`, run with `uv run collect.py <stage>`. Stages: `markets`, `check-times`, `forecast`, `cost`, `export`. It writes append-only JSONL files in `data/` that are never edited by hand:
  - `games.jsonl`: every examined game, with its status and exclusion reason;
  - `outcomes.jsonl`: results, kept separate for blinding;
  - `forecasts.jsonl`: one row per LLM call.
  
  `export` writes the analysis CSVs; by default the outcomes are permuted (§11).
- **Analysis:** either language works.
  - **R:** `glm` with `sandwich::vcovCL` (clustered standard errors), `lmtest::coeftest`, `fwildclusterboot`, `reliabilitydiag`.
  - **Python:** `statsmodels` `Logit(...).fit(cov_type="cluster", cov_kwds={"groups": date})`.
- **Seed and storage:** one fixed seed (`20261201`) for all bootstraps and subsampling. Raw data, the analysis code and this plan go into one folder, so every number in the report can be regenerated.

---

## 11. Blinding, freezing and deviations

1. **Blind development.** Write and debug the analysis code on Sample A with **outcomes randomly permuted** across games (`collect.py export`, the default, writes `analysis_dataset_permuted.csv`). Data-quality checks (counts, missing values, price sanity, spread distribution) may use the real data, but never $y$. Run `collect.py export --outcomes real` only after step 2.
2. **Freeze.** Before the true outcomes are merged:
   - change this plan's status to v1.0 with the date;
   - save a copy (e.g., `analysis_plan_v1.0_frozen.md`);
   - optionally email it to yourself or the TA as a timestamp.
3. **Deviations.** Any change after freezing is listed in the report under "Deviations from the analysis plan", with the reason.

---

## 12. Timeline

| Date | Task |
|---|---|
| Dec 1–3 | Build the collector. Check $T_i$ against actual start times (§3.6). Run a 50-game cost pilot (§4.4). |
| **Dec 4** | **Report title and abstract due.** |
| Dec 5–10 | Collect forecasts for the Nov 1–Dec 9 games. Write analysis code on permuted outcomes. |
| Dec 11–12 | Collect the Dec 10 games. Freeze the plan (v1.0). Merge outcomes. |
| Dec 13–15 | Run H1–H5 and robustness checks on Sample A. |
| Dec 16–17 | Slides, including a question for the class. |
| **Dec 18** | **Presentation** (Sample A results). |
| Jan 1–2 | Collect Sample B (Dec 11–31 games). |
| Jan 3–6 | Replication analysis, then write the report. |
| **Jan 7** | **Final report due.** |

---

## Appendix A: Prompt templates (fixed)

These are the exact strings used in `collect.py` (`SYSTEM_PROMPT`, `USER_TEMPLATE`, `MARKET_BLOCK`). The scheduled date is part of the Kalshi subtitle (e.g., "DEN vs DET (Nov 30)") and of the resolution rule, so there is no separate date line.

**System prompt (both conditions), sent as one line:**

```text
You are a careful forecaster. You will be asked for the probability that a specific sports outcome occurs. You have no internet access; use only your own knowledge and the information given. Give your honest probability, not a hedge. Respond only with JSON matching the required schema.
```

**User prompt, BLIND** (example of a real game; the forecast time is $t^\*$):

```text
Today is 2026-11-06 10:00 (UTC).

Competition: NCAA men's college basketball
Game: West Florida vs Florida International (UWFL vs FIU (Nov 6))

Question: If West Florida wins the West Florida vs Florida International men's college basketball game originally scheduled for Nov 6, 2026, then the market resolves to Yes.

What is the probability that this resolves to YES?
Return JSON: {"rationale": "<at most 3 sentences>", "probability": <number between 0 and 1>}
```

**User prompt, MARKET:** identical, except that this block appears between the "Game:" line and "Question:":

```text
Market information: on a regulated prediction market, a YES contract on this
question currently has a best bid of $0.09 and a best ask of $0.10
(midpoint $0.095). Contracts pay $1 if the question resolves YES.
```

**Output schema** (structured output): `{"rationale": string, "probability": number}`, both required, no other fields.

## Appendix B: Variables in the analysis dataset

| Column | Description |
|---|---|
| `event_ticker`, `market_ticker`, `series` | Kalshi identifiers |
| `league_group` | basketball / american_football / hockey / soccer |
| `T_ref`, `t_star`, `date` | reference time, snapshot time, cluster variable |
| `bid`, `ask`, `mid`, `spread`, `last_price`, `vol_24h` | market at `t_star` |
| `mid_T27`, `mid_T5` | midpoints at other lead times (E3) |
| `y` | outcome (0/1) |
| `p_blind_M1`, `p_market_M1` | LLM forecasts (first draw, rep 0) |
| `status_{blind,market}_M1`, `served_{blind,market}_M1`, `fallback_{blind,market}_M1` | logging for each call; the primary analysis uses rows with status `ok` and fallback `False` |
| `sample` | A or B |

Rationales, token counts, retries and the extra test–retest draws (E4) are in `data/forecasts_long.csv`, one row per call.

## References

- Arrow, K. J., et al. (2008). The promise of prediction markets. *Science*, 320(5878), 877–878.
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Dimitriadis, T., Gneiting, T., & Jordan, A. I. (2021). Stable reliability diagrams for probabilistic classifiers. *PNAS*, 118(8).
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378.
- Murphy, A. H. (1973). A new vector partition of the probability score. *Journal of Applied Meteorology*, 12(4), 595–600.
- Satopää, V. A., et al. (2014). Combining multiple probability predictions using a simple logit model. *International Journal of Forecasting*, 30(2), 344–356.
- Snowberg, E., & Wolfers, J. (2010). Explaining the favorite–long shot bias: Is it risk-love or misperceptions? *Journal of Political Economy*, 118(4), 723–746.
- Wolfers, J., & Zitzewitz, E. (2006). Interpreting prediction market prices as probabilities. NBER Working Paper 12200.
- Yang, Q., Mahns, S., Li, S., Gu, A., Wu, J., & Xu, H. (2025). LLM-as-a-Prophet: Understanding predictive intelligence with Prophet Arena. arXiv:2510.17638.
