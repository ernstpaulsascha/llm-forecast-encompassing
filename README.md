# Do LLM Forecasts Add Information Beyond Prediction-Market Prices?

Data collection pipeline, datasets, statistical analysis, and slides for testing whether price-blind large language model (LLM) probability forecasts carry incremental information beyond prediction-market prices on Kalshi sports markets.

This project critically examines Yang et al., *LLM-as-a-Prophet: Understanding Predictive Intelligence with Prophet Arena* ([arXiv:2510.17638](https://arxiv.org/abs/2510.17638)), and was developed for the *Economics & Computation* course (Fall 2026).

- Slides: [`slides/slides.pdf`](slides/slides.pdf)
- Final report: `report/report.pdf` *(to be added)*
- Pre-analysis plan: [`analysis_plan.md`](analysis_plan.md)
- Full numerical output: [`results/results_summary.md`](results/results_summary.md)

## Motivation

Benchmarks such as Prophet Arena report that frontier LLMs roughly match prediction markets on Brier score and show lower calibration error. Because every model receives the current market price in its prompt, however, a model that closely follows the price will tie the market in accuracy without necessarily holding any independent information.

To test whether LLMs know anything the market does not, we collect **1,071 settled Kalshi sports markets** across 11 leagues (November 1-30, 2026; 30 dates) and elicit contamination-free forecasts from **DeepSeek-V4-Pro-0813** (`M1`, primary) and **Qwen3.8-Max** (`M2`, exploratory replication). Models have no web access and training cutoffs strictly before the game window. For each game, every model produces two forecasts:

1. **BLIND (`pᴮ`):** game details only, with no market price shown.
2. **MARKET (`pᴹ`):** the same prompt plus the historical pre-game Kalshi bid/ask quote.

## Main Results

| Test | Specification | Estimate | 95% CI | p-value |
|---|---|---|---|---|
| **H1 (Primary)** | Encompassing logit `logit(π) = β₀ + β₁·logit(q) + β₂·logit(pᴮ)` (`M1`, N = 1,065) | `β₂ = +0.062` (SE = 0.126) | `[-0.184, +0.308]` | `0.621` |
| **H1 LODO-CV** | Out-of-sample log-score diff: Combined (`q + pᴮ`) minus Recalibrated Market | `+0.00106` | `[-0.00011, +0.00224]` | `0.077` |
| **H2 (BLIND)** | Paired Diebold-Mariano Brier diff (`M1 BLIND - Market`, N = 1,065) | `+0.0273` (`0.2164` vs. `0.1892`) | `[+0.0176, +0.0370]` | `1.2e-7` *(Holm)* |
| **H2 (MARKET)** | Paired Diebold-Mariano Brier diff (`M1 MARKET - Market`, N = 1,070) | `+0.00006` (`0.1898` vs. `0.1898`) | `[-0.00000, +0.00013]` | `0.069` *(Holm)* |
| **E5 (Second Model)** | Encompassing `β₂` for `Qwen3.8-Max` (`M2`) / `M1+M2` ensemble | `-0.073` / `-0.003` | `[-0.387, +0.241]` / `[-0.306, +0.301]` | `0.648` / `0.986` |
| **E1 (Edge Betting)** | Bid/ask execution ($1/game, N = 1,064, before fees) | `-8.54%` / $ staked (`M1 BLIND`, `-$84.92`) | `[-17.79%, +1.46%]` | - |

Across 1,065 valid games (30 date clusters), price-blind LLM forecasts add no statistically detectable information to the market midpoint (`β₂ = 0.062`, `p = 0.621`, whereas `β₁ = 1.049`, `p = 3.6e-23`) and lose substantially to the market in both Brier score and log score. The null result holds across last-trade prices, score wild cluster bootstrap (9,999 Rademacher draws, `p = 0.630`), probability clipping, sport subgroups, multiple lead times (`T-27h`, `T-15h`, `T-5h`), and `Qwen3.8-Max`.

When shown the market price, `M1 MARKET` matches the market Brier score to four decimal places (`0.1898` vs. `0.1898`) and abstains on 99.9% of games under a bid-ask edge rule. Under realistic bid/ask execution (buying Yes at the ask and No at `1 - bid`, before fees), neither the Favorite rule nor the Edge rule is profitable for any forecaster.

![Paired Diebold-Mariano score differences vs. market midpoint](results/figures/scores_and_models.png)

![Three-way betting profitability at bid/ask prices](results/figures/betting_comparison.png)

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── requirements.txt                      # Python dependencies for analyze.py
├── analysis_plan.md                      # Pre-specified research design and hypotheses
├── collect.py                            # Kalshi ingestion, LLM forecasting, and dataset export
├── analyze.py                            # Statistical analysis (H1, H2, H5, robustness, E1-E5)
├── data/
│   ├── games.jsonl                       # Selected Kalshi markets and pre-game quotes
│   ├── outcomes.jsonl                    # Settled outcomes (kept separate for blind workflow)
│   ├── forecasts.jsonl                   # Raw LLM forecasts (BLIND, MARKET, and retest draws)
│   ├── forecasts_long.csv                # Long-format table (one row per LLM call)
│   ├── analysis_dataset_real.csv         # Game-level dataset with real settled outcomes
│   └── analysis_dataset_permuted.csv     # Game-level dataset with permuted outcomes
├── results/
│   ├── results_summary.md                # Markdown summary of all statistical outputs
│   ├── results.json                      # Machine-readable results
│   └── figures/                          # PNG figures produced by analyze.py
├── slides/
│   └── slides.pdf                        # Presentation slides
└── report/                               # Final report PDF (report.pdf)
```

## Usage

### Statistical Analysis (`analyze.py`)

All data needed to reproduce the results and figures is included in `data/`. Bootstrap routines use fixed seed `20261201`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python analyze.py --outcomes real --out-dir results
python analyze.py --outcomes permuted --out-dir results_permuted
```

### Data Collection (`collect.py`)

`collect.py` uses [`uv`](https://docs.astral.sh/uv/) (PEP 723 inline dependencies). Kalshi market data requires no API key; forecasting requires `PARATERA_API_KEY` (or `ANTHROPIC_API_KEY` for optional Claude runs).

```bash
uv run collect.py markets --start 2026-11-01 --end 2026-11-30
uv run collect.py check-times
uv run collect.py forecast --dry-run
uv run collect.py forecast
uv run collect.py export --outcomes real
```

## Reference

Yang, Q., Mahns, S., Li, S., Gu, A., Wu, J., & Xu, H. (2025). *LLM-as-a-Prophet: Understanding Predictive Intelligence with Prophet Arena*. [arXiv:2510.17638](https://arxiv.org/abs/2510.17638).

## License

MIT License. See [`LICENSE`](LICENSE).
