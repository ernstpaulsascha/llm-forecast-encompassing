# Do LLM Forecasts Add Information Beyond Prediction-Market Prices?

Data collection, datasets, and statistical analysis for testing whether price-blind large language model (LLM) probability forecasts carry incremental information beyond prediction-market prices on Kalshi sports markets.

This project is motivated by and critically examines Yang et al., *LLM-as-a-Prophet: Understanding Predictive Intelligence with Prophet Arena* (arXiv:2510.17638).

## Repository Structure

```
.
├── analysis_plan.md                  # Pre-specified research design, hypotheses, and tests
├── collect.py                        # Kalshi market ingestion, LLM forecasting, and dataset export
├── analyze.py                        # Complete statistical analysis (H1–H5, robustness, E1–E5)
└── data/
    ├── games.jsonl                   # Selected Kalshi markets and pre-game quotes
    ├── outcomes.jsonl                # Settled market outcomes (stored separately for blind workflow)
    ├── forecasts.jsonl               # Raw LLM forecasts (BLIND, MARKET, and retest draws)
    ├── forecasts_long.csv            # Tidy long-format table (one row per LLM call)
    ├── analysis_dataset_permuted.csv # Game-level dataset with permuted outcomes
    └── analysis_dataset_real.csv     # Game-level dataset with real settled outcomes
```

## Overview of Methods

- **Design:** For settled Kalshi sports markets across 11 leagues (NBA, NCAAMB, NFL, NCAAF, NHL, EPL, La Liga, Serie A, Bundesliga, Ligue 1, Champions League), each model produces a **BLIND** forecast (no market price shown) and a **MARKET** forecast (pre-game bid/ask shown), with no web access and a training cutoff strictly prior to the game window.
- **Primary Test (H1):** Logistic forecast-encompassing regression of the outcome on `logit(market_price)` and `logit(blind_llm_forecast)` with date-clustered standard errors.
- **Secondary & Exploratory Analyses:** Paired Diebold–Mariano tests (Brier and log score, Holm-adjusted), anchoring regression (`H3`), CORP reliability diagrams and Murphy decomposition (`H4`), market calibration (`H5`), wild cluster bootstrap robustness checks, and exploratory analyses (`E1–E5`).

Full details are documented in [`analysis_plan.md`](analysis_plan.md).

## Usage

### Data Collection (`collect.py`)

Uses [`uv`](https://docs.astral.sh/uv/) (PEP 723 inline dependencies). Kalshi market data requires no API key; forecasting requires `PARATERA_API_KEY` (or `ANTHROPIC_API_KEY` for optional Claude runs).

```bash
uv run collect.py markets --start 2026-11-01 --end 2026-11-30
uv run collect.py check-times
uv run collect.py forecast --dry-run
uv run collect.py forecast
uv run collect.py export --outcomes real
```

### Statistical Analysis (`analyze.py`)

Requires Python with `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, and `matplotlib`:

```bash
python analyze.py --outcomes real --out-dir results
python analyze.py --outcomes permuted --out-dir results_permuted
```
