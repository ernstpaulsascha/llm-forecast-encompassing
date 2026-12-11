#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["anthropic"]
# ///
"""
collect.py - batch data collection for the project
"Do LLM forecasts add information beyond prediction-market prices?"
(the design is in analysis_plan.md; section numbers below refer to it).

Run the stages in this order. Every stage can be re-run and resumes where it
stopped; nothing already collected is fetched or paid for twice.

  uv run collect.py markets --start 2026-11-01 --end 2026-11-30
      Finds settled Kalshi games, picks one market per game (sec. 3.5), reads
      the bid/ask about 12 h before start (sec. 3.6) and applies the filters
      (sec. 3.8). Writes data/games.jsonl, plus data/outcomes.jsonl kept in a
      separate file so the analysis can stay blind (sec. 11).

  uv run collect.py check-times
      Prints 20 random selected games so you can compare Kalshi's reference
      time with the real start times (sec. 3.6).

  uv run collect.py forecast --dry-run       # show prompts, make no calls
  uv run collect.py forecast --limit 50      # cost pilot (sec. 4.4)
  uv run collect.py cost                     # tokens used, projected cost
  uv run collect.py forecast                 # all remaining games
      Asks each model for a BLIND and a MARKET forecast per game (sec. 4.2),
      plus 3 extra BLIND draws on a 10% subsample (E4). Writes
      data/forecasts.jsonl.

  uv run collect.py export                   # outcomes permuted (default)
  uv run collect.py export --outcomes real   # only after freezing the plan
      Writes data/analysis_dataset_<mode>.csv (one row per game) and
      data/forecasts_long.csv (one row per LLM call).

Requirements: uv (https://docs.astral.sh/uv/) installs the `anthropic`
package automatically from the header above. Before the forecast stage, set
PARATERA_API_KEY (models M1/M2, via the Paratera gateway), or
ANTHROPIC_API_KEY for the optional Claude entry C1. Kalshi market data needs
no key.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

# --------------------------------------------------------------------------
# Settings fixed by the analysis plan. Change them only before freezing the
# plan, and record any change there.
# --------------------------------------------------------------------------

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"

# series ticker -> (league name used in the prompt, league group, sec. 3.3)
SERIES = {
    "KXNBAGAME": ("NBA (professional basketball)", "basketball"),
    "KXNCAAMBGAME": ("NCAA men's college basketball", "basketball"),
    "KXNFLGAME": ("NFL (professional American football)", "american_football"),
    "KXNCAAFGAME": ("NCAA college football", "american_football"),
    "KXNHLGAME": ("NHL (professional ice hockey)", "hockey"),
    "KXEPLGAME": ("English Premier League (soccer)", "soccer"),
    "KXLALIGAGAME": ("Spanish La Liga (soccer)", "soccer"),
    "KXSERIEAGAME": ("Italian Serie A (soccer)", "soccer"),
    "KXBUNDESLIGAGAME": ("German Bundesliga (soccer)", "soccer"),
    "KXLIGUE1GAME": ("French Ligue 1 (soccer)", "soccer"),
    "KXUCLGAME": ("UEFA Champions League (soccer)", "soccer"),
}

LEAD_MAIN_H = 15            # t* = T - 15 h, about 12 h before start (sec. 3.6)
LEADS_EXTRA_H = {"T27": 27, "T5": 5}   # extra lead times for E3
MAX_QUOTE_AGE_H = 2         # a quote older than this at t* counts as missing
MAX_SPREAD = 0.05           # sec. 3.8
CAP_PER_LEAGUE_DAY = 10     # sec. 3.5
SAMPLE_A_LAST_DAY = date(2026, 12, 10)  # sec. 3.4
SAMPLE_B_LAST_DAY = date(2026, 12, 31)
RETEST_FRAC = 0.10          # E4: share of games with extra BLIND draws
RETEST_EXTRA_DRAWS = 3
MAX_ATTEMPTS = 3            # 1 call + 2 retries (sec. 4.3)
PERMUTATION_SEED = 20261201  # sec. 10

# --------------------------------------------------------------------------
# Models (sec. 4.1). Add or edit entries here; choose them with --models.
# `training_cutoff` must be filled in from the provider's documentation; the
# script refuses to forecast any game on or before that date.
# --------------------------------------------------------------------------

PARATERA_BASE_URL = "https://llmapi.paratera.com/v1"  # OpenAI-compatible gateway

MODELS = {
    # Primary model: a dated snapshot ("0813"), so the weights are fixed and
    # its training data cannot reach past its release date.
    "M1": {
        "provider": "openai_compatible",
        "base_url": PARATERA_BASE_URL,
        "model": "DeepSeek-V4-Pro-0813",
        "api_key_env": "PARATERA_API_KEY",
        "temperature": None,      # provider default; sampling noise is measured in E4
        "max_tokens": 8192,       # room for reasoning; a cut-off answer is retried
        "json_mode": True,        # set False if the gateway rejects response_format
        # Upper bound on the training cutoff = release date of the snapshot
        # (Paratera model page: 发布日期 2026-08-13 13:20:47).
        "training_cutoff": "2026-08-13",
        "currency": "CNY",        # Paratera list prices, per million tokens
        "usd_per_mtok_in": 9.00,
        "usd_per_mtok_out": 27.00,
    },
    # Second family for E5. Release date from the Paratera model page
    # (发布日期 2026-08-03). Not a dated snapshot: re-check that date when the
    # collection is finished and report it.
    "M2": {
        "provider": "openai_compatible",
        "base_url": PARATERA_BASE_URL,
        "model": "Qwen3.8-Max",
        "api_key_env": "PARATERA_API_KEY",
        "temperature": None,
        "max_tokens": 8192,
        "json_mode": True,
        "training_cutoff": "2026-08-03",
        "currency": "CNY",
        "usd_per_mtok_in": 12.00,
        "usd_per_mtok_out": 36.00,
    },
    # Claude, if you ever get an Anthropic API key (ANTHROPIC_API_KEY).
    "C1": {
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "effort": "medium",
        # Server-side refusal fallback. A response served by another model is
        # flagged (fallback_used) and excluded from the primary analysis.
        "fallbacks": True,
        "training_cutoff": "2026-06-30",  # VERIFY on Anthropic's models page
        "usd_per_mtok_in": 4.00,
        "usd_per_mtok_out": 20.00,
    },
}

# --------------------------------------------------------------------------
# Prompts (Appendix A of the plan). Do not edit after the first real call.
# --------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a careful forecaster. You will be asked for the probability that a "
    "specific sports outcome occurs. You have no internet access; use only your "
    "own knowledge and the information given. Give your honest probability, not a "
    "hedge. Respond only with JSON matching the required schema."
)

USER_TEMPLATE = """Today is {forecast_time} (UTC).

Competition: {league}
Game: {title} ({subtitle})
{market_block}Question: {rules}

What is the probability that this resolves to YES?
Return JSON: {{"rationale": "<at most 3 sentences>", "probability": <number between 0 and 1>}}"""

MARKET_BLOCK = (
    "\nMarket information: on a regulated prediction market, a YES contract on this\n"
    "question currently has a best bid of ${bid:.2f} and a best ask of ${ask:.2f}\n"
    "(midpoint ${mid:.3f}). Contracts pay $1 if the question resolves YES.\n\n"
)

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "probability": {"type": "number"},
    },
    "required": ["rationale", "probability"],
    "additionalProperties": False,
}

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

UTC = timezone.utc


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def fnum(x) -> float | None:
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def stable_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


def sample_label(d: date) -> str:
    if d <= SAMPLE_A_LAST_DAY:
        return "A"
    if d <= SAMPLE_B_LAST_DAY:
        return "B"
    return "other"


class JsonlStore:
    """Append-only JSONL file, safe to write from several threads."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def append(self, row: dict) -> None:
        with self.lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# Kalshi public API
# --------------------------------------------------------------------------


class Kalshi:
    def __init__(self, requests_per_sec: float = 8.0):
        self.min_interval = 1.0 / requests_per_sec
        self.last = 0.0
        self.lock = threading.Lock()
        self.n_requests = 0

    def get(self, path: str, params: dict | None = None, allow_404: bool = False):
        url = KALSHI_BASE + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        for attempt in range(6):
            with self.lock:
                wait = self.last + self.min_interval - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self.last = time.monotonic()
                self.n_requests += 1
            req = urllib.request.Request(
                url, headers={"Accept": "application/json", "User-Agent": "course-project-collector/1.0"}
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as e:
                if e.code == 404 and allow_404:
                    return None
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(60, 2 ** attempt))
                    continue
                raise RuntimeError(f"Kalshi {e.code} for {url}: {e.read()[:300]!r}") from e
            except (urllib.error.URLError, TimeoutError):
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"Kalshi request kept failing: {url}")

    def settled_markets(self, series: str, min_close: datetime, max_close: datetime) -> list[dict]:
        out, cursor = [], None
        while True:
            params = {
                "series_ticker": series,
                "status": "settled",
                "min_close_ts": int(min_close.timestamp()),
                "max_close_ts": int(max_close.timestamp()),
                "limit": 1000,
            }
            if cursor:
                params["cursor"] = cursor
            data = self.get("/markets", params)
            out.extend(data.get("markets", []))
            cursor = data.get("cursor")
            if not cursor:
                return out

    def candles(self, series: str, ticker: str, start: datetime, end: datetime) -> list[dict]:
        params = {"start_ts": int(start.timestamp()), "end_ts": int(end.timestamp()), "period_interval": 60}
        data = self.get(f"/series/{series}/markets/{ticker}/candlesticks", params, allow_404=True)
        if not data or not data.get("candlesticks"):
            # Markets settled before Kalshi's historical cutoff (GET /historical/cutoff)
            # move to the historical endpoints. Not needed for Nov-Dec 2026 as of
            # 2026-12-01; untested fallback in case the cutoff moves past them.
            data = self.get(f"/historical/markets/{ticker}/candlesticks", params, allow_404=True)
        return (data or {}).get("candlesticks", []) or []

    def event(self, event_ticker: str) -> dict:
        data = self.get(f"/events/{event_ticker}")
        return data.get("event", data)


def quote_at(candles: list[dict], t: datetime) -> dict | None:
    """Close of the last hourly candle ending at or before t (sec. 3.6)."""
    t_ts = t.timestamp()
    before = [c for c in candles if c.get("end_period_ts", 0) <= t_ts]
    if not before:
        return None
    c = max(before, key=lambda c: c["end_period_ts"])
    if t_ts - c["end_period_ts"] > MAX_QUOTE_AGE_H * 3600:
        return None
    bid = fnum((c.get("yes_bid") or {}).get("close_dollars"))
    ask = fnum((c.get("yes_ask") or {}).get("close_dollars"))
    last = fnum((c.get("price") or {}).get("close_dollars"))
    mid = round((bid + ask) / 2, 4) if bid is not None and ask is not None else None
    return {"bid": bid, "ask": ask, "mid": mid, "last": last, "candle_end": iso(datetime.fromtimestamp(c["end_period_ts"], UTC))}


def volume_before(candles: list[dict], t: datetime, hours: int = 24) -> float:
    lo, hi = t.timestamp() - hours * 3600, t.timestamp()
    return sum(fnum(c.get("volume_fp")) or 0.0 for c in candles if lo < c.get("end_period_ts", 0) <= hi)


def exclusion_reason(q: dict | None) -> str | None:
    if q is None:
        return "no_quote_at_t_star"
    bid, ask = q["bid"], q["ask"]
    if bid is None or ask is None:
        return "missing_bid_or_ask"
    if not (0 < bid < ask < 1):
        return "invalid_quote"
    if ask - bid > MAX_SPREAD + 1e-9:
        return f"spread_gt_{MAX_SPREAD:.2f}"
    return None


def is_tie_market(m: dict) -> bool:
    return m["ticker"].upper().endswith("-TIE") or (m.get("yes_sub_title") or "").strip().lower() in {"tie", "draw"}


# --------------------------------------------------------------------------
# Stage 1: markets
# --------------------------------------------------------------------------


def stage_markets(args) -> None:
    data_dir = Path(args.data_dir)
    games_store = JsonlStore(data_dir / "games.jsonl")
    outcomes_store = JsonlStore(data_dir / "outcomes.jsonl")
    kx = Kalshi(args.rate)

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    if end > datetime.now(UTC).date() - timedelta(days=2):
        print(
            f"WARNING: --end {end} is less than 2 days ago. Unsettled games are skipped,\n"
            "which can change which games the per-day cap selects. Prefer older dates.",
            file=sys.stderr,
        )
    win_lo = datetime(start.year, start.month, start.day, tzinfo=UTC)
    win_hi = datetime(end.year, end.month, end.day, tzinfo=UTC) + timedelta(days=1)

    done = {g["event_ticker"]: g for g in games_store.read()}
    series_list = args.series.split(",") if args.series else list(SERIES)
    for series in series_list:
        if series not in SERIES:
            sys.exit(f"Unknown series {series}. Known: {', '.join(SERIES)}")

    # 1) list settled markets for every series (in parallel; each page is slow)
    print(f"Listing settled markets for {len(series_list)} series ...")
    with ThreadPoolExecutor(max_workers=len(series_list)) as pool:
        listings = dict(zip(series_list, pool.map(
            lambda s: kx.settled_markets(s, win_lo - timedelta(days=1), win_hi + timedelta(days=4)), series_list)))

    # 2) group into league-days, by UTC date of the reference time T
    league_days = []
    in_window = Counter()
    for series in series_list:
        by_event: dict[str, list[dict]] = defaultdict(list)
        for m in listings[series]:
            by_event[m["event_ticker"]].append(m)
        buckets: dict[date, list[tuple[str, datetime, list[dict]]]] = defaultdict(list)
        for ev, mkts in by_event.items():
            occ = next((m.get("occurrence_datetime") for m in mkts if m.get("occurrence_datetime")), None)
            if not occ:
                continue
            T = parse_ts(occ)
            if win_lo <= T < win_hi:
                buckets[T.date()].append((ev, T, mkts))
        for day, events in buckets.items():
            in_window[series] += len(events)
            league_days.append((series, day, sorted(events, key=lambda e: stable_hash(e[0]))))
    print(f"{sum(in_window.values())} games in {len(league_days)} league-days. Reading prices ...")

    # 3) per league-day: examine games in hash order until CAP_PER_LEAGUE_DAY are
    #    selected (sec. 3.5). Games are examined in small parallel batches, then
    #    accepted strictly in hash order, so the result equals a sequential pass.
    examine_pool = ThreadPoolExecutor(max_workers=16)
    lock = threading.Lock()
    per_series: dict[str, Counter] = defaultdict(Counter)

    def write(series, row, outcome=None):
        games_store.append(row)
        if outcome:
            outcomes_store.append(outcome)
        with lock:
            done[row["event_ticker"]] = row
            per_series[series][row["status"]] += 1

    def capped_row(series, day, ev, T):
        return {"event_ticker": ev, "series": series, "date": day.isoformat(), "T_ref": iso(T),
                "status": "capped", "exclusion_reason": "league_day_cap", "collected_at": now_iso()}

    def do_league_day(series, day, events):
        league, group = SERIES[series]
        n_selected = sum(1 for ev, _, _ in events if done.get(ev, {}).get("status") == "selected")
        pending = [e for e in events if e[0] not in done]
        while pending and n_selected < CAP_PER_LEAGUE_DAY:
            k = CAP_PER_LEAGUE_DAY - n_selected + 2
            batch, pending = pending[:k], pending[k:]
            results = list(examine_pool.map(lambda e: examine_event(kx, series, league, group, *e), batch))
            for (ev, T, _), (row, outcome) in zip(batch, results):
                if n_selected >= CAP_PER_LEAGUE_DAY:
                    write(series, capped_row(series, day, ev, T))
                    continue
                write(series, row, outcome)
                if row["status"] == "selected":
                    n_selected += 1
        for ev, T, _ in pending:
            write(series, capped_row(series, day, ev, T))

    with ThreadPoolExecutor(max_workers=6) as outer:
        futures = [outer.submit(do_league_day, *ld) for ld in league_days]
        for i, fut in enumerate(as_completed(futures), 1):
            fut.result()
            if i % 25 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} league-days done ({kx.n_requests} Kalshi requests)")
    examine_pool.shutdown()

    print()
    for series in series_list:
        c = per_series[series]
        print(f"{series:18s} games in window: {in_window[series]:5d}   "
              f"new: selected {c['selected']}, excluded {c['excluded']}, capped {c['capped']}")
    totals = sum(per_series.values(), Counter())
    print(f"\nDone. New rows: {dict(totals)}. Kalshi requests: {kx.n_requests}.")
    print(f"Selected games in file: {sum(1 for g in done.values() if g.get('status') == 'selected')}")


def examine_event(kx, series, league, group, ev, T, mkts):
    base = {
        "event_ticker": ev, "series": series, "league": league, "league_group": group,
        "T_ref": iso(T), "t_star": iso(T - timedelta(hours=LEAD_MAIN_H)),
        "date": T.date().isoformat(), "sample": sample_label(T.date()),
        "n_markets_in_event": len(mkts), "collected_at": now_iso(),
    }
    nontie = sorted((m for m in mkts if not is_tie_market(m)), key=lambda m: m["ticker"])
    if not nontie:
        return {**base, "status": "excluded", "exclusion_reason": "no_non_tie_market"}, None
    m = nontie[stable_hash(ev) % len(nontie)]
    t_star = T - timedelta(hours=LEAD_MAIN_H)
    max_lead = max([LEAD_MAIN_H, *LEADS_EXTRA_H.values()])
    candles = kx.candles(series, m["ticker"], T - timedelta(hours=max_lead + 5), T)
    q = quote_at(candles, t_star)
    row = {
        **base,
        "market_ticker": m["ticker"],
        "yes_sub_title": m.get("yes_sub_title"),
        "rules_primary": m.get("rules_primary"),
        "bid": q and q["bid"], "ask": q and q["ask"], "mid": q and q["mid"],
        "spread": round(q["ask"] - q["bid"], 4) if q and q["bid"] is not None and q["ask"] is not None else None,
        "last_price": q and q["last"], "quote_candle_end": q and q["candle_end"],
        "vol_24h": round(volume_before(candles, t_star), 2),
    }
    for name, h in LEADS_EXTRA_H.items():
        qx = quote_at(candles, T - timedelta(hours=h))
        row[f"bid_{name}"], row[f"ask_{name}"], row[f"mid_{name}"] = (
            (qx["bid"], qx["ask"], qx["mid"]) if qx else (None, None, None))
    outcome = {
        "event_ticker": ev, "market_ticker": m["ticker"], "result": m.get("result"),
        "settlement_value": fnum(m.get("settlement_value_dollars")), "market_status": m.get("status"),
        "close_time": m.get("close_time"),
    }
    reason = exclusion_reason(q)
    if reason:
        row.update(status="excluded", exclusion_reason=reason)
        return row, outcome
    meta = kx.event(ev)
    row.update(event_title=meta.get("title"), event_subtitle=meta.get("sub_title"),
               status="selected", exclusion_reason=None)
    return row, outcome


# --------------------------------------------------------------------------
# Stage 2: check-times
# --------------------------------------------------------------------------


def stage_check_times(args) -> None:
    games = [g for g in JsonlStore(Path(args.data_dir) / "games.jsonl").read() if g.get("status") == "selected"]
    if not games:
        sys.exit("No selected games yet. Run the markets stage first.")
    rng = random.Random(PERMUTATION_SEED)
    by_group = defaultdict(list)
    for g in games:
        by_group[g["league_group"]].append(g)
    picks = []
    for grp in sorted(by_group):  # spread the 20 checks across league groups
        picks += rng.sample(by_group[grp], min(len(by_group[grp]), max(1, 20 // len(by_group))))
    print("Look up each game's real start time (e.g. on ESPN) and compare with T_ref - 3h.\n")
    print(f"{'series':16s} {'game':40s} {'T_ref (UTC)':20s} {'T_ref - 3h':20s}")
    for g in sorted(picks, key=lambda g: g["T_ref"]):
        T = parse_ts(g["T_ref"])
        name = f"{g.get('event_title')} ({g.get('event_subtitle')})"
        print(f"{g['series']:16s} {name[:40]:40s} {iso(T):20s} {iso(T - timedelta(hours=3)):20s}")


# --------------------------------------------------------------------------
# Stage 3: forecast
# --------------------------------------------------------------------------


def build_prompt(g: dict, condition: str) -> str:
    block = MARKET_BLOCK.format(bid=g["bid"], ask=g["ask"], mid=g["mid"]) if condition == "market" else "\n"
    return USER_TEMPLATE.format(
        forecast_time=parse_ts(g["t_star"]).strftime("%Y-%m-%d %H:%M"),
        league=g["league"],
        title=g.get("event_title") or g["event_ticker"],
        subtitle=g.get("event_subtitle") or "",
        market_block=block,
        rules=g["rules_primary"],
    )


def parse_forecast(text: str) -> tuple[float | None, str | None, str | None]:
    """Return (probability, rationale, error)."""
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        found = re.search(r"\{.*\}", text or "", re.S)
        if not found:
            return None, None, "no_json"
        try:
            obj = json.loads(found.group(0))
        except json.JSONDecodeError:
            return None, None, "bad_json"
    p = fnum(obj.get("probability")) if isinstance(obj, dict) else None
    if p is None:
        return None, None, "no_probability"
    if not 0.0 <= p <= 1.0:
        return None, None, f"probability_out_of_range:{p}"
    return p, str(obj.get("rationale", ""))[:2000], None


class ConfigError(Exception):
    pass


class AnthropicCaller:
    def __init__(self, spec: dict):
        import anthropic  # noqa: PLC0415 - only needed for the forecast stage

        self.anthropic = anthropic
        self.spec = spec
        self.client = anthropic.Anthropic(max_retries=4)

    def __call__(self, prompt: str) -> dict:
        a, spec = self.anthropic, self.spec
        kwargs = {
            "model": spec["model"],
            "max_tokens": 16000,
            "thinking": {"type": "adaptive"},
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": spec["effort"], "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        }
        try:
            if spec.get("fallbacks"):
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            else:
                resp = self.client.messages.create(**kwargs)
        except (a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError, a.BadRequestError) as e:
            raise ConfigError(f"{type(e).__name__}: {getattr(e, 'message', e)}") from e
        except a.RateLimitError as e:  # still limited after the SDK's own retries
            return {"status": "error", "error": f"rate_limited: {e}"}
        except a.APIStatusError as e:
            return {"status": "error", "error": f"api_status_{e.status_code}: {getattr(e, 'message', e)}"}
        except a.APIConnectionError as e:
            return {"status": "error", "error": f"connection: {e}"}

        iterations = getattr(resp.usage, "iterations", None) or []
        fallback_used = any(getattr(it, "type", None) == "fallback_message" for it in iterations) or (
            resp.model != spec["model"])
        out = {
            "served_model": resp.model,
            "fallback_used": fallback_used,
            "request_id": getattr(resp, "_request_id", None),
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "stop_reason": resp.stop_reason,
        }
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            return {**out, "status": "refusal", "error": str(getattr(details, "category", None))}
        if resp.stop_reason == "max_tokens":
            return {**out, "status": "error", "error": "max_tokens"}
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return {**out, "status": "ok", "raw_text": text}


class OpenAICompatibleCaller:
    def __init__(self, spec: dict):
        self.spec = spec
        key = os.environ.get(spec["api_key_env"])
        if not key:
            raise ConfigError(f"Set {spec['api_key_env']} to use {spec['model']}.")
        self.key = key

    def __call__(self, prompt: str) -> dict:
        spec = self.spec
        body = {
            "model": spec["model"],
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            "max_tokens": spec.get("max_tokens", 8192),
        }
        if spec.get("json_mode", True):
            body["response_format"] = {"type": "json_object"}
        if spec.get("temperature") is not None:
            body["temperature"] = spec["temperature"]
        req = urllib.request.Request(
            spec["base_url"].rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.load(r)
                break
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404, 400):
                    raise ConfigError(f"HTTP {e.code}: {e.read()[:300]!r}") from e
                if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                return {"status": "error", "error": f"http_{e.code}"}
            except (urllib.error.URLError, http.client.HTTPException, OSError, json.JSONDecodeError) as e:
                # Dropped connections (RemoteDisconnected, ConnectionResetError),
                # timeouts and half-received responses are transient: retry.
                if attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                return {"status": "error", "error": f"connection: {type(e).__name__}: {e}"}
        usage = data.get("usage") or {}
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        # Reasoning models may put their thinking inline; keep only the answer.
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        out = {
            "status": "ok",
            "raw_text": text,
            "served_model": data.get("model"),
            "fallback_used": False,
            "request_id": data.get("id"),
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "stop_reason": choice.get("finish_reason"),
        }
        if choice.get("finish_reason") == "length":
            return {**out, "status": "error", "error": "max_tokens"}
        if choice.get("finish_reason") == "content_filter":
            return {**out, "status": "refusal", "error": "content_filter"}
        return out


def make_caller(spec: dict):
    if spec["provider"] == "anthropic":
        return AnthropicCaller(spec)
    if spec["provider"] == "openai_compatible":
        return OpenAICompatibleCaller(spec)
    raise ConfigError(f"Unknown provider {spec['provider']}")


def in_retest(market_ticker: str) -> bool:
    return stable_hash(market_ticker + "|retest") % 1000 < RETEST_FRAC * 1000


def planned_tasks(games: list[dict], model_keys: list[str]) -> list[tuple]:
    tasks = []
    for g in games:
        for mk in model_keys:
            tasks.append((g, mk, "blind", 0))
            tasks.append((g, mk, "market", 0))
            if in_retest(g["market_ticker"]):
                tasks += [(g, mk, "blind", r) for r in range(1, RETEST_EXTRA_DRAWS + 1)]
    return tasks


def stage_forecast(args) -> None:
    data_dir = Path(args.data_dir)
    games = [g for g in JsonlStore(data_dir / "games.jsonl").read() if g.get("status") == "selected"]
    if args.start:
        games = [g for g in games if g["date"] >= args.start]
    if args.end:
        games = [g for g in games if g["date"] <= args.end]
    games.sort(key=lambda g: (g["T_ref"], g["event_ticker"]))
    if args.limit:
        games = games[: args.limit]
    if not games:
        sys.exit("No selected games to forecast. Run the markets stage first.")

    model_keys = args.models.split(",")
    for mk in model_keys:
        spec = MODELS.get(mk)
        if spec is None:
            sys.exit(f"Unknown model key {mk}. Known: {', '.join(MODELS)}")
        if not spec.get("training_cutoff"):
            sys.exit(f"{mk} ({spec['model']}): fill in training_cutoff in MODELS before using it (sec. 4.1).")
        cutoff = date.fromisoformat(spec["training_cutoff"])
        early = [g for g in games if date.fromisoformat(g["date"]) <= cutoff]
        if early:
            sys.exit(f"{mk}: {len(early)} games are on or before its training cutoff {cutoff}. Refusing.")

    store = JsonlStore(data_dir / "forecasts.jsonl")
    existing = store.read()
    finished = {
        (r["market_ticker"], r["model_key"], r["condition"], r["rep"])
        for r in existing
        if r["status"] == "ok" or (not args.retry_failed)
    }
    tasks = [t for t in planned_tasks(games, model_keys) if (t[0]["market_ticker"], t[1], t[2], t[3]) not in finished]
    print(f"{len(games)} games, {len(tasks)} calls still to make (models: {', '.join(model_keys)}).")

    if args.dry_run:
        for g, mk, cond, rep in tasks[:2]:
            print(f"\n--- {mk} {cond} rep {rep} {g['market_ticker']} ---\n[system]\n{SYSTEM_PROMPT}\n[user]\n{build_prompt(g, cond)}")
        print("\nDry run: no calls made.")
        return
    if not tasks:
        print("Nothing to do.")
        return

    try:
        callers = {mk: make_caller(MODELS[mk]) for mk in model_keys}
    except ConfigError as e:
        sys.exit(f"Configuration problem: {e}")
    abort = threading.Event()
    counts = Counter()

    def run(task):
        g, mk, cond, rep = task
        if abort.is_set():
            return None
        spec, prompt = MODELS[mk], build_prompt(g, cond)
        result, attempts = {}, 0
        while attempts < MAX_ATTEMPTS:
            attempts += 1
            try:
                result = callers[mk](prompt)
            except ConfigError:
                raise
            except Exception as e:  # never let one odd failure stop the whole run
                result = {"status": "error", "error": f"unexpected: {type(e).__name__}: {e}"}
            if result["status"] == "ok":
                p, rationale, err = parse_forecast(result.get("raw_text", ""))
                if err is None:
                    result.update(probability=p, rationale=rationale)
                    break
                result.update(status="parse_error", error=err)
            if result["status"] == "refusal":
                break
        row = {
            "market_ticker": g["market_ticker"], "event_ticker": g["event_ticker"],
            "model_key": mk, "requested_model": spec["model"], "condition": cond, "rep": rep,
            "attempts": attempts, "created_at": now_iso(),
            "status": result.get("status"), "probability": result.get("probability"),
            "rationale": result.get("rationale"), "served_model": result.get("served_model"),
            "fallback_used": result.get("fallback_used"), "request_id": result.get("request_id"),
            "input_tokens": result.get("input_tokens"), "output_tokens": result.get("output_tokens"),
            "stop_reason": result.get("stop_reason"), "error": result.get("error"),
            "raw_text": result.get("raw_text") if result.get("status") != "ok" else None,
        }
        store.append(row)
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except ConfigError as e:
                abort.set()
                print(f"\nStopping: configuration problem: {e}", file=sys.stderr)
                continue
            if row:
                counts[row["status"]] += 1
            if i % 20 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} calls  {dict(counts)}")
    print(f"\nFinished: {dict(counts)}. Run `collect.py cost` for token use.")


# --------------------------------------------------------------------------
# Stage 4: cost
# --------------------------------------------------------------------------


def stage_cost(args) -> None:
    data_dir = Path(args.data_dir)
    games = [g for g in JsonlStore(data_dir / "games.jsonl").read() if g.get("status") == "selected"]
    rows = JsonlStore(data_dir / "forecasts.jsonl").read()
    if not rows:
        sys.exit("No forecasts yet.")
    n_retest = sum(in_retest(g["market_ticker"]) for g in games)
    planned_per_model = 2 * len(games) + RETEST_EXTRA_DRAWS * n_retest
    for mk in sorted({r["model_key"] for r in rows}):
        spec = MODELS.get(mk, {})
        mine = [r for r in rows if r["model_key"] == mk]
        ok = [r for r in mine if r["status"] == "ok"]
        tin = sum(r.get("input_tokens") or 0 for r in mine)
        tout = sum(r.get("output_tokens") or 0 for r in mine)
        print(f"{mk} ({spec.get('model')}): {len(mine)} calls recorded, {len(ok)} ok, "
              f"statuses {dict(Counter(r['status'] for r in mine))}")
        print(f"   tokens: {tin:,} in, {tout:,} out "
              f"(mean {tin / len(mine):.0f} in, {tout / len(mine):.0f} out per call)")
        if spec.get("usd_per_mtok_in") is not None:
            spent = tin / 1e6 * spec["usd_per_mtok_in"] + tout / 1e6 * spec["usd_per_mtok_out"]
            per_call = spent / len(mine)
            remaining = max(0, planned_per_model - len({(r['market_ticker'], r['condition'], r['rep']) for r in ok}))
            cur = spec.get("currency", "USD")
            print(f"   spent about {spent:.2f} {cur} ({per_call:.4f} {cur} per call); {remaining} calls remain for "
                  f"{len(games)} selected games -> about {per_call * remaining:.2f} {cur} more")
        fb = sum(1 for r in mine if r.get("fallback_used"))
        if fb:
            print(f"   {fb} calls were answered by a fallback model (excluded from the primary analysis)")


# --------------------------------------------------------------------------
# Stage 5: export
# --------------------------------------------------------------------------

GAME_COLS = [
    "event_ticker", "market_ticker", "series", "league_group", "T_ref", "t_star", "date", "sample",
    "bid", "ask", "mid", "spread", "last_price", "vol_24h",
    "bid_T27", "ask_T27", "mid_T27", "bid_T5", "ask_T5", "mid_T5", "n_markets_in_event",
]


def stage_export(args) -> None:
    data_dir = Path(args.data_dir)
    all_games = JsonlStore(data_dir / "games.jsonl").read()
    outcomes = {o["market_ticker"]: o for o in JsonlStore(data_dir / "outcomes.jsonl").read()}
    forecasts = JsonlStore(data_dir / "forecasts.jsonl").read()

    flow = Counter(g["status"] if g["status"] != "excluded" else f"excluded:{g['exclusion_reason']}" for g in all_games)
    selected = [g for g in all_games if g["status"] == "selected"]
    analyzed = [g for g in selected if (outcomes.get(g["market_ticker"]) or {}).get("result") in ("yes", "no")]
    flow["selected_but_void_or_unsettled"] = len(selected) - len(analyzed)
    print("Sample flow (games examined):")
    for k, v in sorted(flow.items()):
        print(f"  {k:40s} {v}")
    print(f"  {'analyzed':40s} {len(analyzed)}")

    # latest successful rep-0 forecast per (market, model, condition); else latest row
    best: dict[tuple, dict] = {}
    for r in forecasts:
        if r["rep"] != 0:
            continue
        key = (r["market_ticker"], r["model_key"], r["condition"])
        prev = best.get(key)
        if prev is None or (r["status"] == "ok") >= (prev["status"] == "ok"):
            best[key] = r
    model_keys = sorted({r["model_key"] for r in forecasts})

    y = {g["market_ticker"]: 1 if outcomes[g["market_ticker"]]["result"] == "yes" else 0 for g in analyzed}
    if args.outcomes == "permuted":
        tickers = [g["market_ticker"] for g in analyzed]
        values = [y[t] for t in tickers]
        random.Random(args.seed).shuffle(values)
        y = dict(zip(tickers, values))

    cols = GAME_COLS + ([] if args.outcomes == "none" else ["y"])
    for mk in model_keys:
        for cond in ("blind", "market"):
            cols += [f"p_{cond}_{mk}", f"status_{cond}_{mk}", f"served_{cond}_{mk}", f"fallback_{cond}_{mk}"]

    out_path = data_dir / f"analysis_dataset_{args.outcomes}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for g in analyzed:
            row = {c: g.get(c) for c in GAME_COLS}
            if args.outcomes != "none":
                row["y"] = y[g["market_ticker"]]
            for mk in model_keys:
                for cond in ("blind", "market"):
                    r = best.get((g["market_ticker"], mk, cond))
                    row[f"p_{cond}_{mk}"] = r.get("probability") if r else None
                    row[f"status_{cond}_{mk}"] = r.get("status") if r else "missing"
                    row[f"served_{cond}_{mk}"] = r.get("served_model") if r else None
                    row[f"fallback_{cond}_{mk}"] = r.get("fallback_used") if r else None
            w.writerow(row)

    long_cols = ["market_ticker", "event_ticker", "model_key", "requested_model", "served_model", "fallback_used",
                 "condition", "rep", "status", "probability", "attempts", "input_tokens", "output_tokens",
                 "stop_reason", "error", "created_at", "rationale"]
    long_path = data_dir / "forecasts_long.csv"
    with long_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=long_cols, extrasaction="ignore")
        w.writeheader()
        for r in forecasts:
            w.writerow(r)

    for mk in model_keys:
        for cond in ("blind", "market"):
            n_ok = sum(1 for g in analyzed if (best.get((g["market_ticker"], mk, cond)) or {}).get("status") == "ok")
            print(f"  forecasts ok: {mk} {cond:6s} {n_ok}/{len(analyzed)}")
    note = {"permuted": "OUTCOMES ARE RANDOMLY PERMUTED (for writing analysis code blind).",
            "real": "Real outcomes. Use only after freezing the analysis plan.",
            "none": "No outcome column."}[args.outcomes]
    print(f"\nWrote {out_path} ({len(analyzed)} games). {note}\nWrote {long_path} ({len(forecasts)} calls).")


# --------------------------------------------------------------------------


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(here / "data"), help="where the data files live (default: ./data)")
    sub = p.add_subparsers(dest="stage", required=True)

    s = sub.add_parser("markets", help="find games, prices and outcomes on Kalshi")
    s.add_argument("--start", default="2026-11-01", help="first game date, UTC (default 2026-11-01)")
    s.add_argument("--end", default="2026-11-30", help="last game date, UTC, inclusive (default 2026-11-30)")
    s.add_argument("--series", default="", help="comma-separated series tickers (default: all in SERIES)")
    s.add_argument("--rate", type=float, default=8.0, help="max Kalshi requests per second (default 8)")

    sub.add_parser("check-times", help="print games for checking the reference-time offset")

    s = sub.add_parser("forecast", help="ask the LLMs for forecasts")
    s.add_argument("--models", default="M1", help="comma-separated keys from MODELS (default M1)")
    s.add_argument("--start", default="", help="only games on or after this date")
    s.add_argument("--end", default="", help="only games on or before this date")
    s.add_argument("--limit", type=int, default=0, help="only the first N games by time (pilot)")
    s.add_argument("--workers", type=int, default=12, help="parallel requests (default 12)")
    s.add_argument("--retry-failed", action="store_true", help="also redo calls that ended in an error")
    s.add_argument("--dry-run", action="store_true", help="print example prompts, make no calls")

    sub.add_parser("cost", help="token use so far and projected cost")

    s = sub.add_parser("export", help="write CSV files for analysis")
    s.add_argument("--outcomes", choices=["permuted", "real", "none"], default="permuted")
    s.add_argument("--seed", type=int, default=PERMUTATION_SEED)

    args = p.parse_args()
    {"markets": stage_markets, "check-times": stage_check_times, "forecast": stage_forecast,
     "cost": stage_cost, "export": stage_export}[args.stage](args)


if __name__ == "__main__":
    main()
