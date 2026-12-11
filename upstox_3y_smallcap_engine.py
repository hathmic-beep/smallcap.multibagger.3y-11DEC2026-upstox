import gzip
import io
import json
import os
import time
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

# ==========================================
# UPSTOX 3Y SMALLCAP ENGINE CONFIG (₹3 CRORE)
# ==========================================
STARTING_CAPITAL = 30_000_000.0
TEST_START_DATE = "2023-12-11"
WARMUP_DAYS_BEFORE_START = 430

MAX_HOLDINGS = 20
SINGLE_STOCK_CAP = 0.06
TRAIL_STOP_DROP = 0.25
BREADTH_ENTRY_FLOOR = 0.40

# Delivery friction + slippage (per leg)
ENTRY_FRICTION = 0.0010 + 0.00015 + 0.00005 + 0.0015
EXIT_FRICTION = 0.0010 + 0.00005 + 0.0015

UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
USE_SANDBOX = os.getenv("UPSTOX_SANDBOX", "true").lower() == "true"
PLACE_SANDBOX_ORDERS = os.getenv("PLACE_SANDBOX_ORDERS", "false").lower() == "true"

UPSTOX_HIST_V3_BASE = "https://api.upstox.com/v3/historical-candle"
UPSTOX_ORDER_V3_URL = "https://api-hft.upstox.com/v3/order/place"
NSE_INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"

LOCAL_UNIVERSE_CSV = "ind_niftysmallcap250list.csv"
LEDGER_FILE = "upstox_paper_ledger.json"
REPORT_DIR = "upstox_reports"
os.makedirs(REPORT_DIR, exist_ok=True)


def load_smallcap_symbols() -> list[str]:
    """Reads Nifty Smallcap 250 symbols from local CSV (fallback to NSE archive)."""
    if os.path.exists(LOCAL_UNIVERSE_CSV):
        df = pd.read_csv(LOCAL_UNIVERSE_CSV)
        col = "Symbol" if "Symbol" in df.columns else ("SYMBOL" if "SYMBOL" in df.columns else None)
        if col:
            syms = [str(s).strip().upper() for s in df[col].dropna().unique() if str(s).strip()]
            if syms:
                print(f"[Universe] Loaded {len(syms)} symbols from {LOCAL_UNIVERSE_CSV}.")
                return syms

    url = "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv"
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.niftyindices.com/"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    col = "Symbol" if "Symbol" in df.columns else "SYMBOL"
    syms = [str(s).strip().upper() for s in df[col].dropna().unique() if str(s).strip()]
    print(f"[Universe] Loaded {len(syms)} symbols from NSE archive.")
    return syms


def map_upstox_equity_tokens(symbols: list[str]) -> dict[str, str]:
    """Maps NSE cash trading symbols to Upstox instrument_key values defensively."""
    print("[Instruments] Downloading Upstox NSE instrument master...")
    resp = requests.get(NSE_INSTRUMENTS_URL, timeout=30)
    resp.raise_for_status()
    with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
        idf = pd.read_csv(gz, low_memory=False)

    cols_lower = {c.lower(): c for c in idf.columns}
    seg_col = cols_lower.get("segment")
    exch_col = cols_lower.get("exchange")
    itype_col = cols_lower.get("instrument_type")
    symbol_col = cols_lower.get("tradingsymbol") or cols_lower.get("trading_symbol")
    key_col = cols_lower.get("instrument_key") or cols_lower.get("instrument_token")

    if not symbol_col or not key_col:
        raise KeyError(f"Missing symbol/key columns in NSE instruments CSV. Available: {list(idf.columns)}")

    eq_df = idf.copy()
    mask = pd.Series(True, index=eq_df.index)

    if seg_col and itype_col:
        mask = eq_df[seg_col].astype(str).str.upper().isin(["NSE_EQ", "NSE"]) & (
            eq_df[itype_col].astype(str).str.upper().isin(["EQ", "EQUITY"])
        )
    elif seg_col:
        mask = eq_df[seg_col].astype(str).str.upper().isin(["NSE_EQ", "NSE"])
    elif exch_col and itype_col:
        mask = eq_df[exch_col].astype(str).str.upper().isin(["NSE_EQ", "NSE"]) & (
            eq_df[itype_col].astype(str).str.upper().isin(["EQ", "EQUITY"])
        )
    elif exch_col:
        mask = eq_df[exch_col].astype(str).str.upper().isin(["NSE_EQ", "NSE"])

    eq_df = eq_df[mask].copy()
    eq_df[symbol_col] = eq_df[symbol_col].astype(str).str.strip().str.upper()

    mapping = (
        eq_df[eq_df[symbol_col].isin(set(symbols))]
        .drop_duplicates(subset=[symbol_col])
        .set_index(symbol_col)[key_col]
        .to_dict()
    )
    print(f"[Instruments] Mapped {len(mapping)} / {len(symbols)} symbols to Upstox instrument keys.")
    return mapping


def fetch_upstox_3y_candles(token_map: dict[str, str], access_token: str) -> dict[str, pd.DataFrame]:
    """Fetches daily OHLCV candles from Upstox V3 covering warmup + 3-year window."""
    if not access_token:
        raise RuntimeError(
            "UPSTOX_ACCESS_TOKEN is missing. Provide it via workflow_dispatch input or GitHub Secrets."
        )

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    }
    to_date = pd.Timestamp.utcnow().tz_localize(None).strftime("%Y-%m-%d")
    start_ts = pd.to_datetime(TEST_START_DATE) - timedelta(days=WARMUP_DAYS_BEFORE_START)
    from_date = start_ts.strftime("%Y-%m-%d")

    candles_by_sym: dict[str, pd.DataFrame] = {}
    sample_error = None
    short_history_count = 0

    for sym, inst_key in token_map.items():
        encoded_key = requests.utils.quote(inst_key, safe="")
        url = f"{UPSTOX_HIST_V3_BASE}/{encoded_key}/days/1/{to_date}/{from_date}"
        try:
            r = requests.get(url, headers=headers, timeout=20)
            if r.status_code != 200:
                if sample_error is None:
                    sample_error = f"{sym} ({inst_key}) -> HTTP {r.status_code}: {r.text[:200]}"
                continue
            raw_candles = r.json().get("data", {}).get("candles", [])
            if len(raw_candles) < 260:
                short_history_count += 1
                continue

            rows = []
            for c in raw_candles:
                if len(c) >= 6:
                    rows.append({
                        "Date": pd.to_datetime(c[0]).tz_localize(None).normalize(),
                        "Open": float(c[1]),
                        "High": float(c[2]),
                        "Low": float(c[3]),
                        "Close": float(c[4]),
                        "Volume": float(c[5]),
                    })
            df = pd.DataFrame(rows).dropna(subset=["Close", "Volume"])
            if len(df) < 260:
                short_history_count += 1
                continue
            df = df.drop_duplicates(subset=["Date"]).sort_values("Date").set_index("Date")
            candles_by_sym[sym] = df
        except Exception as exc:
            if sample_error is None:
                sample_error = f"{sym} ({inst_key}) -> {exc}"
            continue

    print(
        f"[Upstox 3Y V3 Data] Ready={len(candles_by_sym)} | ShortHistory(<260)={short_history_count} | "
        f"Warmup+3Y Range={from_date}..{to_date} (Test start: {TEST_START_DATE})"
    )
    if sample_error and not candles_by_sym:
        print(f"[Upstox V3 Sample Error] {sample_error}")
    return candles_by_sym


def send_upstox_order_v3(
    access_token: str,
    instrument_token: str,
    side: str,
    qty: int,
    dry_run: bool = True,
) -> dict:
    """Places or logs an Upstox V3 delivery order (supports sandbox/dry-run guard)."""
    payload = {
        "quantity": int(qty),
        "product": "D",
        "validity": "DAY",
        "price": 0,
        "tag": "smallcap_multibagger_3y",
        "instrument_token": instrument_token,
        "order_type": "MARKET",
        "transaction_type": side,
        "disclosed_quantity": 0,
        "trigger_price": 0,
        "is_amo": False,
        "slice": True,
    }
    if dry_run or not access_token:
        return {"mode": "DRY_RUN", "payload": payload}

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if USE_SANDBOX:
        headers["X-Sandbox"] = "true"

    resp = requests.post(UPSTOX_ORDER_V3_URL, json=payload, headers=headers, timeout=15)
    return {"mode": "SANDBOX_LIVE" if USE_SANDBOX else "LIVE", "status": resp.status_code, "response": resp.json()}


def build_features(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    enriched = {}
    for sym, df in bars.items():
        d = df.copy()
        d["daily_ret"] = d["Close"].pct_change()
        d["dma_50"] = d["Close"].rolling(50).mean()
        d["dma_100"] = d["Close"].rolling(100).mean()
        d["dma_200"] = d["Close"].rolling(200).mean()

        mom_12m_1m = (d["Close"].shift(21) / d["Close"].shift(252)) - 1.0
        vol_60d = d["daily_ret"].rolling(60).std() * np.sqrt(252)
        d["adj_mom"] = mom_12m_1m / vol_60d.replace(0, np.nan)

        d["trend_score"] = (d["Close"] > d["dma_50"]).astype(float).rolling(126).mean()

        up_vol = np.where(d["Close"] > d["Close"].shift(1), d["Volume"], 0.0)
        dn_vol = np.where(d["Close"] < d["Close"].shift(1), d["Volume"], 0.0)
        vol_ratio = (
            pd.Series(up_vol, index=d.index).rolling(60).mean()
            / pd.Series(dn_vol, index=d.index).rolling(60).mean().replace(0, np.nan)
        )
        high_52w = d["High"].rolling(252).max()
        d["flow_score"] = vol_ratio.clip(0, 5) * (d["Close"] / high_52w.replace(0, np.nan))

        d["adtv_20d"] = (d["Close"] * d["Volume"]).rolling(20).mean()
        d["circuit_lock"] = (d["High"] == d["Low"]) | (d["Volume"] == 0)
        d["vol_20d"] = d["daily_ret"].rolling(20).std() * np.sqrt(252)
        enriched[sym] = d
    return enriched


def load_ledger() -> dict:
    if not os.path.exists(LEDGER_FILE):
        return {
            "starting_capital": STARTING_CAPITAL,
            "test_window_start": TEST_START_DATE,
            "cash_balance": STARTING_CAPITAL,
            "open_book": {},
            "closed_trades": [],
            "nav_history": [],
            "order_audit": [],
            "cumulative_turnover": 0.0,
            "circuit_holds": 0,
            "last_run_date": None,
        }
    with open(LEDGER_FILE, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_ledger(ledger: dict) -> None:
    with open(LEDGER_FILE, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2)


def run_upstox_3y_step(ledger: dict, enriched: dict[str, pd.DataFrame], token_map: dict[str, str]) -> dict:
    all_trading_days = sorted(list(set().union(*(df.index for df in enriched.values()))))
    if not all_trading_days:
        raise ValueError("No trading days found in Upstox candle data.")

    day_series = pd.Series(all_trading_days, index=all_trading_days)
    month_ends = set(day_series.groupby(day_series.index.to_period("M")).last().values)

    test_start_ts = pd.to_datetime(TEST_START_DATE)
    eligible_days = [dt for dt in all_trading_days if dt >= test_start_ts]

    last_date = pd.to_datetime(ledger["last_run_date"]) if ledger.get("last_run_date") else None
    pending_days = [dt for dt in eligible_days if last_date is None or dt > last_date]

    if not pending_days:
        print(f"[Engine] Already current through {last_date.strftime('%Y-%m-%d')}.")
        return ledger

    cash = float(ledger["cash_balance"])
    book = dict(ledger["open_book"])
    closed = list(ledger["closed_trades"])
    nav_hist = list(ledger["nav_history"])
    order_audit = list(ledger.get("order_audit", []))
    turnover = float(ledger.get("cumulative_turnover", 0.0))
    circuit_holds = int(ledger.get("circuit_holds", 0))

    dry_run = not PLACE_SANDBOX_ORDERS

    for dt in pending_days:
        dt_str = dt.strftime("%Y-%m-%d")
        is_rebalance_day = dt in month_ends

        above_200 = 0
        eligible_200 = 0
        for df in enriched.values():
            if dt in df.index:
                row = df.loc[dt]
                if pd.notna(row["dma_200"]):
                    eligible_200 += 1
                    if row["Close"] > row["dma_200"]:
                        above_200 += 1

        breadth = (above_200 / eligible_200) if eligible_200 > 0 else 0.0

        # 1. Daily 25% trailing stop exits
        exits_today = []
        for sym, pos in list(book.items()):
            df = enriched.get(sym)
            if df is None or dt not in df.index:
                continue
            row = df.loc[dt]
            px = float(row["Close"])
            pos["last_px"] = px
            pos["high_watermark"] = max(float(pos["high_watermark"]), px)

            if px <= float(pos["high_watermark"]) * (1.0 - TRAIL_STOP_DROP):
                if bool(row["circuit_lock"]):
                    circuit_holds += 1
                else:
                    exits_today.append((sym, px, "25% Trailing Stop"))

        for sym, exit_px, reason in exits_today:
            pos = book.pop(sym)
            inst_key = token_map.get(sym, pos.get("instrument_key", ""))
            if inst_key:
                res = send_upstox_order_v3(UPSTOX_ACCESS_TOKEN, inst_key, "SELL", pos["shares"], dry_run=dry_run)
                order_audit.append({"Date": dt_str, "Symbol": sym, "Side": "SELL", "Shares": pos["shares"], "Audit": res})

            gross_val = pos["shares"] * exit_px
            net_val = gross_val * (1.0 - EXIT_FRICTION)
            cash += net_val
            turnover += gross_val
            net_pnl = net_val - pos["total_cost"]
            mult = net_val / pos["total_cost"]
            closed.append({
                "Ticker": sym,
                "BuyDate": pos["buy_date"],
                "SellDate": dt_str,
                "DaysHeld": (dt - pd.to_datetime(pos["buy_date"])).days,
                "BuyPx": round(pos["buy_px"], 2),
                "SellPx": round(exit_px, 2),
                "NetPnL": round(net_pnl, 2),
                "ReturnPct": round((mult - 1.0) * 100, 2),
                "Multiple": round(mult, 2),
                "Reason": reason,
            })

        # 2. Month-end rebalance
        if is_rebalance_day:
            years_since_2023 = max(0, dt.year - 2023)
            adtv_cutoff = 30_000_000 * (1.18 ** years_since_2023)

            scored = []
            for sym, df in enriched.items():
                if dt not in df.index:
                    continue
                row = df.loc[dt]
                if (
                    pd.notna(row["adj_mom"])
                    and pd.notna(row["trend_score"])
                    and pd.notna(row["flow_score"])
                    and pd.notna(row["dma_200"])
                    and row["adtv_20d"] >= adtv_cutoff
                    and not bool(row["circuit_lock"])
                ):
                    scored.append({
                        "sym": sym,
                        "px": float(row["Close"]),
                        "dma_100": float(row["dma_100"]),
                        "dma_200": float(row["dma_200"]),
                        "adj_mom": float(row["adj_mom"]),
                        "trend_score": float(row["trend_score"]),
                        "flow_score": float(row["flow_score"]),
                        "vol_20d": float(row["vol_20d"]) if pd.notna(row["vol_20d"]) else 0.35,
                        "adtv_20d": float(row["adtv_20d"]),
                    })

            if len(scored) >= 30:
                sdf = pd.DataFrame(scored)
                sdf["r_mom"] = sdf["adj_mom"].rank(pct=True)
                sdf["r_trd"] = sdf["trend_score"].rank(pct=True)
                sdf["r_flw"] = sdf["flow_score"].rank(pct=True)
                sdf["alpha_score"] = 0.45 * sdf["r_mom"] + 0.30 * sdf["r_trd"] + 0.25 * sdf["r_flw"]
                sdf["rank_pct"] = sdf["alpha_score"].rank(pct=True)
                rank_lookup = sdf.set_index("sym").to_dict("index")

                for sym in list(book.keys()):
                    pos = book[sym]
                    meta = rank_lookup.get(sym)
                    df = enriched.get(sym)
                    if df is None or dt not in df.index:
                        continue
                    row = df.loc[dt]
                    px = float(row["Close"])
                    pos["last_px"] = px

                    weak_rank = (meta is None) or (meta["rank_pct"] < 0.65)
                    lost_100dma = pd.notna(row["dma_100"]) and (px < float(row["dma_100"]))

                    if weak_rank and lost_100dma:
                        if bool(row["circuit_lock"]):
                            circuit_holds += 1
                            continue
                        pos = book.pop(sym)
                        inst_key = token_map.get(sym, pos.get("instrument_key", ""))
                        if inst_key:
                            res = send_upstox_order_v3(UPSTOX_ACCESS_TOKEN, inst_key, "SELL", pos["shares"], dry_run=dry_run)
                            order_audit.append({"Date": dt_str, "Symbol": sym, "Side": "SELL", "Shares": pos["shares"], "Audit": res})

                        gross_val = pos["shares"] * px
                        net_val = gross_val * (1.0 - EXIT_FRICTION)
                        cash += net_val
                        turnover += gross_val
                        net_pnl = net_val - pos["total_cost"]
                        mult = net_val / pos["total_cost"]
                        closed.append({
                            "Ticker": sym,
                            "BuyDate": pos["buy_date"],
                            "SellDate": dt_str,
                            "DaysHeld": (dt - pd.to_datetime(pos["buy_date"])).days,
                            "BuyPx": round(pos["buy_px"], 2),
                            "SellPx": round(px, 2),
                            "NetPnL": round(net_pnl, 2),
                            "ReturnPct": round((mult - 1.0) * 100, 2),
                            "Multiple": round(mult, 2),
                            "Reason": "Rank <65% + <100DMA",
                        })

                slots_free = MAX_HOLDINGS - len(book)
                if slots_free > 0 and breadth >= BREADTH_ENTRY_FLOOR:
                    entries = sdf[
                        (~sdf["sym"].isin(book.keys()))
                        & (sdf["rank_pct"] >= 0.85)
                        & (sdf["px"] > sdf["dma_200"])
                    ].sort_values("alpha_score", ascending=False).head(slots_free)

                    if not entries.empty:
                        held_val = sum(
                            pos["shares"] * float(enriched[s].loc[dt, "Close"])
                            if (s in enriched and dt in enriched[s].index)
                            else pos["shares"] * float(pos.get("last_px", pos["buy_px"]))
                            for s, pos in book.items()
                        )
                        total_nav = cash + held_val

                        inv_vol = 1.0 / entries["vol_20d"].clip(lower=0.15)
                        weights = inv_vol / inv_vol.sum()

                        for idx, row_pick in entries.iterrows():
                            sym = row_pick["sym"]
                            px = row_pick["px"]
                            alloc = min(
                                total_nav * SINGLE_STOCK_CAP,
                                cash * float(weights.loc[idx]),
                                row_pick["adtv_20d"] * 0.03,
                            )
                            if alloc < 50_000 or cash < alloc:
                                continue

                            qty = int((alloc / (1.0 + ENTRY_FRICTION)) // px)
                            if qty <= 0:
                                continue

                            gross_cost = qty * px
                            full_cost = gross_cost * (1.0 + ENTRY_FRICTION)
                            if full_cost > cash:
                                continue

                            inst_key = token_map.get(sym, "")
                            if inst_key:
                                res = send_upstox_order_v3(UPSTOX_ACCESS_TOKEN, inst_key, "BUY", qty, dry_run=dry_run)
                                order_audit.append({"Date": dt_str, "Symbol": sym, "Side": "BUY", "Shares": qty, "Audit": res})

                            cash -= full_cost
                            turnover += gross_cost
                            book[sym] = {
                                "instrument_key": inst_key,
                                "shares": qty,
                                "buy_date": dt_str,
                                "buy_px": px,
                                "high_watermark": px,
                                "last_px": px,
                                "total_cost": full_cost,
                            }

        # 3. Daily NAV snapshot
        held_val = 0.0
        for sym, pos in book.items():
            df = enriched.get(sym)
            if df is not None and dt in df.index:
                pos["last_px"] = float(df.loc[dt, "Close"])
            held_val += pos["shares"] * float(pos.get("last_px", pos["buy_px"]))

        nav_hist.append({
            "Date": dt_str,
            "NAV": round(cash + held_val, 2),
            "Cash": round(cash, 2),
            "Invested": round(held_val, 2),
            "Positions": len(book),
            "BreadthPct": round(breadth * 100, 2),
        })
        ledger["last_run_date"] = dt_str

    ledger["test_window_start"] = TEST_START_DATE
    ledger["cash_balance"] = round(cash, 2)
    ledger["open_book"] = book
    ledger["closed_trades"] = closed
    ledger["nav_history"] = nav_hist
    ledger["order_audit"] = order_audit
    ledger["cumulative_turnover"] = round(turnover, 2)
    ledger["circuit_holds"] = circuit_holds
    return ledger


def export_reports(ledger: dict) -> None:
    nav_df = pd.DataFrame(ledger["nav_history"])
    trades_df = pd.DataFrame(ledger["closed_trades"])
    open_book = ledger.get("open_book", {})

    if nav_df.empty:
        print("[Report] No NAV rows yet.")
        return

    nav_df.to_csv(os.path.join(REPORT_DIR, "upstox_nav_history.csv"), index=False)
    if not trades_df.empty:
        trades_df.to_csv(os.path.join(REPORT_DIR, "upstox_closed_trades.csv"), index=False)

    holdings_rows = []
    for sym, pos in sorted(open_book.items()):
        shares = int(pos["shares"])
        buy_px = float(pos["buy_px"])
        last_px = float(pos.get("last_px", buy_px))
        total_cost = float(pos["total_cost"])
        mkt_val = shares * last_px
        unreal_pnl = mkt_val - total_cost
        ret_pct = ((mkt_val / total_cost) - 1.0) * 100.0 if total_cost > 0 else 0.0
        holdings_rows.append({
            "Symbol": sym,
            "InstrumentKey": pos.get("instrument_key", ""),
            "BuyDate": pos["buy_date"],
            "Shares": shares,
            "BuyPx": round(buy_px, 2),
            "LastPx": round(last_px, 2),
            "HighWatermark": round(float(pos.get("high_watermark", last_px)), 2),
            "InvestedCost": round(total_cost, 2),
            "MarketValue": round(mkt_val, 2),
            "UnrealizedPnL": round(unreal_pnl, 2),
            "ReturnPct": round(ret_pct, 2),
        })

    holdings_df = pd.DataFrame(holdings_rows)
    holdings_df.to_csv(os.path.join(REPORT_DIR, "upstox_open_holdings.csv"), index=False)

    print(
        f"[Report] Window: {nav_df['Date'].iloc[0]}..{nav_df['Date'].iloc[-1]} | "
        f"Current NAV: ₹{float(nav_df['NAV'].iloc[-1]):,.2f} | Open positions: {len(open_book)}"
    )
    if not holdings_df.empty:
        print("\n=== CURRENT HELD STOCKS ===")
        print(
            holdings_df[["Symbol", "BuyDate", "Shares", "BuyPx", "LastPx", "MarketValue", "UnrealizedPnL", "ReturnPct"]]
            .to_string(index=False)
        )


if __name__ == "__main__":
    t0 = time.time()
    ledger = load_ledger()
    symbols = load_smallcap_symbols()
    token_map = map_upstox_equity_tokens(symbols)
    bars = fetch_upstox_3y_candles(token_map, UPSTOX_ACCESS_TOKEN)
    enriched = build_features(bars)
    updated = run_upstox_3y_step(ledger, enriched, token_map)
    save_ledger(updated)
    export_reports(updated)
    print(f"[Done] Completed in {time.time() - t0:.1f}s.")
