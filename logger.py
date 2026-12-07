"""
Unified logging for Dual-ML Bitcoin Trading Bot.
Based on original binancebasebroker.py's DailyDatedLogHandler.
"""

import os
import logging
import logging.handlers
import csv
import functools
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, Optional

# Completed trades append to today's CSV unless suppressed by sim runs.
_TRADE_CSV_ENABLED = True


def set_trade_csv_enabled(enabled: bool) -> None:
    """Enable/disable appending completed trades to today's CSV."""
    global _TRADE_CSV_ENABLED
    _TRADE_CSV_ENABLED = enabled


def suppress_trade_csv(fn):
    """Decorator: run fn with trade CSV logging disabled (used by sim entry points)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        prev = _TRADE_CSV_ENABLED
        set_trade_csv_enabled(False)
        try:
            return fn(*args, **kwargs)
        finally:
            set_trade_csv_enabled(prev)
    return wrapper

# ── Configuration ──────────────────────────────────────────────────────
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

FILE_LOG_LEVEL = logging.DEBUG
CONSOLE_LOG_LEVEL = logging.INFO
LOG_RETENTION_DAYS = 3

# Size-based rotation: when today's log exceeds MAX_LOG_BYTES it is rotated
# to <file>.N (larger N = older backup), capped at LOG_BACKUP_COUNT, so a
# single long-running day cannot exhaust disk.
MAX_LOG_BYTES = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 3

# Trade CSV
TRADE_CSV_DIR = LOG_DIR
TRADE_CSV_PREFIX = "trades"


# ── Daily Dated Log Handler (from original) ─────────────────────────────
class DailyDatedLogHandler(logging.Handler):
    """Writes one daily file per UTC date with size-based rotation and pruning."""

    def __init__(
        self,
        log_dir: Path = LOG_DIR,
        level: int = FILE_LOG_LEVEL,
        max_bytes: int = MAX_LOG_BYTES,
        backup_count: int = LOG_BACKUP_COUNT,
    ):
        super().__init__(level=level)
        self.log_dir = Path(log_dir)
        self.max_bytes = max_bytes
        self.backup_count = backup_count
        self._stream = None

    @property
    def stream(self):
        return self._stream

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if self._stream is None:
                self._open_today()
            msg = self.format(record)
            if "\n" in msg:
                msg = msg.replace("\n", " | ")
            self._stream.write(msg + "\n")
            self.flush()
            if self._stream.tell() > self.max_bytes:
                self._rotate()
        except Exception:
            self.handleError(record)

    def _open_today(self) -> None:
        self._prune_old_files()
        self._stream = open(self._today(), "a", encoding="utf-8")

    def _rotate(self) -> None:
        self._stream.close()
        self._stream = None
        today = str(self._today())
        for i in range(self.backup_count, 0, -1):
            dst = f"{today}.{i}"
            src = f"{today}.{i-1}"
            if i == 1:
                dst = f"{today}.1"
                src = today
            if Path(dst).exists() and i == self.backup_count:
                Path(dst).unlink()
            if Path(src).exists():
                Path(src).replace(dst)
        self._prune_old_files()
        self._stream = open(self._today(), "a", encoding="utf-8")

    def _today(self) -> Path:
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self.log_dir / f"trading_{date_str}.log"

    def _prune_old_files(self) -> None:
        cutoff = datetime.now(timezone.utc).date() - timedelta(days=LOG_RETENTION_DAYS)
        if not self.log_dir.exists():
            return
        for f in list(self.log_dir.glob("trading_????-??-??.log")) + list(
            self.log_dir.glob("trading_????-??-??.log.*")
        ):
            stem = f.name.split(".log", 1)[0]
            try:
                fdate = datetime.strptime(stem.split("_", 1)[1], "%Y-%m-%d").date()
                if fdate < cutoff:
                    f.unlink()
            except (IndexError, ValueError):
                continue

    def flush(self):
        if self._stream is not None:
            self._stream.flush()

    def close(self):
        if self._stream is not None:
            self._stream.close()
        super().close()


# ── Setup ──────────────────────────────────────────────────────────────
def setup_logging(
    console_level: str = "INFO",
    file_level: str = "DEBUG",
    log_dir: Path = LOG_DIR,
) -> logging.Logger:
    """
    Configure root logger with daily-dated file handler and console.
    Returns the configured root logger.
    """
    log_dir.mkdir(exist_ok=True)

    root = logging.getLogger()
    root.setLevel(FILE_LOG_LEVEL)

    # Clear existing handlers (idempotent)
    root.handlers.clear()

    # ── File Handler (daily-dated, from original) ──────────────────────
    file_handler = DailyDatedLogHandler(log_dir)
    file_handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(message)s"
    ))
    file_handler.setLevel(FILE_LOG_LEVEL)
    root.addHandler(file_handler)

    # ── Console Handler (brief) ────────────────────────────────────────
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(
        fmt="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S"
    ))
    console.setLevel(CONSOLE_LOG_LEVEL)
    root.addHandler(console)

    # Suppress noisy loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("binance").setLevel(logging.WARNING)
    logging.getLogger("catboost").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)

    return root


# ── Trade CSV Logging ──────────────────────────────────────────────────
TRADE_CSV_FIELDS = [
    # ── Timing ─────────────────────────────────────────────────────────
    "signal_time",        # When the strategy generated the signal
    "order_submit_time",  # When broker submitted the order
    "exchange_ack_time",  # When exchange acknowledged the order
    "fill_time",          # When order was fully filled
    # ── Price / Market snapshot at entry ───────────────────────────────
    "symbol",
    "side",               # "long" or "short"
    "bid",                # Best bid at signal time
    "ask",                # Best ask at signal time
    "mid",                # Mid price at signal time
    "requested_price",    # Price used to submit the order
    "fill_price",         # Actual fill price
    # ── Position sizing ────────────────────────────────────────────────
    "qty",                # Position size (base currency)
    "stake_frac",         # Fraction of equity
    "leverage",
    "stop_loss",
    "take_profit",
    "max_hold_hours",
    "regime",
    # ── Exit info ──────────────────────────────────────────────────────
    "exit_reason",        # "sl", "tp", "max_hold", "reversal", "manual"
    "pnl",                # Realized PnL (quote currency)
    "pnl_pct",            # PnL as % of stake
    "equity_before",
    "equity_after",
    # ── Trading costs (absolute, quote currency) ───────────────────────
    "spread",             # Absolute spread cost (quote currency)
    "slippage",           # Absolute slippage cost (quote currency)
    "commission",         # Absolute commission / fee (quote currency)
    "financing",          # Net funding / swap paid (positive = cost)
    "effective_cost",     # spread + slippage + commission + financing
    "effective_cost_frac",# effective_cost / notional (fraction)
    "effective_cost_profit_ratio",  # effective_cost / average expected trade profit
    # ── Legacy aliases (kept for backward compat) ──────────────────────
    "spread_paid",
    "commission_paid",
    "slippage_paid",
    "funding_paid",
    "total_cost",
    "spread_frac",
    "commission_frac",
    "slippage_frac",
    "funding_frac",
    "total_cost_frac",
    # ── ML / strategy metadata ─────────────────────────────────────────
    "tactical_pred",      # Tactical ML prediction at entry
    "decision_meta",      # DecisionModel-derived meta-params at entry
]

def _get_trade_csv_path() -> Path:
    """Get today's trade CSV path."""
    today = datetime.now().strftime("%Y-%m-%d")
    return TRADE_CSV_DIR / f"{TRADE_CSV_PREFIX}_{today}.csv"


def log_trade(trade: Dict[str, Any]) -> None:
    """
    Append a completed trade to today's CSV log.
    Creates file with header if it doesn't exist.
    """
    if not _TRADE_CSV_ENABLED:
        return

    csv_path = _get_trade_csv_path()
    file_exists = csv_path.exists()

    # Ensure all fields present
    row = {field: trade.get(field, "") for field in TRADE_CSV_FIELDS}

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRADE_CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    # Also log to file logger
    logger = logging.getLogger(__name__)
    entry = float(trade.get('fill_price')) if trade.get('fill_price') else 'N/A'
    exit_p = float(trade.get('exit_price')) if trade.get('exit_price') else 'N/A'
    pnl = float(trade.get('pnl')) if trade.get('pnl') else 'N/A'
    pnl_pct = float(trade.get('pnl_pct')) if trade.get('pnl_pct') else 'N/A'
    entry_fmt = f"{entry:.2f}" if isinstance(entry, float) else entry
    exit_fmt = f"{exit_p:.2f}" if isinstance(exit_p, float) else exit_p
    pnl_fmt = f"{pnl:.6f}" if isinstance(pnl, float) else pnl
    pnl_pct_fmt = f"{pnl_pct:.2%}" if isinstance(pnl_pct, float) else pnl_pct
    logger.debug(
        f"TRADE | {trade.get('timestamp')} | {trade.get('side').upper()} | "
        f"Entry: {entry_fmt} | Exit: {exit_fmt} | "
        f"PnL: {pnl_fmt} ({pnl_pct_fmt}) | "
        f"Regime: {trade.get('regime')} | Reason: {trade.get('exit_reason')}"
    )


def log_trade_entry(
    signal_time: datetime,
    order_submit_time: Optional[datetime] = None,
    exchange_ack_time: Optional[datetime] = None,
    fill_time: Optional[datetime] = None,
    symbol: str = "",
    side: str = "",
    bid: float = 0.0,
    ask: float = 0.0,
    mid: float = 0.0,
    requested_price: float = 0.0,
    fill_price: float = 0.0,
    qty: float = 0.0,
    stake_frac: float = 0.0,
    leverage: float = 0.0,
    stop_loss: float = 0.0,
    take_profit: float = 0.0,
    max_hold_hours: float = 0.0,
    regime: str = "",
    tactical_pred: float = 0.0,
    strategic_params: Optional[dict] = None,
    equity_before: float = 0.0,
) -> Dict[str, Any]:
    """
    Create a trade dict for an entry (exit fields left empty).
    Returns the trade dict to be updated on exit.
    """
    import json
    notional = fill_price * qty if fill_price and qty else (requested_price * qty) if requested_price and qty else 0.0
    return {
        "signal_time": signal_time.isoformat(),
        "order_submit_time": order_submit_time.isoformat() if order_submit_time else "",
        "exchange_ack_time": exchange_ack_time.isoformat() if exchange_ack_time else "",
        "fill_time": fill_time.isoformat() if fill_time else "",
        "symbol": symbol,
        "side": side,
        "bid": round(bid, 4) if bid else "",
        "ask": round(ask, 4) if ask else "",
        "mid": round(mid, 4) if mid else "",
        "requested_price": round(requested_price, 4) if requested_price else "",
        "fill_price": round(fill_price, 4) if fill_price else "",
        "qty": round(qty, 6),
        "stake_frac": round(stake_frac, 4),
        "leverage": round(leverage, 2),
        "stop_loss": round(stop_loss, 4),
        "take_profit": round(take_profit, 4),
        "max_hold_hours": round(max_hold_hours, 2),
        "regime": regime,
        "exit_reason": "",
        "pnl": "",
        "pnl_pct": "",
        "equity_before": round(equity_before, 6),
        "equity_after": "",
        # Trading costs — filled on exit
        "spread": "",
        "slippage": "",
        "commission": "",
        "financing": "",
        "effective_cost": "",
        "effective_cost_frac": "",
        "effective_cost_profit_ratio": "",
        # Legacy aliases
        "spread_paid": "",
        "commission_paid": "",
        "slippage_paid": "",
        "funding_paid": "",
        "total_cost": "",
        "spread_frac": "",
        "commission_frac": "",
        "slippage_frac": "",
        "funding_frac": "",
        "total_cost_frac": "",
        "tactical_pred": round(tactical_pred, 6),
        "strategic_params": json.dumps(strategic_params) if strategic_params else "",
        "_notional": notional,
    }


def log_trade_exit(
    trade: Dict[str, Any],
    exit_price: float,
    exit_reason: str,
    pnl: float,
    pnl_pct: float,
    equity_after: float,
    # ── New granular costs ─────────────────────────────────────────────
    spread: float = 0.0,
    slippage: float = 0.0,
    commission: float = 0.0,
    financing: float = 0.0,
    # ── Legacy aliases ─────────────────────────────────────────────────
    fee_paid: float = 0.0,
    slippage_paid: float = 0.0,
    spread_paid: float = 0.0,
    funding_paid: float = 0.0,
    # ── Optional ───────────────────────────────────────────────────────
    avg_expected_trade_profit: float = 0.0,
) -> Dict[str, Any]:
    """
    Update trade dict with exit info and log to CSV.
    Returns the completed trade dict.
    """
    notional = trade.get("_notional", exit_price * abs(trade.get("qty", 1.0)))

    effective_cost = spread + slippage + commission + financing
    total_cost = spread_paid + fee_paid + slippage_paid + funding_paid or effective_cost

    # Cost estimation fallback: if all actual costs are zero, estimate realistic costs
    if effective_cost == 0.0 and notional > 0:
        entry_time_str = trade.get("fill_time", "")
        est = _estimate_trading_costs(
            entry_price=trade.get("entry_price", exit_price),
            exit_price=exit_price,
            qty=trade.get("qty", 1.0),
            entry_time_str=entry_time_str,
        )
        # Only apply estimates if they differ significantly from zero
        est_total = est["commission"] + est["spread"] + est["slippage"] + est["financing"]
        if est_total > 0.01:  # Only use if estimate is meaningful
            spread = est["spread"]
            slippage = est["slippage"]
            commission = est["commission"]
            financing = est["financing"]
            effective_cost = est_total
            total_cost = est_total

    trade.update({
        "exit_price": round(exit_price, 4),
        "exit_reason": exit_reason,
        "pnl": round(pnl, 6),
        "pnl_pct": round(pnl_pct, 6),
        "equity_after": round(equity_after, 6),
        # New granular costs
        "spread": round(spread, 6),
        "slippage": round(slippage, 6),
        "commission": round(commission, 6),
        "financing": round(financing, 6),
        "effective_cost": round(effective_cost, 6),
        "effective_cost_frac": round(effective_cost / notional, 8) if notional else "",
        "effective_cost_profit_ratio": round(effective_cost / avg_expected_trade_profit, 4) if avg_expected_trade_profit else "",
        # Legacy aliases
        "spread_paid": round(spread_paid or spread, 6),
        "commission_paid": round(fee_paid or commission, 6),
        "slippage_paid": round(slippage_paid or slippage, 6),
        "funding_paid": round(funding_paid or financing, 6),
        "total_cost": round(total_cost, 6),
        "spread_frac": round((spread_paid or spread) / notional, 8) if notional else "",
        "commission_frac": round((fee_paid or commission) / notional, 8) if notional else "",
        "slippage_frac": round((slippage_paid or slippage) / notional, 8) if notional else "",
        "funding_frac": round((funding_paid or financing) / notional, 8) if notional else "",
        "total_cost_frac": round(total_cost / notional, 8) if notional else "",
    })
    log_trade(trade)
    return trade



def _estimate_trading_costs(
    entry_price: float,
    exit_price: float,
    qty: float,
    entry_time_str: str = "",
) -> Dict[str, float]:
    """
    Estimate trading costs when exchange doesn't provide them.
    Uses Binance Futures typical fee structure.
    """
    notional = abs(qty) * exit_price
    
    # Binance Futures typical fees (taker)
    commission_rate = 0.0004  # 0.04% taker fee
    commission = notional * commission_rate
    
    # Spread estimate: assume 1-2 bps for BTCUSDT on testnet
    spread_bps = 1.5  # basis points
    spread = notional * (spread_bps / 10000)
    
    # Slippage estimate: assume 1-2 bps
    slippage_bps = 1.0
    slippage = notional * (slippage_bps / 10000)
    
    # Financing (funding) estimate for the hold period
    # Rough approximation: funding rate * notional * hours_held / 8 (8h funding interval)
    financing = 0.0
    if entry_time_str:
        try:
            from datetime import datetime
            entry_time = datetime.fromisoformat(entry_time_str.replace('Z', '+00:00'))
            exit_time = datetime.now()
            hours_held = (exit_time - entry_time).total_seconds() / 3600
            funding_rate = 0.0001  # 0.01% per 8h typical
            financing = notional * funding_rate * (hours_held / 8)
        except Exception:
            financing = notional * 0.0001  # fallback
    
    return {
        "commission": round(commission, 6),
        "spread": round(spread, 6),
        "slippage": round(slippage, 6),
        "financing": round(financing, 6),
    }

# ── Cost Tracking Dashboard (Improvement 4) ────────────────────────────
COST_CSV_PATH = LOG_DIR / "cost_summary.csv"
_COST_CSV_FIELDS = [
    "timestamp",
    "trade_id",
    "side",
    "spread_cost",
    "commission",
    "slippage",
    "financing",
    "total_cost",
    "pred",
    "notional",
    "expected_profit",
    "cost_ratio",
    "net_edge",
]


def _ensure_cost_csv() -> None:
    """Create cost_summary.csv with header if it doesn't exist."""
    if not COST_CSV_PATH.exists():
        with open(COST_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_COST_CSV_FIELDS)
            writer.writeheader()


def log_cost_summary(
    trade_id: str,
    side: str,
    spread_cost: float,
    commission: float,
    slippage: float,
    financing: float,
    total_cost: float,
) -> None:
    """Log a structured cost summary line to logger and CSV."""
    logger = logging.getLogger(__name__)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info(
        f"COST_SUMMARY trade_id={trade_id} side={side} "
        f"spread_cost={spread_cost:.2f} commission={commission:.2f} "
        f"slippage={slippage:.2f} financing={financing:.2f} "
        f"total={total_cost:.2f}"
    )
    _ensure_cost_csv()
    with open(COST_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_COST_CSV_FIELDS)
        writer.writerow({
            "timestamp": ts,
            "trade_id": trade_id,
            "side": side,
            "spread_cost": round(spread_cost, 2),
            "commission": round(commission, 2),
            "slippage": round(slippage, 2),
            "financing": round(financing, 2),
            "total_cost": round(total_cost, 2),
            "pred": "",
            "notional": "",
            "expected_profit": "",
            "cost_ratio": "",
            "net_edge": "",
        })


def log_edge_summary(
    trade_id: str,
    pred: float,
    notional: float,
    expected_profit: float,
    total_cost: float,
) -> None:
    """Log a structured edge summary line to logger and CSV."""
    logger = logging.getLogger(__name__)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cost_ratio = total_cost / expected_profit if expected_profit > 0 else 0.0
    net_edge = expected_profit - total_cost
    logger.info(
        f"EDGE_SUMMARY trade_id={trade_id} pred={pred:+.6f} "
        f"notional={notional:.2f} expected_profit={expected_profit:.2f} "
        f"cost_ratio={cost_ratio:.2f} net_edge={net_edge:.2f}"
    )
    _ensure_cost_csv()
    with open(COST_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_COST_CSV_FIELDS)
        writer.writerow({
            "timestamp": ts,
            "trade_id": trade_id,
            "side": "",
            "spread_cost": "",
            "commission": "",
            "slippage": "",
            "financing": "",
            "total_cost": "",
            "pred": round(pred, 6),
            "notional": round(notional, 2),
            "expected_profit": round(expected_profit, 2),
            "cost_ratio": round(cost_ratio, 4),
            "net_edge": round(net_edge, 2),
        })


# ── Convenience Logging Functions ──────────────────────────────────────
def log_info(msg: str) -> None:
    """Log INFO to console + file."""
    logging.getLogger(__name__).info(msg)


def log_debug(msg: str) -> None:
    """Log DEBUG to file only."""
    logging.getLogger(__name__).debug(msg)


def log_warning(msg: str) -> None:
    """Log WARNING to console + file."""
    logging.getLogger(__name__).warning(msg)


def log_error(msg: str) -> None:
    """Log ERROR to console + file."""
    logging.getLogger(__name__).error(msg)


# ── Equity Curve Logging (Optional) ────────────────────────────────────
EQUITY_CSV_FIELDS = ["timestamp", "equity", "position", "unrealized_pnl"]

def _get_equity_csv_path() -> Path:
    today = datetime.now().strftime("%Y-%m-%d")
    return LOG_DIR / f"equity_{today}.csv"


def log_equity(timestamp: datetime, equity: float, position: float = 0.0, unrealized_pnl: float = 0.0):
    """Log equity curve point to CSV."""
    csv_path = _get_equity_csv_path()
    file_exists = csv_path.exists()

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EQUITY_CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": timestamp.isoformat(),
            "equity": round(equity, 6),
            "position": round(position, 6),
            "unrealized_pnl": round(unrealized_pnl, 6),
        })


# ── Module Initialization ──────────────────────────────────────────────
# Auto-setup when imported
if not logging.getLogger().handlers:
    setup_logging()