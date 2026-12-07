"""
Broker interface for Model-Driven Bitcoin Trading Bot.
Supports: BinanceBroker (live) + MockBroker (simulation).
Based on original binancebasebroker.py and binancefuturesbroker.py
"""

import threading
import time
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timezone, timedelta
from pathlib import Path
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
import re as _re

from binance.client import Client
from binance.enums import *
from binance.exceptions import BinanceAPIException

import config
from config import (
    SYMBOL, TACTICAL_TF,
    INITIAL_EQUITY, FEE, SLIPPAGE,
    is_testnet_env,
)

# ── Constants ───────────────────────────────────────────────────────────
MIN_TRADEABLE_QUANTITY = 0.001
MIN_ORDER_NOTIONAL = 50.0  # USD minimum notional for market orders (testnet requirement)
TRADEABLE_QUANTITY_PRECISION = 3
SIGNAL_LONG = "long"
SIGNAL_SHORT = "short"
SIGNAL_HOLD = "hold"

# Logging setup (from original)
LOG_DIR = Path("logs")
LOG_RETENTION_DAYS = 10
LOG_MAX_BYTES = 5 * 1024 * 1024  # 5 MB
LOG_MAX_LINES = 10_000
LOG_FILE_LEVEL = logging.DEBUG
LOG_CONSOLE_LEVEL = logging.INFO


def _today_log_path() -> Path:
    return LOG_DIR / f"trading_{datetime.now(timezone.utc):%Y-%m-%d}.log"


class DailyDatedLogHandler(logging.Handler):
    """Daily rotating log handler with date suffix (from original)."""

    def __init__(self, log_dir: Path, level: int = LOG_FILE_LEVEL):
        super().__init__(level=level)
        self.log_dir = log_dir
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
        except Exception:
            self.handleError(record)

    def _open_today(self) -> None:
        self._prune_old_files()
        self._stream = open(self._today(), "a", encoding="utf-8")

    def _today(self) -> Path:
        return _today_log_path()

    def _prune_old_files(self) -> None:
        cutoff = datetime.now(timezone.utc).date() - timedelta(days=LOG_RETENTION_DAYS)
        if not self.log_dir.exists():
            return
        for f in self.log_dir.glob("trading_????-??-??.log"):
            try:
                fdate = datetime.strptime(f.stem.split("_", 1)[1], "%Y-%m-%d").date()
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


# ── Rate Limiter (from original) ───────────────────────────────────────
ENDPOINT_WEIGHTS: Dict[str, int] = {
    "futures_account_balance": 25,
    "futures_position_information": 10,
    "futures_symbol_ticker": 2,
    "futures_klines": 2,
    "futures_create_order": 1,
    "futures_change_leverage": 1,
    "futures_change_margin_type": 1,
    "futures_get_open_orders": 10,
    "futures_cancel_order": 1,
    "get_symbol_ticker": 2,
    "get_klines": 2,
}
_DEFAULT_WEIGHT = 20
_INTER_REQUEST_DELAY = 0.5


def _estimate_weight(uri: str, method: str = "GET") -> int:
    for keyword, weight in ENDPOINT_WEIGHTS.items():
        if keyword in uri:
            return weight
    return _DEFAULT_WEIGHT + (10 if method.upper() == "POST" else 0)


class BinanceRateLimiter:
    """Token-bucket rate limiter with circuit breaker (from original)."""

    def __init__(self, max_weight: int = 1000, window: int = 60):
        self.max_weight = max_weight
        self.window = window
        self._used = 0
        self._window_start: float = 0.0
        self._cooldown_until: float = 0.0
        self._ban_count: int = 0
        self._lock = threading.Lock()

    def acquire(self, weight: int) -> None:
        self._wait_cooldown()
        with self._lock:
            self._reset_if_expired()
            while self._used + weight > self.max_weight:
                remaining = self.window - (time.time() - self._window_start)
                if remaining > 0:
                    time.sleep(min(remaining, 1.0))
                self._reset_if_expired()
            self._used += weight

    def set_used(self, weight: int) -> None:
        with self._lock:
            self._reset_if_expired()
            self._used = weight
            self._window_start = time.time()

    def enter_cooldown(self, ban_until_ms: int = 0) -> None:
        with self._lock:
            now = time.time()
            default_seconds = min(300.0, 30.0 * (2.0 ** self._ban_count))
            self._ban_count += 1
            if ban_until_ms > 0:
                ban_remaining = (ban_until_ms / 1000.0) - now
                cooldown = max(default_seconds, ban_remaining)
            else:
                cooldown = default_seconds
            self._cooldown_until = now + cooldown

    def _reset_if_expired(self) -> None:
        now = time.time()
        if now - self._window_start >= self.window:
            self._used = 0
            self._window_start = now

    def _wait_cooldown(self) -> None:
        now = time.time()
        if now < self._cooldown_until:
            remaining = self._cooldown_until - now
            logging.warning(f"Rate-limit cooldown: sleeping {remaining:.0f}s (ban #{self._ban_count})")
            time.sleep(remaining)


# ── Position Cache (from original) ─────────────────────────────────────
@dataclass
class _PositionData:
    amount: float
    entry_price: float
    leverage: Optional[int]
    liquidation_price: Optional[float]
    cached_at: float


class _PositionCache:
    """Thread-safe short-lived cache for exchange position data."""

    def __init__(self, ttl: float = 2.0):
        self._ttl = ttl
        self._lock = threading.Lock()
        self._data: Optional[_PositionData] = None

    def get(self) -> Optional[_PositionData]:
        with self._lock:
            if self._data is None:
                return None
            if time.time() - self._data.cached_at > self._ttl:
                self._data = None
                return None
            return self._data

    def set(self, data: _PositionData) -> None:
        with self._lock:
            self._data = data

    def invalidate(self) -> None:
        with self._lock:
            self._data = None


# ── Data Classes ────────────────────────────────────────────────────────
@dataclass
class BracketResult:
    success: bool
    error: str = ""
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PositionResult:
    amount: float
    entry_price: float


@dataclass
class MarketOrderResult:
    order_id: str
    entry_price: Optional[float]
    # Trading cost metadata (populated by broker)
    commission: float = 0.0          # Commission paid (quote currency)
    commission_asset: str = ""       # Asset in which commission was charged
    slippage: float = 0.0            # Slippage amount (quote currency)


@dataclass
class BracketOrderResult:
    tp_order_id: str
    sl_order_id: str


@dataclass
class ClosePositionResult:
    fill_price: Optional[float]
    commission: float = 0.0
    slippage: float = 0.0
    spread: float = 0.0
    financing: float = 0.0


# ═══════════════════════════════════════════════════════════════════════
# Base Broker
# ═══════════════════════════════════════════════════════════════════════

class BaseBroker(ABC):
    """Abstract broker interface."""

    def __init__(self):
        self._cached_balance = None
        self._balance_cache_time = 0
        self._balance_cache_duration = 5
        self._klines_cache: Dict[Tuple[str, str], Tuple[pd.DataFrame, float]] = {}
        self._position_cache = _PositionCache(ttl=2.0)
        self.logger = logging.getLogger(self.__class__.__name__)

    @abstractmethod
    def setup_client(self):
        pass

    @abstractmethod
    def get_cash(self, quote_asset_symbol: str = "USDT") -> float:
        pass

    @abstractmethod
    def get_position(self, symbol: str) -> Optional[PositionResult]:
        pass

    @abstractmethod
    def get_last_price(self, symbol: str) -> float:
        pass

    @abstractmethod
    def _create_market_order(self, symbol: str, side: str, quantity: float) -> Optional[MarketOrderResult]:
        pass

    @abstractmethod
    def _create_bracket_order(self, *args, **kwargs):
        pass

    @abstractmethod
    def cancel_open_orders(self, symbol: str, max_retries: int, base_delay: float):
        pass

    @abstractmethod
    def close_position(self, symbol: str, position: float) -> Optional[ClosePositionResult]:
        pass

    def _parse_timeframe_to_minutes(self, timeframe: str) -> int:
        if not timeframe:
            return 5
        unit = timeframe[-1]
        try:
            value = int(timeframe[:-1])
        except ValueError:
            return 5
        if unit == 'h':
            return value * 60
        elif unit == 'd':
            return value * 1440
        return value

    def _klines_cache_ttl(self, timeframe: str) -> float:
        minutes = self._parse_timeframe_to_minutes(timeframe)
        base_ttl = max(30.0, minutes * 0.8 * 60.0)
        return min(base_ttl, getattr(config, "KLINE_CACHE_TTL_LIVE", 60))

    def get_historical_prices(
        self,
        symbol: str,
        length: int,
        timeframe: str = "15m"
    ) -> Optional[pd.DataFrame]:
        """Fetch historical OHLCV data with caching (from original)."""
        cache_key = (symbol, timeframe)
        now = time.time()

        if cache_key in self._klines_cache:
            cached_df, cached_at = self._klines_cache[cache_key]
            ttl = self._klines_cache_ttl(timeframe)
            cache_age = now - cached_at
            if cache_age < ttl and len(cached_df) >= length:
                self.logger.debug(f"Cache HIT for {symbol} {timeframe}")
                return cached_df
            self.logger.debug(f"Cache MISS for {symbol} {timeframe}")

        try:
            interval_map = {
                "1m": Client.KLINE_INTERVAL_1MINUTE,
                "3m": Client.KLINE_INTERVAL_3MINUTE,
                "5m": Client.KLINE_INTERVAL_5MINUTE,
                "15m": Client.KLINE_INTERVAL_15MINUTE,
                "1h": Client.KLINE_INTERVAL_1HOUR,
                "1d": Client.KLINE_INTERVAL_1DAY,
            }
            interval = interval_map.get(timeframe, Client.KLINE_INTERVAL_5MINUTE)

            klines = self._fetch_klines(symbol=symbol, interval=interval, limit=length)

            df = pd.DataFrame(klines, columns=[
                "timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_asset_volume", "number_of_trades",
                "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore"
            ])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            # Keep quote_volume for absolute volume gating (Oct 5 post-mortem)
            df = df[["timestamp", "open", "high", "low", "close", "volume", "quote_asset_volume"]]
            df = df.rename(columns={"quote_asset_volume": "quote_volume"})
            df.set_index("timestamp", inplace=True)
            df = df.astype(float)

            self._klines_cache[cache_key] = (df, time.time())
            return df
        except Exception as e:
            self.logger.error(f"Error fetching historical prices for {symbol}: {e}")
            if cache_key in self._klines_cache:
                cached_df, _ = self._klines_cache[cache_key]
                self.logger.warning(f"Returning stale cached data for {symbol}")
                return cached_df
            return None

    def _fetch_klines(self, symbol: str, interval: str, limit: int):
        raise NotImplementedError

    def get_historical_prices_multi(
        self,
        symbol: str,
        requests: List[Tuple[int, str]],
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch multiple (length, timeframe) klines requests in parallel.

        Each worker calls the existing get_historical_prices, so the klines
        cache and the rate limiter are shared and respected. Workers serialize
        on the rate limiter; independent requests overlap their network time.

        Returns:
            Dict mapping timeframe -> df for successful fetches (None skipped).
        """
        from concurrent.futures import ThreadPoolExecutor

        workers = getattr(config, "PARALLEL_FETCH_WORKERS", 3) or 1

        def _fetch(req: Tuple[int, str]) -> Tuple[str, Optional[pd.DataFrame]]:
            length, timeframe = req
            return timeframe, self.get_historical_prices(symbol, length, timeframe)

        results: Dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for timeframe, df in executor.map(_fetch, requests):
                if df is not None:
                    results[timeframe] = df
        return results


# ═══════════════════════════════════════════════════════════════════════
# Binance Futures Broker (from original binancefuturesbroker.py)
# ═══════════════════════════════════════════════════════════════════════

class BinanceBroker(BaseBroker):
    """
    Binance Futures broker with rate limiter, caching, and bracket orders.
    Environment selected via TRADING_ENV (config): testnet=debug, mainnet=production.
    """

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        testnet: Optional[bool] = None,
        symbol: str = SYMBOL,
    ):
        super().__init__()
        self.symbol = symbol
        self.api_key = api_key
        self.api_secret = api_secret
        # None → inherit from TRADING_ENV so callers who omit the flag follow
        # the configured environment (testnet by default, mainnet in production).
        self.testnet = is_testnet_env() if testnet is None else testnet
        self.client = None
        self.setup_client()

        # Trading cost parameters (broker/market specific)
        self.fee = getattr(config, "FEE", 0.0004)
        self.slippage = getattr(config, "SLIPPAGE", 0.0003)
        self.spread = getattr(config, "SPREAD", 0.0001)
        self.funding_rate = getattr(config, "FUNDING_RATE", 0.0)
        self.funding_interval_hours = getattr(config, "FUNDING_INTERVAL_HOURS", 8)

        # Fetch actual rates from exchange at init
        self._load_symbol_trading_rules()

        # Position tracking for financing calculation
        self.entry_time: Optional[datetime] = None

        # Hybrid trailing state: last synced SL/TP prices (for testnet simulation)
        self._last_synced_sl_price: Optional[float] = None
        self._last_synced_tp_price: Optional[float] = None

    def setup_client(self):
        self.client = Client(
            api_key=self.api_key,
            api_secret=self.api_secret,
            testnet=self.testnet,
        )
        self._install_rate_limiter()
        self.logger.info(f"Connected to Binance Futures ({'testnet' if self.testnet else 'mainnet'})")

    def _load_symbol_trading_rules(self):
        """Fetch actual trading rules from exchange and update cost parameters.

        Reads the symbol configuration (filters for lot_size, price_filter) and
        the fee_rate endpoint to populate self.fee, self.spread, and
        self.funding_rate from real exchange data instead of defaults.
        """
        sym = self.symbol
        try:
            # futures_exchange_info() returns ALL symbols; filter for ours.
            all_symbols = self.client.futures_exchange_info()  # type: ignore[attr-defined]
            sym_info = None
            for s in all_symbols.get("symbols", []):
                if s.get("symbol") == sym:
                    sym_info = s
                    break
            if not sym_info:
                self.logger.warning(f"No symbol info for {sym}; keeping defaults")
                return

            # ── Taker fee from fee_rate ──────────────────────────────────
            # futures_fee_rate() does not exist on python-binance Client;
            # keep the config default (0.0004 = 0.04%) which matches
            # Binance Futures taker fee.
            self.logger.info(f"Using default taker fee for {sym}: {self.fee:.6f} ({self.fee:.4%})")

            # ── Spread from order book snapshot ──────────────────────────
            try:
                depth = self.client.futures_order_book(symbol=sym, limit=5)  # type: ignore[attr-defined]
                bid = float(depth["bids"][0][0])
                ask = float(depth["asks"][0][0])
                mid = (bid + ask) / 2
                if mid > 0:
                    self.spread = (ask - bid) / mid
                    self.logger.info(
                        f"Loaded spread for {sym}: {self.spread:.8f} "
                        f"({self.spread:.4%}, bid={bid:.2f}, ask={ask:.2f})"
                    )
            except Exception as e:
                self.logger.warning(f"Could not fetch order book for {sym}: {e}")

            # ── Funding rate ───────────────────────────────────────────
            try:
                funding = self.client.futures_funding_rate(symbol=sym)  # type: ignore[attr-defined]
                if funding:
                    # futures_funding_rate returns a list; take the first entry.
                    if isinstance(funding, list) and funding:
                        rate = float(funding[0].get("fundingRate", 0))
                    else:
                        rate = float(funding.get("fundingRate", 0))
                    self.funding_rate = rate
                    self.logger.info(
                        f"Loaded funding rate for {sym}: {self.funding_rate:.8f} "
                        f"({self.funding_rate:.4%})"
                    )
            except Exception as e:
                self.logger.warning(f"Could not fetch funding rate for {sym}: {e}")

        except Exception as e:
            self.logger.warning(f"Could not load trading rules for {sym}: {e}")

    def _install_rate_limiter(self):
        """Install rate limiter with circuit breaker (from original)."""
        limiter = BinanceRateLimiter(max_weight=1000)
        original_request = self.client._request  # type: ignore[attr-defined]
        _last_request_time: float = 0.0
        _request_count = 0

        def _parse_ban_ms(msg: str) -> int:
            m = _re.search(r"banned until (\d+)", msg)
            return int(m.group(1)) if m else 0

        def _wrapped(method, uri, signed, force_params=False, **kwargs):
            nonlocal _last_request_time, _request_count

            now = time.time()
            since_last = now - _last_request_time
            _request_count += 1

            # Inter-request delay
            if since_last < _INTER_REQUEST_DELAY:
                time.sleep(_INTER_REQUEST_DELAY - since_last)

            # Estimate weight and acquire budget
            weight = _estimate_weight(uri, method)
            limiter.acquire(weight=weight)

            try:
                t0 = time.time()
                result = original_request(method, uri, signed, force_params, **kwargs)
                elapsed = time.time() - t0
                resp = getattr(self.client, "response", None)
                server_weight = None
                if resp is not None:
                    h = resp.headers.get("x-mbx-used-weight-1m")
                    if h is not None:
                        try:
                            server_weight = int(h)
                            limiter.set_used(server_weight)
                        except ValueError:
                            pass
                self.logger.debug(
                    f"API response #{_request_count}: {method} {uri.split('?')[0][-40:]} "
                    f"({elapsed*1000:.0f}ms, weight={server_weight or '?'})"
                )
                return result
            except BinanceAPIException as exc:
                raw_params = kwargs.get("data", kwargs.get("params", ""))
                self.logger.error(f"API error: {method} {uri} — params={raw_params} — code={exc.code}")
                if "-1003" in str(exc):
                    ban_ms = _parse_ban_ms(str(exc))
                    self.logger.error(f"Rate-limit ban detected — entering cooldown")
                    limiter.enter_cooldown(ban_until_ms=ban_ms)
                raise
            finally:
                _last_request_time = time.time()

        self.client._request = _wrapped  # type: ignore[attr-defined]
        self.logger.info(f"Rate limiter installed (max {limiter.max_weight} weight/min)")

    # ── Price Feed ─────────────────────────────────────────────────────
    def get_last_price(self, symbol: str = None) -> float:
        sym = symbol or self.symbol
        try:
            ticker = self.client.futures_symbol_ticker(symbol=sym)  # type: ignore[attr-defined]
            return float(ticker["price"])
        except Exception as e:
            self.logger.error(f"Failed to get price for {sym}: {e}")
            return 0.0

    def get_market_snapshot(self, symbol: str = None) -> Tuple[float, float, float]:
        """Return (bid, ask, mid) from the current order book.

        Used by the strategy to populate the new trade-log fields
        (bid, ask, mid) at signal/entry/exit time.  Fail-open: returns
        (0, 0, 0) on any error so the live loop never halts.
        """
        sym = symbol or self.symbol
        try:
            depth = self.client.futures_order_book(symbol=sym, limit=5)  # type: ignore[attr-defined]
            if depth.get("bids") and depth.get("asks"):
                bid = float(depth["bids"][0][0])
                ask = float(depth["asks"][0][0])
                mid = (bid + ask) / 2.0
                return bid, ask, mid
        except Exception as e:
            self.logger.debug(f"Market snapshot order_book failed for {sym}: {e}")

        # Fallback: use ticker to estimate spread from mid-price
        try:
            price = self.get_last_price(sym)
            if price > 0:
                spread_frac = getattr(self.config, "SPREAD", 0.0001) if hasattr(self, "config") else 0.0001
                spread_pts = price * spread_frac
                bid = price - spread_pts / 2.0
                ask = price + spread_pts / 2.0
                mid = price
                return bid, ask, mid
        except Exception as e:
            self.logger.debug(f"Market snapshot ticker fallback failed for {sym}: {e}")

        return 0.0, 0.0, 0.0

    # ── Cash ───────────────────────────────────────────────────────────
    def get_cash(self, quote_asset_symbol="USDT") -> float:
        now = time.time()
        if self._cached_balance is not None and now - self._balance_cache_time < self._balance_cache_duration:
            return self._cached_balance
        try:
            balances = self.client.futures_account_balance()  # type: ignore[attr-defined]
            bal = next((b for b in balances if b["asset"] == quote_asset_symbol), None)
            result = float(bal["balance"]) if bal else 0.0
            self._cached_balance = result
            self._balance_cache_time = now
            return result
        except Exception as e:
            self.logger.error(f"Failed to get cash: {e}")
            return 0.0

    def get_equity(self) -> float:
        """Alias for get_cash."""
        return self.get_cash()

    # ── Position Data (with cache) ─────────────────────────────────────
    def _cache_position_data(self, symbol: str) -> Optional[_PositionData]:
        try:
            positions = self.client.futures_position_information(symbol=symbol)  # type: ignore[attr-defined]
            if not positions:
                self._position_cache.invalidate()
                return None
            pos = positions[0]
            amt = float(pos.get("positionAmt", 0.0))
            entry = float(pos.get("entryPrice", 0.0))
            lev = int(pos.get("leverage", 0)) or None
            liq = float(pos.get("liquidationPrice", 0.0)) or None

            data = _PositionData(
                amount=amt,
                entry_price=entry,
                leverage=lev,
                liquidation_price=liq if liq and liq > 0 else None,
                cached_at=time.time(),
            )
            self._position_cache.set(data)
            return data
        except Exception as e:
            if "-1003" in str(e):
                raise
            self.logger.error(f"Error caching position data for {symbol}: {e}")
            self._position_cache.invalidate()
            return None

    def get_position(self, symbol: str = None) -> Optional[PositionResult]:
        sym = symbol or self.symbol
        cached = self._position_cache.get()
        if cached is not None:
            amt = cached.amount if abs(cached.amount) >= MIN_TRADEABLE_QUANTITY else None
            return PositionResult(amount=amt, entry_price=cached.entry_price)

        data = self._cache_position_data(sym)
        if data is None:
            return None
        amt = data.amount if abs(data.amount) >= MIN_TRADEABLE_QUANTITY else None
        return PositionResult(amount=amt, entry_price=data.entry_price)

    def get_position_leverage(self, symbol: str = None) -> Optional[int]:
        sym = symbol or self.symbol
        cached = self._position_cache.get()
        if cached is not None:
            return cached.leverage
        data = self._cache_position_data(sym)
        return data.leverage if data else None

    def get_liquidation_price(self, symbol: str = None) -> Optional[float]:
        sym = symbol or self.symbol
        cached = self._position_cache.get()
        if cached is not None:
            return cached.liquidation_price
        data = self._cache_position_data(sym)
        return data.liquidation_price if data else None

    # ── Orders ─────────────────────────────────────────────────────────
    def _create_market_order(self, symbol: str, side: str, quantity: float) -> Optional[MarketOrderResult]:
        try:
            order = self.client.futures_create_order(  # type: ignore[attr-defined]
                symbol=symbol,
                side=side,
                type=ORDER_TYPE_MARKET,
                quantity=quantity,
            )
            # Extract commission from order response
            commissions = order.get("commissions", [])
            commission_total = 0.0
            commission_asset = ""
            if isinstance(commissions, list):
                for c in commissions:
                    commission_total += float(c.get("quoteAdjustment", 0) or c.get("commission", 0))
                    if not commission_asset:
                        commission_asset = c.get("asset", "")
            elif isinstance(commissions, dict):
                commission_total = float(commissions.get("quoteAdjustment", 0) or commissions.get("commission", 0))
                commission_asset = commissions.get("asset", "")

            # Compute slippage: difference between expected (last price) and fill price
            # Binance testnet market order ACKs often return avgPrice="0" — treat it as missing.
            avg = order.get("avgPrice")
            if avg and str(avg).strip() not in ("0", "0.0", "0.00", "0.000"):
                fill_price = str(avg)
            else:
                fill_price = None

            expected_price = self.get_last_price(symbol)
            slippage = 0.0
            if expected_price > 0 and fill_price and float(fill_price) > 0:
                slippage = abs(float(fill_price) - expected_price) * quantity

            return MarketOrderResult(
                order_id=str(order.get("orderId")),
                entry_price=float(fill_price) if fill_price else None,
                commission=commission_total,
                commission_asset=commission_asset,
                slippage=slippage,
            )
        except Exception as e:
            self.logger.error(f"Market order failed: {e}")
            return None

    def _create_bracket_order(self, symbol, amount, side, tp_price, sl_price) -> Optional[BracketOrderResult]:
        try:
            exit_side = SIDE_SELL if side == SIDE_BUY else SIDE_BUY
            # Round to exchange-accepted precision (1 dp for high-value assets).
            tp_rounded = round(tp_price, 1) if tp_price >= 1000 else round(tp_price, 2)
            sl_rounded = round(sl_price, 1) if sl_price >= 1000 else round(sl_price, 2)
            self.logger.info(
                f"[BRACKET CREATE] Symbol: {symbol}, Side: {side}, "
                f"TP: {tp_price:.6f} -> {tp_rounded:.2f}, SL: {sl_price:.6f} -> {sl_rounded:.2f}, "
                f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
            )
            tp_order = self.client.futures_create_order(  # type: ignore[attr-defined]
                symbol=symbol,
                side=exit_side,
                type=FUTURE_ORDER_TYPE_TAKE_PROFIT_MARKET,
                stopPrice=tp_rounded,
                closePosition=True,
            )
            sl_order = self.client.futures_create_order(  # type: ignore[attr-defined]
                symbol=symbol,
                side=exit_side,
                type=FUTURE_ORDER_TYPE_STOP_MARKET,
                stopPrice=sl_rounded,
                closePosition=True,
            )
            tp_id = str(tp_order.get("algoId"))
            sl_id = str(sl_order.get("algoId"))
            self.logger.info(
                f"[BRACKET SUCCESS] Symbol: {symbol}, TP ID: {tp_id}, SL ID: {sl_id}"
            )
            return BracketOrderResult(tp_order_id=tp_id, sl_order_id=sl_id)
        except Exception as e:
            err_str = str(e)
            if "-4130" in err_str:
                self.logger.warning(
                    f"[BRACKET STALE] Symbol: {symbol}, Side: {side}, "
                    f"TP: {tp_price:.2f}, SL: {sl_price:.2f}, "
                    f"Error: {e}, Retrying once..."
                )
                self._cancel_all_open_orders(symbol)
                try:
                    exit_side = SIDE_SELL if side == SIDE_BUY else SIDE_BUY
                    tp_rounded = round(tp_price, 1) if tp_price >= 1000 else round(tp_price, 2)
                    sl_rounded = round(sl_price, 1) if sl_price >= 1000 else round(sl_price, 2)
                    tp_order = self.client.futures_create_order(  # type: ignore[attr-defined]
                        symbol=symbol,
                        side=exit_side,
                        type=FUTURE_ORDER_TYPE_TAKE_PROFIT_MARKET,
                        stopPrice=tp_rounded,
                        closePosition=True,
                    )
                    sl_order = self.client.futures_create_order(  # type: ignore[attr-defined]
                        symbol=symbol,
                        side=exit_side,
                        type=FUTURE_ORDER_TYPE_STOP_MARKET,
                        stopPrice=sl_rounded,
                        closePosition=True,
                    )
                    tp_id = str(tp_order.get("algoId"))
                    sl_id = str(sl_order.get("algoId"))
                    return BracketOrderResult(tp_order_id=tp_id, sl_order_id=sl_id)
                except Exception as retry_e:
                    self.logger.error(
                        f"[BRACKET RETRY FAILED] Symbol: {symbol}, Side: {side}, "
                        f"TP: {tp_price:.2f}, SL: {sl_price:.2f}, "
                        f"Retry Error: {retry_e}"
                    )
                    return None
            self.logger.error(
                f"[BRACKET FAILED] Symbol: {symbol}, Side: {side}, "
                f"TP: {tp_price:.2f}, SL: {sl_price:.2f}, "
                f"Error: {e}"
            )
            return None

    def open_position_with_bracket(
        self,
        symbol: str,
        signal: str,
        quantity: float,
        tp_frac: float = 0.02,
        sl_frac: float = 0.01
    ) -> BracketResult:
        """Open position with bracket order (from original)."""
        if signal not in [SIGNAL_LONG, SIGNAL_SHORT]:
            return BracketResult(success=False, error="Invalid signal")

        market_order_side = SIDE_BUY if signal == SIGNAL_LONG else SIDE_SELL

        try:
            # 1. Market entry order
            order_result = self._create_market_order(symbol, market_order_side, quantity)
            if order_result is None:
                return BracketResult(success=False, error="Market order failed")

            # 2. Get entry price
            entry_price = order_result.entry_price
            if entry_price is None:
                for attempt in range(5):
                    time.sleep(0.2 * (2 ** attempt))
                    position = self.get_position(symbol)
                    if position and position.entry_price and position.entry_price > 0:
                        entry_price = position.entry_price
                        break
                if entry_price is None:
                    close_qty = quantity if signal == SIGNAL_LONG else -quantity
                    self.close_position(symbol, close_qty)
                    return BracketResult(success=False, error="Fill confirmation timeout")

            # Track entry time for financing calculation
            self.entry_time = datetime.now(timezone.utc)

            if not order_result.order_id:
                return BracketResult(success=False, error="No order_id returned")
            if entry_price is None or entry_price <= 0:
                return BracketResult(success=False, error="Invalid entry_price")

            # 3. Calculate TP/SL prices
            if market_order_side == SIDE_BUY:
                tp_price = round(entry_price * (1 + tp_frac), 2)
                sl_price = round(entry_price * (1 - sl_frac), 2)
            else:
                tp_price = round(entry_price * (1 - tp_frac), 2)
                sl_price = round(entry_price * (1 + sl_frac), 2)

            # 3b. Position verification — guard against race condition where the
            #     entry filled but the position was already closed (e.g. by another
            #     signal or cooldown) before bracket placement.  Binance rejects
            #     closePosition=True bracket orders with APIError -4509 when no
            #     position exists.  In that case the entry succeeded; brackets are
            #     unnecessary.
            current_position = self.get_position(symbol)
            if current_position is None or not current_position.amount:
                self.logger.warning(
                    f"Position already closed after entry fill for {symbol}; "
                    f"skipping bracket placement"
                )
                return BracketResult(
                    success=True,
                    data={
                        "order_id": order_result.order_id,
                        "entry_price": entry_price,
                        "tp_price": tp_price,
                        "sl_price": sl_price,
                        "tp_algo_id": "",
                        "sl_algo_id": "",
                        "commission": order_result.commission,
                        "slippage": order_result.slippage,
                    },
                )

            # 4. Place bracket orders
            bracket_order_result = self._create_bracket_order(
                symbol, quantity, market_order_side, tp_price, sl_price
            )

            # 5. TP/SL failure → close position
            if not bracket_order_result:
                position = self.get_position(symbol)
                if position and position.amount:
                    self.close_position(symbol, position.amount)
                return BracketResult(success=False, error="TP/SL placement failed; position closed")

            # Initialize hybrid sync state for testnet trailing simulation
            self._last_synced_sl_price = sl_price
            self._last_synced_tp_price = tp_price

            return BracketResult(
                success=True,
                data={
                    "order_id": order_result.order_id,
                    "entry_price": entry_price,
                    "tp_price": tp_price,
                    "sl_price": sl_price,
                    "tp_algo_id": bracket_order_result.tp_order_id,
                    "sl_algo_id": bracket_order_result.sl_order_id,
                    # Granular trading costs (from _create_market_order)
                    "commission": order_result.commission,
                    "slippage": order_result.slippage,
                }
            )
        except Exception as e:
            return BracketResult(success=False, error=str(e))

    def open_position(
        self,
        side: str,
        stake_frac: float,
        leverage: int,
        stop_loss_frac: float,
        take_profit_frac: float,
        margin_type: str = "CROSSED",
    ) -> BracketResult:
        """
        Strategy-friendly entry. Computes quantity from equity/stake/leverage,
        quantizes to the symbol step size, sets leverage, and delegates to
        open_position_with_bracket for the market entry + TP/SL bracket.
        """
        symbol = self.symbol
        price = self.get_last_price(symbol)
        if price <= 0:
            self.logger.error(f"Cannot enter: price fetch returned {price}")
            return BracketResult(success=False, error="price fetch failed")

        equity = self.get_cash()
        if equity <= 0:
            self.logger.error(f"Cannot enter: equity={equity}")
            return BracketResult(success=False, error="no equity")

        stake = equity * stake_frac * leverage
        qty = self._quantize_qty(stake / price)
        if qty < MIN_TRADEABLE_QUANTITY:
            self.logger.warning(
                f"Quantized qty {qty:.6f} below minimum {MIN_TRADEABLE_QUANTITY}"
            )
            return BracketResult(success=False, error="qty below minimum")

        # Enforce exchange minimum notional (Binance rejects -4164 otherwise).
        # Bump up to the smallest qty meeting MIN_ORDER_NOTIONAL if the requested
        # size is too small; skip the trade if even that bump is unreasonable.
        if qty * price < MIN_ORDER_NOTIONAL:
            min_qty = self._quantize_qty(MIN_ORDER_NOTIONAL / price)
            step = 10 ** (-TRADEABLE_QUANTITY_PRECISION)
            # Floor-quantization may land just under the minimum; add one step.
            if min_qty * price < MIN_ORDER_NOTIONAL:
                min_qty = self._quantize_qty(min_qty + step)
            # Only accept the bump if it does not exceed 3× the intended qty.
            if min_qty <= qty * 3:
                self.logger.info(
                    f"Order notional {qty*price:.2f} < {MIN_ORDER_NOTIONAL}; "
                    f"bumping qty {qty:.6f} -> {min_qty:.6f}"
                )
                qty = min_qty
            else:
                self.logger.warning(
                    f"Order notional {qty*price:.2f} < {MIN_ORDER_NOTIONAL} and "
                    f"min qty {min_qty:.6f} would exceed 3× intended size; skipping"
                )
                return BracketResult(success=False, error="notional below minimum")

        self.set_leverage(symbol, leverage, margin_type=margin_type)

        signal = SIGNAL_LONG if side == "long" else SIGNAL_SHORT
        return self.open_position_with_bracket(
            symbol=symbol,
            signal=signal,
            quantity=qty,
            tp_frac=take_profit_frac,
            sl_frac=stop_loss_frac,
        )

    def _quantize_qty(self, qty: float) -> float:
        """Floor-quantize quantity to the symbol's step size.

        Rounds the floored result to the precision so float artifacts like
        (0.009405 // 0.001) * 0.001 == 0.009000000000000001 never reach the
        exchange (Binance rejects >step-size decimals with error -1111).
        """
        step = 10 ** (-TRADEABLE_QUANTITY_PRECISION)
        return round((qty // step) * step, TRADEABLE_QUANTITY_PRECISION)

    def _cancel_all_open_orders(self, symbol: str = None, max_retries: int = 3, base_delay: float = 0.5):
        """Cancel both regular and conditional open orders for a symbol."""
        sym = symbol or self.symbol
        errors = []
        for attempt in range(max_retries):
            try:
                regular_orders = self.client.futures_get_open_orders(symbol=sym)  # type: ignore[attr-defined]
                for o in regular_orders:
                    self.client.futures_cancel_order(symbol=sym, orderId=o.get("orderId"))  # type: ignore[attr-defined]
                conditional_orders = self.client.futures_get_open_orders(symbol=sym, conditional=True)  # type: ignore[attr-defined]
                for o in conditional_orders:
                    algo_id = o.get("algoId")
                    if algo_id:
                        self.client.futures_cancel_order(symbol=sym, algoId=algo_id, conditional=True)  # type: ignore[attr-defined]
                return
            except Exception as e:
                errors.append(str(e))
                if attempt < max_retries - 1:
                    time.sleep(base_delay * (2 ** attempt))
        self.logger.warning(f"Cancel all open orders encountered errors: {', '.join(errors)}")

    def cancel_open_orders(self, symbol: str = None, max_retries: int = 3, base_delay: float = 0.5):
        sym = symbol or self.symbol
        last_error = None
        for attempt in range(max_retries):
            try:
                open_orders = self.client.futures_get_open_orders(symbol=sym, conditional=True)
                if not open_orders:
                    return
                for o in open_orders:
                    algo_id = o.get("algoId")
                    if algo_id:
                        self.client.futures_cancel_order(symbol=sym, algoId=algo_id, conditional=True)
                remaining = self.client.futures_get_open_orders(symbol=sym, conditional=True)
                if not remaining:
                    return
                last_error = f"{len(remaining)} order(s) still open after cancel"
                if attempt < max_retries - 1:
                    time.sleep(base_delay * (2 ** attempt))
            except Exception as e:
                last_error = str(e)
                if attempt < max_retries - 1:
                    time.sleep(base_delay * (2 ** attempt))
        self.logger.error(f"Cancel open orders failed after {max_retries} retries: {last_error}")

    def close_position(self, symbol: str = None, position: float = None) -> Optional[ClosePositionResult]:
        """Close position and return fill price with granular cost breakdown."""
        sym = symbol or self.symbol
        if position is None:
            pos = self.get_position(sym)
            position = pos.amount if pos else 0.0
        if not position:
            return None

        try:
            side = SIDE_SELL if position > 0 else SIDE_BUY
            order = self.client.futures_create_order(  # type: ignore[attr-defined]
                symbol=sym,
                side=side,
                type=ORDER_TYPE_MARKET,
                quantity=abs(position),
                reduceOnly=True,
            )
            executed_qty = order.get("executedQty", "0")
            cum_quote = order.get("cumQuote", "0")
            fill_price = None
            # Try cumQuote / executedQty first (with error handling)
            if executed_qty and cum_quote:
                try:
                    eq = float(executed_qty)
                    cq = float(cum_quote)
                    if eq > 0 and cq > 0:
                        fill_price = cq / eq
                except (ValueError, TypeError):
                    pass
            # Fallback: avgPrice (handle "0"/"0.00" like _create_market_order does)
            if fill_price is None:
                avg_price = order.get("avgPrice")
                if avg_price and str(avg_price).strip() not in ("0", "0.0", "0.00", "0.000"):
                    try:
                        fill_price = float(avg_price)
                    except (ValueError, TypeError):
                        pass
            # Final fallback: use current market price
            if fill_price is None or fill_price <= 0:
                try:
                    fill_price = self.get_last_price(sym)
                except Exception:
                    pass

            # ── Granular costs ───────────────────────────────────────
            commissions = order.get("commissions", [])
            commission_total = 0.0
            if isinstance(commissions, list) and commissions:
                for c in commissions:
                    if isinstance(c, dict):
                        val = c.get("commission", "0") or c.get("quoteAdjustment", "0")
                        if val:
                            commission_total += float(val)
                    elif isinstance(c, str):
                        try:
                            commission_total += float(c)
                        except ValueError:
                            pass
            elif isinstance(commissions, dict):
                val = commissions.get("commission", "0") or commissions.get("quoteAdjustment", "0")
                if val:
                    commission_total = float(val)

            # Fallback: if API did not return commissions, calculate from notional
            if commission_total == 0.0 and fill_price and abs(position) > 0:
                notional = fill_price * abs(position)
                commission_total = notional * self.fee

            slippage = 0.0
            if fill_price:
                last_price = self.get_last_price(sym)
                if last_price > 0:
                    slippage = abs(fill_price - last_price) * abs(position)

            bid, ask, mid = self.get_market_snapshot(sym)
            spread = 0.0
            if mid > 0:
                spread = (abs(ask - bid) / mid) * abs(position) / 2.0

            # Financing: proportional to holding duration
            financing = 0.0
            if self.entry_time:
                duration_hours = (datetime.now(timezone.utc) - self.entry_time).total_seconds() / 3600
                intervals = duration_hours / max(self.funding_interval_hours, 1)
                financing = abs(position) * mid * self.funding_rate * intervals if mid > 0 else 0.0

            self.logger.info(
                f"Close position: {sym} qty={abs(position):.4f} fill={fill_price if fill_price else 0:.2f}"
            )
            return ClosePositionResult(
                fill_price=fill_price,
                commission=commission_total,
                slippage=slippage,
                spread=spread,
                financing=financing,
            )
        except Exception as e:
            self.logger.error(f"Close position failed for {sym}: {e}")
            return None

    def scale_in(self, symbol: str, side: str, quantity: float) -> Optional[PositionResult]:
        """
        Add to an existing position with an additional market order (position scaling).

        Returns:
            Updated PositionResult (exchange's weighted-average entry_price) or
            None if the order failed or no position is held.
        """
        sym = symbol or self.symbol
        qty = self._quantize_qty(quantity)
        if qty < MIN_TRADEABLE_QUANTITY:
            self.logger.warning(
                f"Scale-in qty {qty:.6f} below minimum {MIN_TRADEABLE_QUANTITY}"
            )
            return None
        # Enforce minimum notional.
        price = self.get_last_price(sym)
        if price > 0 and qty * price < MIN_ORDER_NOTIONAL:
            min_qty = self._quantize_qty(MIN_ORDER_NOTIONAL / price)
            step = 10 ** (-TRADEABLE_QUANTITY_PRECISION)
            if min_qty * price < MIN_ORDER_NOTIONAL:
                min_qty = self._quantize_qty(min_qty + step)
            if min_qty <= qty * 3:
                self.logger.info(
                    f"Scale-in notional {qty*price:.2f} < {MIN_ORDER_NOTIONAL}; "
                    f"bumping qty {qty:.6f} -> {min_qty:.6f}"
                )
                qty = min_qty
            else:
                self.logger.warning(
                    f"Scale-in notional {qty*price:.2f} < {MIN_ORDER_NOTIONAL} and "
                    f"min qty {min_qty:.6f} would exceed 3× intended size; skipping"
                )
                return None
        result = self._create_market_order(sym, side, qty)
        if result is None:
            self.logger.error(f"Scale-in order failed for {sym}")
            return None
        return self.get_position(sym)

    def close_position_fraction(self, symbol: str = None, fraction: float = None) -> Optional[float]:
        """
        Close a fraction of the open position (partial exit).

        Args:
            fraction: fraction in [0.0, 1.0] of the position to close.
                      fraction >= 1.0 delegates to close_position (full close).

        Returns:
            Fill price, or None if no position / order failed.
        """
        sym = symbol or self.symbol
        if fraction is None:
            return None
        clamped = float(np.clip(fraction, 0.0, 1.0))
        if clamped <= 0.0:
            return None
        if clamped >= 1.0:
            return self.close_position(sym)

        pos = self.get_position(sym)
        if pos is None or not pos.amount:
            return None
        # Filter out stale positions where avgPrice is "0" (no real position)
        if pos.entry_price is not None and float(pos.entry_price) == 0.0:
            self.logger.warning(
                f"Stale position detected for {sym} (entry_price=0); skipping partial close"
            )
            return None
        close_qty = self._quantize_qty(abs(pos.amount) * clamped)
        if close_qty < MIN_TRADEABLE_QUANTITY:
            self.logger.warning(
                f"Partial-close qty {close_qty:.6f} below minimum {MIN_TRADEABLE_QUANTITY}; skipping"
            )
            return None
        side = SIDE_SELL if pos.amount > 0 else SIDE_BUY
        try:
            order = self.client.futures_create_order(  # type: ignore[attr-defined]
                symbol=sym,
                side=side,
                type=ORDER_TYPE_MARKET,
                quantity=close_qty,
                reduceOnly=True,
            )
            executed_qty = order.get("executedQty", "0")
            cum_quote = order.get("cumQuote", "0")
            fill_price = None
            if executed_qty and float(executed_qty) > 0 and cum_quote and float(cum_quote) > 0:
                fill_price = float(cum_quote) / float(executed_qty)
            if fill_price is None:
                avg_price = order.get("avgPrice")
                if avg_price:
                    fill_price = float(avg_price)
            if fill_price is None:
                fill_price = self.get_last_price(sym)
                self.logger.info(f"No fill price from order for {sym}; using get_last_price()={fill_price:.2f}")
            self.logger.info(
                f"Partial close: {sym} qty={close_qty:.4f} ({clamped:.0%}) "
                f"fill={fill_price if fill_price else 0:.2f}"
            )
            return fill_price
        except Exception as e:
            self.logger.error(f"Partial close failed for {sym}: {e}")
            return None

    def replace_bracket_order(
        self,
        symbol: str,
        amount: float,
        side: str,
        tp_frac: float = 0.02,
        sl_frac: float = 0.01,
    ) -> Optional[BracketOrderResult]:
        """
        Cancel existing conditional orders and re-place the TP/SL bracket on an
        (enlarged) position, using the current entry price as the reference.

        Used after a scale-in so the stop/take levels follow the weighted-
        average entry of the scaled position (plan Phase 3).

        Returns:
            New BracketOrderResult, or None if position/entry unavailable or placement failed.
        """
        sym = symbol or self.symbol
        pos = self.get_position(sym)
        if pos is None or not pos.entry_price or pos.entry_price <= 0:
            self.logger.warning(f"Replace bracket: no entry price for {sym}")
            return None

        self.cancel_open_orders(sym)

        entry_price = pos.entry_price
        if side == SIDE_BUY:
            tp_price = round(entry_price * (1 + tp_frac), 2)
            sl_price = round(entry_price * (1 - sl_frac), 2)
        else:
            tp_price = round(entry_price * (1 - tp_frac), 2)
            sl_price = round(entry_price * (1 + sl_frac), 2)

        result = self._create_bracket_order(sym, amount, side, tp_price, sl_price)
        if result:
            # Update hybrid sync state for testnet trailing simulation
            self._last_synced_sl_price = sl_price
            self._last_synced_tp_price = tp_price
        return result

    def update_sl_order(self, symbol: str, new_sl_price: float, threshold: float = 0.005) -> bool:
        """Update the SL order to a new price on the exchange.

        Hybrid approach: only cancels and re-places the SL order if the new
        price differs from the current exchange SL by at least *threshold*
        (default 0.5 %).  This minimises API calls while keeping the exchange
        order meaningfully aligned with the strategy's trailing calculation.

        On testnet, the algoOrder endpoint has known issues with closePosition=True
        for order updates (error -4509). This method simulates the update on testnet
        while keeping the strategy's internal state in sync.

        Args:
            symbol: Trading symbol (defaults to broker's symbol).
            new_sl_price: New stop-loss price.
            threshold: Minimum price change ratio to trigger an update.

        Returns:
            True if the order was updated (or simulated on testnet), False if no
            change was needed or the update failed.
        """
        sym = symbol or self.symbol

        # Quick guard: if new price is not better than current (for long: higher;
        # for short: lower), skip the update entirely.
        try:
            pos = self.get_position(sym)
            if pos is None or not pos.amount:
                return False
            is_long = pos.amount > 0
            if is_long and new_sl_price <= 0:
                return False
            if not is_long and new_sl_price <= 0:
                return False
        except Exception:
            return False

        # On testnet: simulate trailing SL updates to avoid API errors.
        # The algoOrder endpoint on testnet has known issues with closePosition=True
        # for order updates (error -4130 / -4509 / -2021).  Since we already have
        # the position info, just simulate the trailing without querying the exchange.
        if is_testnet_env():
            # Hybrid threshold check
            if self._last_synced_sl_price is not None:
                price_diff = abs(new_sl_price - self._last_synced_sl_price) / self._last_synced_sl_price
                if price_diff >= threshold:
                    # Directional guard
                    if is_long and new_sl_price >= self._last_synced_sl_price:
                        self.logger.info(
                            f"[SL SIMULATED] Symbol: {sym}, "
                            f"Old SL: {self._last_synced_sl_price:.2f}, New SL: {new_sl_price:.2f}, "
                            f"Diff: {price_diff:.4%}, Position: {pos.amount}, "
                            f"(testnet simulation - no API call)"
                        )
                        self._last_synced_sl_price = new_sl_price
                        return True
                    elif not is_long and new_sl_price <= self._last_synced_sl_price:
                        self.logger.info(
                            f"[SL SIMULATED] Symbol: {sym}, "
                            f"Old SL: {self._last_synced_sl_price:.2f}, New SL: {new_sl_price:.2f}, "
                            f"Diff: {price_diff:.4%}, Position: {pos.amount}, "
                            f"(testnet simulation - no API call)"
                        )
                        self._last_synced_sl_price = new_sl_price
                        return True
            return False  # Threshold not met — no API call

        # Fetch current conditional orders
        try:
            open_orders = self.client.futures_get_open_orders(symbol=sym, conditional=True)  # type: ignore[attr-defined]
        except Exception as e:
            self.logger.error(f"update_sl_order: failed to query conditional orders: {e}")
            return False

        if not open_orders:
            # No SL order exists yet (edge case: bracket placement failed or
            # orders haven't propagated).  Create one so the position is
            # protected from the start.
            sl_side = SIDE_BUY if not is_long else SIDE_SELL
            # Round stopPrice to exchange-accepted precision (1 dp for
            # high-value assets like BTC, 2 dp otherwise).
            rounded_price = round(new_sl_price, 1) if new_sl_price >= 1000 else round(new_sl_price, 2)

            # Try with closePosition=True first (preferred — lets Binance
            # calculate the qty from the current position).  On testnet the
            # algo endpoint may reject closePosition with stopPrice, so fall
            # back to explicit qty.
            created = False
            for use_close_pos in (True, False):
                try:
                    kwargs: dict = dict(
                        symbol=sym,
                        side=sl_side,
                        type=FUTURE_ORDER_TYPE_STOP_MARKET,
                        stopPrice=rounded_price,
                    )
                    if use_close_pos:
                        kwargs["closePosition"] = True
                    else:
                        # Explicit qty: use the full position amount.
                        kwargs["quantity"] = abs(pos.amount)
                    self.client.futures_create_order(  # type: ignore[attr-defined]
                        **kwargs
                    )
                    self.logger.info(
                        f"[SL CREATED] Symbol: {sym}, Price: {rounded_price:.2f}, "
                        f"Position: {pos.amount}, ClosePos: {use_close_pos}, "
                        f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                    )
                    created = True
                    break
                except BinanceAPIException as e:
                    if use_close_pos and e.code == -4509:
                        self.logger.debug(
                            f"[SL CREATE closePos=False fallback] Symbol: {sym}, "
                            f"Error: {e}"
                        )
                        continue
                    # Both attempts failed
                    self.logger.error(
                        f"[SL ORDER FAILED TO BE PLACED] Symbol: {sym}, "
                        f"Target SL: {new_sl_price:.6f}, Rounded: {rounded_price:.2f}, "
                        f"Position Amount: {pos.amount}, Is Long: {is_long}, "
                        f"Error: {e}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                    )
                    return False
                except Exception as e:
                    if use_close_pos:
                        self.logger.debug(
                            f"[SL CREATE closePos=False fallback] Symbol: {sym}, "
                            f"Error: {e}"
                        )
                        continue
                    # Both attempts failed
                    self.logger.error(
                        f"[SL ORDER FAILED TO BE PLACED] Symbol: {sym}, "
                        f"Target SL: {new_sl_price:.6f}, Rounded: {rounded_price:.2f}, "
                        f"Position Amount: {pos.amount}, Is Long: {is_long}, "
                        f"Error: {e}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                    )
                    return False
            if created:
                return True

        # Find the current SL order (STOP_MARKET, closePosition)
        sl_order = None
        for o in open_orders:
            if (o.get("type") == "STOP_MARKET"
                    and o.get("closePosition", False)):
                sl_order = o
                break

        if sl_order is None:
            return False

        current_sl = float(sl_order.get("stopPrice", "0"))
        if current_sl <= 0:
            return False

        # Hybrid threshold check
        price_diff = abs(new_sl_price - current_sl) / current_sl
        if price_diff < threshold:
            return False

        # Directional guard: for a long position the SL should only move UP,
        # not down.  For short, only move DOWN.
        if is_long and new_sl_price < current_sl:
            return False
        if not is_long and new_sl_price > current_sl:
            return False

        # Cancel existing SL order
        algo_id = sl_order.get("algoId")
        try:
            self.client.futures_cancel_order(sym, algoId=algo_id, conditional=True)  # type: ignore[attr-defined]
            time.sleep(0.3)  # Let the exchange process the cancel
        except BinanceAPIException as e:
            # Order may already be filled / cancelled – treat as no-op
            if e.code in ("-2011", "-1111"):  # UNKNOWN_ORDER / UNKNOWN
                return False
            self.logger.error(f"update_sl_order: cancel failed: {e}")
            return False
        except Exception as e:
            self.logger.error(f"update_sl_order: cancel failed: {e}")
            return False

        # Place new SL order with fallback for testnet (error -4509)
        sl_side = SIDE_BUY if not is_long else SIDE_SELL
        rounded_sl = round(new_sl_price, 1) if new_sl_price >= 1000 else round(new_sl_price, 2)

        updated = False
        for use_close_pos in (True, False):
            try:
                kwargs: dict = dict(
                    symbol=sym,
                    side=sl_side,
                    type=FUTURE_ORDER_TYPE_STOP_MARKET,
                    stopPrice=rounded_sl,
                )
                if use_close_pos:
                    kwargs["closePosition"] = True
                else:
                    kwargs["quantity"] = abs(pos.amount)
                self.client.futures_create_order(  # type: ignore[attr-defined]
                    **kwargs
                )
                self.logger.info(
                    f"[SL UPDATED] Symbol: {sym}, "
                    f"Old SL: {current_sl:.2f}, New SL: {rounded_sl:.2f}, "
                    f"Diff: {price_diff:.4%}, Position: {pos.amount}, "
                    f"ClosePos: {use_close_pos}, "
                    f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                updated = True
                break
            except BinanceAPIException as e:
                if use_close_pos and e.code == -4509:
                    self.logger.debug(
                        f"[SL UPDATE closePos=False fallback] Symbol: {sym}, "
                        f"Error: {e}"
                    )
                    continue
                self.logger.error(
                    f"[SL ORDER FAILED TO BE PLACED] Symbol: {sym}, "
                    f"Target SL: {new_sl_price:.6f}, Rounded: {rounded_sl:.2f}, "
                    f"Old SL: {current_sl:.2f}, Position: {pos.amount}, "
                    f"Error: {e}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                return False
            except Exception as e:
                if use_close_pos:
                    self.logger.debug(
                        f"[SL UPDATE closePos=False fallback] Symbol: {sym}, "
                        f"Error: {e}"
                    )
                    continue
                self.logger.error(
                    f"[SL ORDER FAILED TO BE PLACED] Symbol: {sym}, "
                    f"Target SL: {new_sl_price:.6f}, Rounded: {rounded_sl:.2f}, "
                    f"Old SL: {current_sl:.2f}, Position: {pos.amount}, "
                    f"Error: {e}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                return False
        if updated:
            return True
        return False

    def update_tp_order(self, symbol: str, new_tp_price: float, threshold: float = 0.005) -> bool:
        """Update the TP order to a new price on the exchange.

        Same hybrid logic as *update_sl_order*.

        On testnet, the algoOrder endpoint has known issues with closePosition=True
        for order updates (error -4509). This method simulates the update on testnet
        while keeping the strategy's internal state in sync.

        Args:
            symbol: Trading symbol (defaults to broker's symbol).
            new_tp_price: New take-profit price.
            threshold: Minimum price change ratio to trigger an update.

        Returns:
            True if the order was updated (or simulated on testnet), False otherwise.
        """
        sym = symbol or self.symbol

        try:
            pos = self.get_position(sym)
            if pos is None or not pos.amount:
                return False
            is_long = pos.amount > 0
            if new_tp_price <= 0:
                return False
        except Exception:
            return False

        # On testnet: simulate trailing TP updates to avoid API errors.
        # The algoOrder endpoint on testnet has known issues with closePosition=True
        # for order updates (error -4130 / -4509 / -2021).  Since we already have
        # the position info, just simulate the trailing without querying the exchange.
        if is_testnet_env():
            # Hybrid threshold check
            if self._last_synced_tp_price is not None:
                price_diff = abs(new_tp_price - self._last_synced_tp_price) / self._last_synced_tp_price
                if price_diff >= threshold:
                    # Directional guard: for long, TP should only move UP.
                    # For short, TP should only move DOWN.
                    if is_long and new_tp_price >= self._last_synced_tp_price:
                        self.logger.info(
                            f"[TP SIMULATED] Symbol: {sym}, "
                            f"Old TP: {self._last_synced_tp_price:.2f}, New TP: {new_tp_price:.2f}, "
                            f"Diff: {price_diff:.4%}, Position: {pos.amount}, "
                            f"(testnet simulation - no API call)"
                        )
                        self._last_synced_tp_price = new_tp_price
                        return True
                    elif not is_long and new_tp_price <= self._last_synced_tp_price:
                        self.logger.info(
                            f"[TP SIMULATED] Symbol: {sym}, "
                            f"Old TP: {self._last_synced_tp_price:.2f}, New TP: {new_tp_price:.2f}, "
                            f"Diff: {price_diff:.4%}, Position: {pos.amount}, "
                            f"(testnet simulation - no API call)"
                        )
                        self._last_synced_tp_price = new_tp_price
                        return True
            return False  # Threshold not met — no API call

        try:
            open_orders = self.client.futures_get_open_orders(symbol=sym, conditional=True)  # type: ignore[attr-defined]
        except Exception as e:
            self.logger.error(f"update_tp_order: failed to query conditional orders: {e}")
            return False

        # No orders found or no matching TP order — likely the algo orders
        # haven't propagated on testnet.  Create one so the position is
        # protected from the start.
        tp_order = None
        if not open_orders or tp_order is None:
            try:
                tp_side = SIDE_SELL if is_long else SIDE_BUY
                rounded_tp = round(new_tp_price, 1) if new_tp_price >= 1000 else round(new_tp_price, 2)

                created = False
                for use_close_pos in (True, False):
                    try:
                        kwargs: dict = dict(
                            symbol=sym,
                            side=tp_side,
                            type=FUTURE_ORDER_TYPE_TAKE_PROFIT_MARKET,
                            stopPrice=rounded_tp,
                        )
                        if use_close_pos:
                            kwargs["closePosition"] = True
                        else:
                            kwargs["quantity"] = abs(pos.amount)
                        self.client.futures_create_order(  # type: ignore[attr-defined]
                            **kwargs
                        )
                        self.logger.info(
                            f"[TP CREATED] Symbol: {sym}, Price: {rounded_tp:.2f}, "
                            f"Position: {pos.amount}, ClosePos: {use_close_pos}, "
                            f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                        )
                        created = True
                        break
                    except BinanceAPIException as e:
                        if use_close_pos and e.code == -4509:
                            self.logger.debug(
                                f"[TP CREATE closePos=False fallback] Symbol: {sym}, "
                                f"Error: {e}"
                            )
                            continue
                        self.logger.error(
                            f"[TP ORDER FAILED TO BE PLACED] Symbol: {sym}, "
                            f"Target TP: {new_tp_price:.6f}, Rounded: {rounded_tp:.2f}, "
                            f"Position Amount: {pos.amount}, Is Long: {is_long}, "
                            f"Error: {e}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                        )
                        return False
                    except Exception as e:
                        if use_close_pos:
                            self.logger.debug(
                                f"[TP CREATE closePos=False fallback] Symbol: {sym}, "
                                f"Error: {e}"
                            )
                            continue
                        self.logger.error(
                            f"[TP ORDER FAILED TO BE PLACED] Symbol: {sym}, "
                            f"Target TP: {new_tp_price:.6f}, Rounded: {rounded_tp:.2f}, "
                            f"Position Amount: {pos.amount}, Is Long: {is_long}, "
                            f"Error: {e}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                        )
                        return False
                if created:
                    return True
            except Exception as e:
                self.logger.error(f"update_tp_order: creation fallback failed: {e}")
                return False

        # Find the current TP order (TAKE_PROFIT_MARKET, closePosition)
        tp_order = None
        for o in open_orders:
            if (o.get("type") == "TAKE_PROFIT_MARKET"
                    and o.get("closePosition", False)):
                tp_order = o
                break

        # tp_order is guaranteed non-None here because the early-return block
        # above already handled the missing-order case.
        current_tp = float(tp_order.get("stopPrice", "0"))
        if current_tp <= 0:
            return False

        price_diff = abs(new_tp_price - current_tp) / current_tp
        if price_diff < threshold:
            return False

        # Directional guard: for long, TP should only move UP.
        # For short, TP should only move DOWN.
        if is_long and new_tp_price < current_tp:
            return False
        if not is_long and new_tp_price > current_tp:
            return False

        algo_id = tp_order.get("algoId")
        try:
            self.client.futures_cancel_order(sym, algoId=algo_id, conditional=True)  # type: ignore[attr-defined]
            time.sleep(0.3)
        except BinanceAPIException as e:
            if e.code in ("-2011", "-1111"):
                return False
            self.logger.error(f"update_tp_order: cancel failed: {e}")
            return False
        except Exception as e:
            self.logger.error(f"update_tp_order: cancel failed: {e}")
            return False

        # Try with closePosition=True first; fall back to explicit qty on testnet.
        tp_side = SIDE_SELL if is_long else SIDE_BUY
        rounded_tp = round(new_tp_price, 1) if new_tp_price >= 1000 else round(new_tp_price, 2)

        updated = False
        for use_close_pos in (True, False):
            try:
                kwargs: dict = dict(
                    symbol=sym,
                    side=tp_side,
                    type=FUTURE_ORDER_TYPE_TAKE_PROFIT_MARKET,
                    stopPrice=rounded_tp,
                )
                if use_close_pos:
                    kwargs["closePosition"] = True
                else:
                    kwargs["quantity"] = abs(pos.amount)
                self.client.futures_create_order(  # type: ignore[attr-defined]
                    **kwargs
                )
                self.logger.info(
                    f"[TP UPDATED] Symbol: {sym}, "
                    f"Old TP: {current_tp:.2f}, New TP: {rounded_tp:.2f}, "
                    f"Diff: {price_diff:.4%}, Position: {pos.amount}, "
                    f"ClosePos: {use_close_pos}, "
                    f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                updated = True
                break
            except BinanceAPIException as e:
                if use_close_pos and e.code == -4509:
                    self.logger.debug(
                        f"[TP UPDATE closePos=False fallback] Symbol: {sym}, "
                        f"Error: {e}"
                    )
                    continue
                self.logger.error(
                    f"[TP ORDER FAILED TO BE PLACED] Symbol: {sym}, "
                    f"Target TP: {new_tp_price:.6f}, Rounded: {rounded_tp:.2f}, "
                    f"Old TP: {current_tp:.2f}, Position: {pos.amount}, "
                    f"Error: {e}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                return False
            except Exception as e:
                if use_close_pos:
                    self.logger.debug(
                        f"[TP UPDATE closePos=False fallback] Symbol: {sym}, "
                        f"Error: {e}"
                    )
                    continue
                self.logger.error(
                    f"[TP ORDER FAILED TO BE PLACED] Symbol: {sym}, "
                    f"Target TP: {new_tp_price:.6f}, Rounded: {rounded_tp:.2f}, "
                    f"Old TP: {current_tp:.2f}, Position: {pos.amount}, "
                    f"Error: {e}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
                return False
        if updated:
            return True

    def _fetch_klines(self, symbol: str, interval: str, limit: int):
        return self.client.futures_klines(symbol=symbol, interval=interval, limit=limit)  # type: ignore[attr-defined]

    def set_leverage(self, symbol: str, leverage: int, margin_type: str = "CROSSED") -> bool:
        sym = symbol or self.symbol
        # Binance requires integer leverage; recommended_leverage may be a float (e.g. 3.33).
        leverage = int(round(leverage)) if leverage is not None else leverage
        try:
            positions = self.client.futures_position_information(symbol=sym)  # type: ignore[attr-defined]
            current_margin = positions[0].get("marginType", "").upper() if positions else ""
            # No open position => cannot read current margin type; a change attempt
            # is a no-op and just logs a misleading -4046 ERROR. Skip it.
            if positions and current_margin != margin_type.upper():
                for _attempt in range(2):
                    try:
                        self.client.futures_change_margin_type(symbol=sym, marginType=margin_type)  # type: ignore[attr-defined]
                        break
                    except Exception as e:
                        if "No need to change margin type" in str(e):
                            break
                        if "-4067" in str(e):
                            self.logger.info(f"Margin type {margin_type} not supported (testnet?), skipping — using default")
                            break  # Accept whatever margin type the exchange defaults to
                        if "-1002" in str(e) or "-1015" in str(e):
                            self.logger.info(f"Margin type change skipped: account not authorized for margin trading")
                            break
                        if "-1007" in str(e) and _attempt == 0:
                            time.sleep(1)
                            continue
                        self.logger.warning(f"Could not set margin type for {sym}: {e}")
                        break
        except Exception as e:
            self.logger.warning(f"Could not read margin type for {sym}: {e}")

        try:
            self.client.futures_change_leverage(symbol=sym, leverage=leverage)  # type: ignore[attr-defined]
        except Exception as e:
            if "4161" in str(e):
                self.logger.warning(f"Leverage reduction not supported with open positions")
            else:
                self.logger.error(f"Set leverage failed for {sym}: {e}")
            return False

        try:
            positions = self.client.futures_position_information(symbol=sym)  # type: ignore[attr-defined]
            if positions:
                confirmed = int(positions[0].get("leverage", 0))
                if confirmed != leverage:
                    self.logger.warning(f"Leverage mismatch: requested={leverage}x confirmed={confirmed}x")
                else:
                    self.logger.info(f"Leverage confirmed: {confirmed}x for {sym}")
        except Exception as e:
            self.logger.warning(f"Could not verify leverage: {e}")
        return True


# ═══════════════════════════════════════════════════════════════════════
# Mock Broker (Simulation) - from simulate.py
# ═══════════════════════════════════════════════════════════════════════

from simulate import MockBroker


# ═══════════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════════

def create_broker(
    mode: str = "simulation",
    **kwargs
) -> BaseBroker:
    """Factory function to create broker instance."""
    if mode == "simulation":
        df = kwargs.get('df')
        if df is None:
            raise ValueError("Simulation mode requires 'df' parameter")
        return MockBroker(
            df=df,
            fee=kwargs.get('fee', FEE),
            slippage=kwargs.get('slippage', SLIPPAGE),
            initial_equity=kwargs.get('initial_equity', INITIAL_EQUITY),
        )
    elif mode == "live":
        return BinanceBroker(
            api_key=kwargs.get('api_key', ''),
            api_secret=kwargs.get('api_secret', ''),
            testnet=kwargs.get('testnet'),  # None → TRADING_ENV default
            symbol=kwargs.get('symbol', SYMBOL),
        )
    else:
        raise ValueError(f"Unknown broker mode: {mode}")