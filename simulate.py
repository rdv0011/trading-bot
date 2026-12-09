"""
Simulation / Backtest engine for Dual-ML Bitcoin Trading Bot.
MockBroker executes trades on validation data with fees, slippage, and realistic constraints.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timezone
from datetime import datetime, timedelta
import json

import config as _config
from config import (
    INITIAL_EQUITY, FEE, SLIPPAGE,
    ABSOLUTE_THRESHOLD,
    STAKE_LONG_FRAC_DEFAULT, STAKE_SHORT_FRAC_DEFAULT,
    STOP_LOSS_FRAC_DEFAULT, TAKE_PROFIT_FRAC_DEFAULT,
    MAX_HOLD_HOURS_DEFAULT, LEVERAGE_DEFAULT,
    ADAPTIVE_THRESHOLD_ENABLED, ADAPTIVE_LOOKBACK, ADAPTIVE_QUANTILE,
    ADAPTIVE_MIN_THRESHOLD, ADAPTIVE_MAX_THRESHOLD,
    TRAILING_STOP_ENABLED, TRAILING_ATR_MULT, TRAILING_BREAKEVEN_MULT,
    GATE_EXTREME_VOL, EXTREME_VOL_RATIO,
    SCALING_ENABLED, MAX_SCALE_COUNT, SCALE_CONFIRM_BARS, SCALE_STAKE_FRAC,
    PARTIAL_EXIT_ENABLED, PARTIAL_EXIT_FRACTION, REVERSAL_FULL_CLOSE_STREAK,
    TRADE_COOLDOWN_ENABLED, TRADE_COOLDOWN_MINUTES,
)
from data import adaptive_threshold, classify_vol_state
from logger import log_trade_entry, log_trade_exit, log_equity, log_info, log_debug, suppress_trade_csv


def _cfg_flag(name: str, default: Any, cfg: Any = None) -> Any:
    """Read a runtime flag from an optional config object (falls back to the
    real/mocked module-level config). Tests pass plain configs lacking the new
    Phase 1-3 flags; module-level defaults keep legacy behavior."""
    src = cfg if cfg is not None else _config
    return getattr(src, name, default)


def _compute_trend_direction(row: pd.Series, slope_lookback: int = 5) -> str:
    """Compute fast trend direction from EMA slope for simulation parity with live.
    
    Uses EMA(20) with slope lookback (default 5 bars). Returns "up", "down", or "neutral".
    Mirrors strategy.py TREND_FILTER logic.
    """
    ema_period = 20
    ema_20 = row.get("ema_20", 0.0)
    ema_100 = row.get("ema_100", 0.0)
    close = row.get("close", 0.0)
    atr14 = row.get("atr14", 0.0)
    
    if ema_20 <= 0 or close <= 0:
        return "neutral"
    
    # Simple trend direction: price vs EMA20
    # For slope, we'd need historical EMA values - use EMA20 vs EMA100 as proxy
    # (EMA20 > EMA100 implies upward slope, EMA20 < EMA100 implies downward)
    ema_slope = ema_20 - ema_100
    slope_mult = 0.1  # TREND_FILTER_SLOPE_MULT default
    
    if close > ema_20 and ema_slope > 0 and abs(ema_slope) >= slope_mult * max(atr14, 1e-8):
        return "up"
    elif close < ema_20 and ema_slope < 0 and abs(ema_slope) >= slope_mult * max(atr14, 1e-8):
        return "down"
    return "neutral"


# ── MockBroker ──────────────────────────────────────────────────────────
class MockBroker:
    """
    Simulated broker for backtesting.
    Executes trades at candle close prices with fee + slippage.
    Tracks equity, position, and trade history.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        fee: float = FEE,
        slippage: float = SLIPPAGE,
        initial_equity: float = INITIAL_EQUITY,
    ):
        self.df = df
        self.fee = fee
        self.slippage = slippage
        self.initial_equity = initial_equity

        # State
        self.equity = initial_equity
        self.position = 0.0        # Base currency qty (positive=long, negative=short)
        self.entry_price = 0.0
        self.entry_time: Optional[datetime] = None
        self.entry_equity = initial_equity

        # Phase 2/3 state (mirrored in live strategy)
        self.trail_extreme = 0.0
        self.scale_count = 0
        self.same_dir_streak = 0
        self.reversal_streak = 0
        self.last_entry_time: Optional[datetime] = None

        # Trade tracking
        self.current_trade: Optional[Dict] = None
        self.trades: List[Dict] = []
        self.equity_curve: List[Dict] = []

        # Current meta-params (from DecisionModel)
        self.current_meta = {
            "stake_long_frac": STAKE_LONG_FRAC_DEFAULT,
            "stake_short_frac": STAKE_SHORT_FRAC_DEFAULT,
            "stop_loss_frac": STOP_LOSS_FRAC_DEFAULT,
            "take_profit_frac": TAKE_PROFIT_FRAC_DEFAULT,
            "max_hold_hours": MAX_HOLD_HOURS_DEFAULT,
            "recommended_leverage": LEVERAGE_DEFAULT,
            "regime": "trend",
        }

    def _get_price_and_market(self, idx: int, side: str) -> Tuple[float, float, float, float]:
        """Get execution price with slippage and market snapshot.

        Returns
        -------
        (exec_price, bid, ask, mid)
        """
        row = self.df.iloc[idx]
        close = float(row['close'])
        high = float(row.get('high', close))
        low = float(row.get('low', close))
        open_ = float(row.get('open', close))
        # Approximate bid/ask/mid from OHLC
        mid = (high + low) / 2.0
        spread_frac = self.slippage  # reuse slippage config as spread proxy
        half_spread = mid * spread_frac / 2.0
        bid = round(mid - half_spread, 4)
        ask = round(mid + half_spread, 4)
        if side == "long":
            exec_price = close * (1 + self.slippage)
        else:
            exec_price = close * (1 - self.slippage)
        return exec_price, bid, ask, mid

    def _calculate_qty(self, price: float, stake_frac: float, leverage: float) -> float:
        """Calculate position size in base currency."""
        stake = self.equity * stake_frac * leverage
        return stake / price

    def _check_exit_conditions(self, idx: int, current_price: float) -> Optional[str]:
        """Check if position should be closed. Returns exit reason or None."""
        if self.position == 0:
            return None

        # Time-based exit with favorable-progress extension
        # Freeze-at-entry max_hold_hours comes from current_meta (not updated during trade)
        # but allow extension if position is profitable with favorable trend
        max_hold_eff = self.current_meta.get("max_hold_hours", MAX_HOLD_HOURS_DEFAULT)
        hours_held = 0.0
        if self.entry_time is not None:
            hours_held = (self.df.index[idx] - self.entry_time).total_seconds() / 3600
            # Favorable-progress/trend-aligned extension
            if self.entry_price > 0:
                if self.position > 0:
                    pnl_pct_local = (current_price - self.entry_price) / self.entry_price
                else:
                    pnl_pct_local = (self.entry_price - current_price) / self.entry_price
                current_regime = self.current_meta.get("regime", "chop")
                # Extend only if profitable AND trend regime (favorable)
                if pnl_pct_local > 0 and current_regime == "trend":
                    # Extend by 50% of base hold, capped at 2x base hold
                    extended_hold = max_hold_eff * 1.5
                    max_allowed = max_hold_eff * 2.0
                    max_hold_eff = min(extended_hold, max_allowed)
            if hours_held >= max_hold_eff:
                return "max_hold"

        # Stop loss / Take profit with time-weighted tightening (restricted)
        # Mirror of strategy._check_exits(): only tighten SL for losing/stagnant positions,
        # not profitable trailing-protected ones
        sl_frac = self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT)
        sl_frac_tightened = sl_frac
        max_hold = self.current_meta.get("max_hold_hours", MAX_HOLD_HOURS_DEFAULT)
        if hours_held > 0 and _cfg_flag("TIME_WEIGHTED_SL_ENABLED", True):
            trigger_pct = float(_cfg_flag("TIME_WEIGHTED_SL_TRIGGER", 0.75))
            if hours_held >= max_hold * trigger_pct:
                # Restrict tightening to losing or stagnant positions only
                if self.entry_price > 0:
                    if self.position > 0:
                        pnl_pct_local = (current_price - self.entry_price) / self.entry_price
                    else:
                        pnl_pct_local = (self.entry_price - current_price) / self.entry_price
                else:
                    pnl_pct_local = 0.0
                # Only tighten if NOT profitable (losing/stagnant)
                # Profitable positions are protected by trailing stop instead
                if pnl_pct_local <= 0:
                    if _cfg_flag("TIME_WEIGHTED_SL_PROGRESSIVE", True):
                        # Progressive: linear from 0% at trigger → 50% at 100% max_hold
                        progress = (hours_held - max_hold * trigger_pct) / (max_hold * (1 - trigger_pct))
                        progress = min(max(progress, 0.0), 1.0)
                        sl_frac_tightened = sl_frac * (1 - 0.5 * progress)  # 100% → 50%
                    else:
                        # Immediate: halve at trigger point
                        sl_frac_tightened = sl_frac * 0.5

        # Stop loss / Take profit (using tightened SL)
        if self.position > 0:  # Long
            sl_price = self.entry_price * (1 - sl_frac_tightened)
            if current_price <= sl_price:
                return "sl"
            tp_price = self.entry_price * (1 + self.current_meta["take_profit_frac"])
            if current_price >= tp_price:
                return "tp"
        else:  # Short
            sl_price = self.entry_price * (1 + sl_frac_tightened)
            if current_price >= sl_price:
                return "sl"
            tp_price = self.entry_price * (1 - self.current_meta["take_profit_frac"])
            if current_price <= tp_price:
                return "tp"

        # Trailing stop (Phase 2): raise SL to breakeven, then trail at ATR multiple
        if _cfg_flag("TRAILING_STOP_ENABLED", True) and self.position != 0:
            cols = self.df.columns
            atr14 = float(self.df.iloc[idx].get("atr14", 0.0)) if "atr14" in cols else 0.0
            if atr14 and atr14 > 0:
                sl_frac = self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT)
                atr_mult = float(_cfg_flag("TRAILING_ATR_MULT", 1.5))
                be_mult = float(_cfg_flag("TRAILING_BREAKEVEN_MULT", 1.0))
                if self.trail_extreme <= 0:
                    self.trail_extreme = self.entry_price
                if self.position > 0:
                    high = self.df.iloc[idx].get("high", current_price) if "high" in cols else current_price
                    self.trail_extreme = max(self.trail_extreme, high)
                    breakeven_price = self.entry_price * (1 + be_mult * sl_frac)
                    if self.trail_extreme >= breakeven_price:
                        base_sl = self.entry_price * (1 - sl_frac)
                        trail_sl = self.trail_extreme - atr_mult * atr14
                        eff_sl = max(base_sl, trail_sl)
                        if current_price <= eff_sl and eff_sl > base_sl:
                            return "trailing_sl"
                else:
                    low = self.df.iloc[idx].get("low", current_price) if "low" in cols else current_price
                    self.trail_extreme = min(self.trail_extreme, low)
                    breakeven_price = self.entry_price * (1 - be_mult * sl_frac)
                    if self.trail_extreme <= breakeven_price:
                        base_sl = self.entry_price * (1 + sl_frac)
                        trail_sl = self.trail_extreme + atr_mult * atr14
                        eff_sl = min(base_sl, trail_sl)
                        if current_price >= eff_sl and eff_sl < base_sl:
                            return "trailing_sl"

        return None

    def update_meta(self, meta_params: Dict) -> None:
        """Update meta-parameters from DecisionModel."""
        # Freeze max_hold_hours at entry/adoption: only update when flat
        # (position == 0) so we don't reset it from current regime during trade
        if self.position == 0:
            self.current_meta.update(meta_params)
        else:
            # In position: update all params except max_hold_hours (frozen at entry)
            meta_params = {k: v for k, v in meta_params.items() if k != "max_hold_hours"}
            self.current_meta.update(meta_params)

    def update_sl_order(self, symbol: str, new_sl_price: float, threshold: float = 0.005) -> bool:
        """Mock: no-op for simulation."""
        return False

    def update_tp_order(self, symbol: str, new_tp_price: float, threshold: float = 0.005) -> bool:
        """Mock: no-op for simulation."""
        return False

    def step(
        self,
        idx: int,
        signal: str,          # "long", "short", "hold"
        meta_params: Dict = None,
    ) -> Dict[str, Any]:
        """
        Execute one simulation step at candle idx.
        Returns dict with step info.
        """
        timestamp = self.df.index[idx]
        close_price = self.df.iloc[idx]['close']

        # Update meta-params if provided
        if meta_params:
            self.update_meta(meta_params)

        # Log equity curve point
        unrealized_pnl = 0.0
        if self.position != 0:
            if self.position > 0:
                unrealized_pnl = (close_price - self.entry_price) * self.position
            else:
                unrealized_pnl = (self.entry_price - close_price) * abs(self.position)

        log_equity(timestamp, self.equity, self.position, unrealized_pnl)

        # Check exit conditions first
        exit_reason = self._check_exit_conditions(idx, close_price)

        # Execute exit if needed
        if exit_reason and self.position != 0:
            self._execute_exit(idx, exit_reason, close_price)

        # Cooldown: block NEW flat-position entries within N minutes of the
        # previous entry (does NOT block exits, scaling, or partial-exits).
        if (
            self.position == 0
            and signal in ("long", "short")
            and _cfg_flag("TRADE_COOLDOWN_ENABLED", True)
            and self.last_entry_time is not None
        ):
            elapsed_min = (timestamp - self.last_entry_time).total_seconds() / 60.0
            if elapsed_min < float(_cfg_flag("TRADE_COOLDOWN_MINUTES", 30)):
                signal = "hold"
                log_debug(f"COOLDOWN {elapsed_min:.1f}min < {_cfg_flag('TRADE_COOLDOWN_MINUTES', 30)}min | skip flat entry")

        # Flat entry
        if signal in ("long", "short") and self.position == 0:
            self._execute_entry(idx, signal, close_price)
            self.same_dir_streak = 0
            self.reversal_streak = 0

        # Same-direction signal while in position -> scaling
        elif (
            signal in ("long", "short")
            and self.position != 0
            and (
                (signal == "long" and self.position > 0)
                or (signal == "short" and self.position < 0)
            )
        ):
            self.same_dir_streak += 1
            self.reversal_streak = 0
            if (
                _cfg_flag("SCALING_ENABLED", True)
                and self.same_dir_streak >= int(_cfg_flag("SCALE_CONFIRM_BARS", 2))
                and self.scale_count < int(_cfg_flag("MAX_SCALE_COUNT", 2))
            ):
                self._scale_in(idx, signal, close_price)
                self.same_dir_streak = 0

        # Opposite-direction signal while in position -> partial exit / full close+flip
        elif signal == "long" and self.position < 0:
            self._handle_reversal(idx, "long", close_price)
        elif signal == "short" and self.position > 0:
            self._handle_reversal(idx, "short", close_price)
        else:
            self.same_dir_streak = 0
            self.reversal_streak = 0

        return {
            "timestamp": timestamp,
            "equity": self.equity,
            "position": self.position,
            "entry_price": self.entry_price if self.position != 0 else 0,
            "unrealized_pnl": unrealized_pnl,
        }

    def _execute_entry(self, idx: int, side: str, close_price: float) -> None:
        """Open a new position."""
        exec_price, bid, ask, mid = self._get_price_and_market(idx, side)
        stake_frac = (
            self.current_meta["stake_long_frac"]
            if side == "long"
            else self.current_meta["stake_short_frac"]
        )
        leverage = self.current_meta["recommended_leverage"]

        qty = self._calculate_qty(exec_price, stake_frac, leverage)

        # Apply fee
        fee_paid = exec_price * qty * self.fee
        self.equity -= fee_paid

        # Slippage cost (already in exec_price, but track separately)
        slippage_paid = abs(exec_price - close_price) * qty

        # Spread cost
        spread_paid = (ask - bid) * qty / 2.0 if side == "long" else (ask - bid) * qty / 2.0

        # Financing (simulated: 0 for now, configurable)
        financing_paid = 0.0

        # Update state
        self.position = qty if side == "long" else -qty
        self.entry_price = exec_price
        self.entry_time = self.df.index[idx]
        self.entry_equity = self.equity

        # state
        self.last_entry_time = self.df.index[idx]
        self.trail_extreme = 0.0
        self.scale_count = 0
        self.same_dir_streak = 0
        self.reversal_streak = 0

        # Create trade record
        self.current_trade = log_trade_entry(
            signal_time=self.df.index[idx],
            order_submit_time=self.df.index[idx],
            exchange_ack_time=self.df.index[idx],
            fill_time=self.df.index[idx],
            symbol="BTCUSDT",
            side=side,
            bid=bid,
            ask=ask,
            mid=mid,
            requested_price=exec_price,
            fill_price=exec_price,
            qty=qty,
            stake_frac=stake_frac,
            leverage=leverage,
            stop_loss=self.current_meta["stop_loss_frac"],
            take_profit=self.current_meta["take_profit_frac"],
            max_hold_hours=self.current_meta["max_hold_hours"],
            regime=self.current_meta["regime"],
            tactical_pred=0.0,
            decision_meta=self.current_meta.copy(),
            equity_before=self.entry_equity,
        )

        log_debug(f"ENTRY {side.upper()} @ {exec_price:.2f} | Qty: {qty:.6f} | Equity: {self.equity:.6f}")

    def _execute_exit(self, idx: int, reason: str, close_price: float) -> None:
        """Close current position."""
        if self.position == 0 or self.current_trade is None:
            return

        side = "long" if self.position > 0 else "short"
        exec_price, bid, ask, mid = self._get_price_and_market(idx, side)
        qty = abs(self.position)

        # Apply fee
        fee_paid = exec_price * qty * self.fee

        # Calculate PnL
        if side == "long":
            gross_pnl = (exec_price - self.entry_price) * qty
        else:
            gross_pnl = (self.entry_price - exec_price) * qty

        net_pnl = gross_pnl - fee_paid
        pnl_pct = net_pnl / self.entry_equity if self.entry_equity > 0 else 0

        self.equity += net_pnl

        # Slippage
        slippage_paid = abs(exec_price - close_price) * qty

        # Spread cost
        spread_paid = (ask - bid) * qty / 2.0

        # Financing (simulated: 0 for now)
        financing_paid = 0.0

        # Effective cost
        effective_cost = spread_paid + slippage_paid + fee_paid + financing_paid

        # Average expected trade profit (from config or heuristic)
        avg_expected_profit = self.entry_equity * self.current_meta.get("take_profit_frac", 0.02)

        # Log exit
        log_trade_exit(
            trade=self.current_trade,
            exit_price=exec_price,
            exit_reason=reason,
            pnl=net_pnl,
            pnl_pct=pnl_pct,
            equity_after=self.equity,
            spread=spread_paid,
            slippage=slippage_paid,
            commission=fee_paid,
            financing=financing_paid,
            avg_expected_trade_profit=avg_expected_profit,
        )

        # Archive trade
        self.trades.append(self.current_trade.copy())
        self.current_trade = None

        # Reset position
        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = None

        # Reset streaks/trail but KEEP last_entry_time (cooldown basis persists)
        self.trail_extreme = 0.0
        self.scale_count = 0
        self.same_dir_streak = 0
        self.reversal_streak = 0

        log_debug(f"EXIT {reason.upper()} @ {exec_price:.2f} | PnL: {net_pnl:.6f} ({pnl_pct:.2%}) | Equity: {self.equity:.6f}")

    def _handle_reversal(self, idx: int, side: str, close_price: float) -> None:
        """Opposite-direction signal while in position.

        Legacy (PARTIAL_EXIT_ENABLED=False): immediate full close + flip.
        Enabled: close PARTIAL_EXIT_FRACTION on first reversal;
        full close + flip on REVERSAL_FULL_CLOSE_STREAK-th consecutive reversal.
        """
        if not _cfg_flag("PARTIAL_EXIT_ENABLED", True):
            # Legacy behavior: close and flip (test_ss37 depends on exact flow)
            self.reversal_streak = 0
            self.same_dir_streak = 0
            self._execute_exit(idx, "reversal", close_price)
            self._execute_entry(idx, side, close_price)
            return

        self.same_dir_streak = 0
        self.reversal_streak += 1
        if self.reversal_streak >= int(_cfg_flag("REVERSAL_FULL_CLOSE_STREAK", 2)):
            # Full close + flip on persistent reversal
            self.reversal_streak = 0
            self._execute_exit(idx, "reversal", close_price)
            if self.position == 0:
                self._execute_entry(idx, side, close_price)
        else:
            self._partial_close(idx, side, close_price)

    def _scale_in(self, idx: int, side: str, close_price: float) -> None:
        """Add SCALE_STAKE_FRAC of original quantity to an open position."""
        if self.position == 0 or self.current_trade is None:
            return

        exec_price, _bid, _ask, _mid = self._get_price_and_market(idx, side)
        base_qty = abs(self.position)
        add_qty = base_qty * float(_cfg_flag("SCALE_STAKE_FRAC", 0.5))
        if add_qty <= 0:
            return

        # Fee on added quantity
        fee_paid = exec_price * add_qty * self.fee
        self.equity -= fee_paid

        # Weighted-average entry price
        old_qty = abs(self.position)
        new_qty = old_qty + add_qty
        if old_qty > 0:
            self.entry_price = (
                self.entry_price * old_qty + exec_price * add_qty
            ) / new_qty

        # Grow position keeping sign
        sign = 1 if self.position > 0 else -1
        self.position = sign * new_qty
        self.current_trade["qty"] = new_qty
        self.scale_count += 1

        log_debug(
            f"SCALE-IN {side.upper()} @ {exec_price:.2f} | +{add_qty:.6f} -> {new_qty:.6f} | entry {self.entry_price:.2f}"
        )

    def _partial_close(self, idx: int, side: str, close_price: float) -> None:
        """Close PARTIAL_EXIT_FAC of open position, keep the rest."""
        if self.position == 0 or self.current_trade is None:
            return

        exec_price, _bid, _ask, _mid = self._get_price_and_market(idx, side)
        fraction = float(_cfg_flag("PARTIAL_EXIT_FRACTION", 0.33))
        fraction = min(max(fraction, 0.0), 0.99)

        qty = abs(self.position)
        close_qty = qty * fraction
        if close_qty <= 0:
            return

        # Fee + PnL on the closed portion
        fee_paid = exec_price * close_qty * self.fee
        if side == "long":
            gross_pnl = (exec_price - self.entry_price) * close_qty
        else:
            gross_pnl = (self.entry_price - exec_price) * close_qty
        net_pnl = gross_pnl - fee_paid
        self.equity += net_pnl

        # Reduce position keeping sign
        sign = 1 if self.position > 0 else -1
        self.position = sign * (qty - close_qty)
        self.current_trade["qty"] = qty - close_qty

        log_debug(
            f"PARTIAL-EXIT {side.upper()} {fraction:.0%} @ {exec_price:.2f} | PnL {net_pnl:.6f} | pos {self.position:.6f}"
        )

    # ── Strategy-friendly entry/exit (for live-loop compatibility) ──

    def open_position(
        self,
        side: str,
        stake_frac: float,
        leverage: int,
        stop_loss_frac: float,
        take_profit_frac: float,
    ) -> "BracketResult":
        """Open a simulated position and return a BracketResult with cost data.

        Mirrors BinanceBroker.open_position so the strategy can call the
        same entry path in both live and simulation modes.
        """
        from dataclasses import dataclass

        @dataclass
        class BracketResult:
            success: bool
            error: str = ""
            data: Dict[str, Any] = field(default_factory=dict)

        @dataclass
        class MarketOrderResult:
            order_id: str
            entry_price: Optional[float]
            commission: float = 0.0
            commission_asset: str = ""
            slippage: float = 0.0

        price = self.df.iloc[-1]['close'] if len(self.df) > 0 else 0.0
        if price <= 0:
            return BracketResult(success=False, error="price fetch failed")

        equity = self.equity
        if equity <= 0:
            return BracketResult(success=False, error="no equity")

        stake = equity * stake_frac * leverage
        qty = stake / price
        qty = round(qty, 3)  # rough quantize

        # Market order simulation
        exec_price, bid, ask, mid = self._get_price_and_market(len(self.df) - 1, side)
        commission = exec_price * qty * self.fee
        slippage = abs(exec_price - price) * qty
        spread_cost = (abs(ask - bid) / mid) * qty / 2.0 if mid > 0 else 0.0
        financing = 0.0

        self.position = qty if side == "long" else -qty
        self.entry_price = exec_price
        self.entry_time = self.df.index[-1] if len(self.df) > 0 else datetime.now(timezone.utc)
        self.entry_equity = equity

        return BracketResult(
            success=True,
            data={
                "order_id": "sim",
                "entry_price": exec_price,
                "commission": commission,
                "slippage": slippage,
            },
        )

    def close_position(self, symbol: str = None, position: float = None) -> "ClosePositionResult":
        """Close a simulated position and return granular cost breakdown.

        Mirrors BinanceBroker.close_position so the strategy can call the
        same exit path in both live and simulation modes.
        """
        from dataclasses import dataclass

        @dataclass
        class ClosePositionResult:
            fill_price: Optional[float]
            commission: float = 0.0
            slippage: float = 0.0
            spread: float = 0.0
            financing: float = 0.0

        if position is None:
            position = self.position
        if not position:
            return ClosePositionResult(fill_price=None)

        side = "long" if position > 0 else "short"
        idx = len(self.df) - 1
        exec_price, bid, ask, mid = self._get_price_and_market(idx, side)
        qty = abs(position)

        commission = exec_price * qty * self.fee
        slippage = abs(exec_price - float(self.df.iloc[idx]['close'])) * qty if idx >= 0 else 0.0
        spread_cost = (abs(ask - bid) / mid) * qty / 2.0 if mid > 0 else 0.0

        # Financing
        financing = 0.0
        if self.entry_time:
            duration_hours = (datetime.now(timezone.utc) - self.entry_time).total_seconds() / 3600
            intervals = duration_hours / 8  # 8-hour funding intervals
            financing = qty * mid * 0.0 * intervals if mid > 0 else 0.0  # funding_rate=0 in sim

        # PnL
        if side == "long":
            gross_pnl = (exec_price - self.entry_price) * qty
        else:
            gross_pnl = (self.entry_price - exec_price) * qty
        net_pnl = gross_pnl - commission
        self.equity += net_pnl

        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = None

        return ClosePositionResult(
            fill_price=exec_price,
            commission=commission,
            slippage=slippage,
            spread=spread_cost,
            financing=financing,
        )

    def close_all(self, idx: int = -1) -> None:
        """Force close any open position at end of simulation."""
        if self.position != 0:
            if idx == -1:
                idx = len(self.df) - 1
            self._execute_exit(idx, "end_of_data", self.df.iloc[idx]['close'])

    def get_trades_df(self) -> pd.DataFrame:
        """Return trades as DataFrame."""
        if not self.trades:
            return pd.DataFrame(columns=[
                "timestamp", "symbol", "side", "entry_price", "exit_price",
                "qty", "pnl", "pnl_pct", "exit_reason", "regime"
            ])
        return pd.DataFrame(self.trades)

    def get_equity_curve_df(self) -> pd.DataFrame:
        """Return equity curve as DataFrame."""
        if not self.equity_curve:
            return pd.DataFrame(columns=["timestamp", "equity", "position", "unrealized_pnl"])
        return pd.DataFrame(self.equity_curve)

    def get_metrics(self) -> Dict[str, float]:
        """Calculate performance metrics."""
        if not self.trades:
            return {
                "total_return": 0.0,
                "total_return_pct": 0.0,
                "sharpe": 0.0,
                "max_drawdown": 0.0,
                "max_drawdown_pct": 0.0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "num_trades": 0,
                "avg_trade_pnl": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
            }

        trades_df = self.get_trades_df()
        equity_df = self.get_equity_curve_df()

        # Total return
        total_return = self.equity - self.initial_equity
        total_return_pct = total_return / self.initial_equity

        # Sharpe (assuming daily returns from equity curve)
        if len(equity_df) > 1:
            equity_df = equity_df.set_index('timestamp')
            daily_returns = equity_df['equity'].resample('D').last().pct_change().dropna()
            if len(daily_returns) > 1 and daily_returns.std() > 0:
                sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(365)
            else:
                sharpe = 0.0
        else:
            sharpe = 0.0

        # Max drawdown
        equity_series = equity_df['equity'] if len(equity_df) > 0 else pd.Series([self.initial_equity])
        running_max = equity_series.expanding().max()
        drawdown = (equity_series - running_max) / running_max
        max_dd = drawdown.min()
        max_dd_pct = abs(max_dd)

        # Win rate
        wins = trades_df[trades_df['pnl'] > 0]
        losses = trades_df[trades_df['pnl'] <= 0]
        win_rate = len(wins) / len(trades_df) if len(trades_df) > 0 else 0.0

        # Profit factor
        gross_profit = wins['pnl'].sum() if len(wins) > 0 else 0.0
        gross_loss = abs(losses['pnl'].sum()) if len(losses) > 0 else 1.0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0.0

        return {
            "total_return": round(total_return, 6),
            "total_return_pct": round(total_return_pct, 6),
            "sharpe": round(sharpe, 4),
            "max_drawdown": round(max_dd, 6),
            "max_drawdown_pct": round(max_dd_pct, 6),
            "win_rate": round(win_rate, 4),
            "profit_factor": round(profit_factor, 4),
            "num_trades": len(trades_df),
            "avg_trade_pnl": round(trades_df['pnl'].mean(), 6),
            "avg_win": round(wins['pnl'].mean(), 6) if len(wins) > 0 else 0.0,
            "avg_loss": round(losses['pnl'].mean(), 6) if len(losses) > 0 else 0.0,
        }


# ── Run Simulation ──────────────────────────────────────────────────────
@suppress_trade_csv
def run_simulation(
    df_val: pd.DataFrame,
    tactical_preds: pd.Series,
    config: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, float], pd.DataFrame]:
    """
    Run full simulation on validation data.

    Args:
        df_val: Validation DataFrame with features + prices
        tactical_preds: Tactical ML predictions (aligned with df_val)
        config: Optional config object for thresholds

    Returns:
        (trades_df, metrics_dict, equity_curve_df)
    """
    log_info("=" * 60)
    log_info("Starting simulation on validation data")
    log_info(f"  Period: {df_val.index[0]} to {df_val.index[-1]}")
    log_info(f"  Candles: {len(df_val)}")
    log_info("=" * 60)

    # Align predictions with validation data
    # tactical_preds may have NaN for warmup period
    min_len = min(len(df_val), len(tactical_preds))

    # Generate decision-model-derived meta-params per row (no strategic model)
    aligned_meta_params = []
    for _, row in df_val.iterrows():
        vol_12 = row.get("vol_12", 0.0)
        vol_48 = row.get("vol_48", 0.0)
        vol_ratio = vol_12 / max(vol_48, 1e-8)
        abs_vol_ratio = float(row.get("abs_vol_ratio", 1.0) or 1.0)

        if vol_ratio < 1.0:
            regime = "trend"
        elif vol_ratio < 1.6:
            regime = "high_vol"
        else:
            regime = "chop"

        base = {
            "recommended_leverage": {"trend": 5.0, "high_vol": 2.0, "chop": 1.0}[regime],
            "max_exposure_frac": 0.4 if vol_ratio > 1.6 else (0.7 if vol_ratio > 1.0 else 1.0),
            "stake_long_frac": {k: v*vol_scale for k, v in base.items()},
            "stake_short_frac": {k: v*vol_scale for k, v in base.items()},
            "stop_loss_frac": max(base["sl"], min(1.5 * (float(row.get("atr14", 0.0) or 0.0) / max(float(row.get("close", 1.0) or 1e-8, 0.0)), 0.0)), 0.05),
            "take_profit_frac": base["sl"] * 2.0,
            "max_hold_hours": base["hold"],
            "regime": regime,
        }
        # Compute vol_scale from adaptive threshold
        thr = threshold
        if adaptive_enabled and not np.isnan(pred):
            pred_history.append(float(pred))
            if len(pred_history) > lookback:
                pred_history = pred_history[-lookback:]
            thr = adaptive_threshold(
                pd.Series(pred_history),
                lookback=lookback,
                quantile=quantile,
                min_threshold=min_thr,
                max_threshold=max_thr,
                fallback=threshold,
            )
        # Use current prediction for adaptive threshold
        if np.isnan(pred):
            signal = "hold"
        elif pred > thr:
            signal = "long"
        elif pred < -thr:
            signal = "short"
        else:
            signal = "hold"

        # Regime gate: skip entries in choppy markets (only trend/high_vol)
        row_regime = df_val.iloc[i].get("regime", "trend")
        if signal in ("long", "short") and row_regime == "chop":
            signal = "hold"

        # Phase 2: extreme-volatility gate (entry only)
        if signal in ("long", "short") and gate_extreme_vol:
            row = df_val.iloc[i]
            vol_12 = row.get("vol_12", 0.0)
            vol_48 = row.get("vol_48", 0.0)
            vol_ratio = vol_12 / max(vol_48, 1e-8)
            if classify_vol_state(vol_ratio, extreme_vol_ratio) == "extreme":
                signal = "hold"

        # Build meta record for this row
        meta_record = {
            "recommended_leverage": base["recommended_leverage"],
            "max_exposure_frac": max_exposure,
            "stake_long_frac": base["stake_long"] * vol_scale,
            "stake_short_frac": base["stake_short"] * vol_scale,
            "stop_loss_frac": sl_frac,
            "take_profit_frac": tp_frac,
            "max_hold_hours": base["hold"],
            "regime": regime,
        }

        aligned_meta_params.append(meta_record)

    # Initialize broker
    broker = MockBroker(
        df=df_val,
        fee=FEE,
        slippage=SLIPPAGE,
        initial_equity=INITIAL_EQUITY,
    )

    # Get threshold (static fallback used when adaptive disabled / insufficient data)
    threshold = getattr(config, 'ABSOLUTE_THRESHOLD', ABSOLUTE_THRESHOLD) if config else ABSOLUTE_THRESHOLD

    # Run simulation
    for i in range(len(df_val)):
        # Get tactical prediction
        pred = tactical_preds.iloc[i] if i < len(tactical_preds) else 0.0

        # Phase 2: adaptive threshold from rolling |pred| history (excl. warmup NaNs)
        thr = threshold
        if adaptive_enabled and not np.isnan(pred):
            pred_history.append(float(pred))
            if len(pred_history) > lookback:
                pred_history = pred_history[-lookback:]
            thr = adaptive_threshold(
                pd.Series(pred_history),
                lookback=lookback,
                quantile=quantile,
                min_threshold=min_thr,
                max_threshold=max_thr,
                fallback=threshold,
            )

        # Convert prediction to signal with trend filter (Fix #1: trend check before threshold)
        row = df_val.iloc[i]
        trend_direction = _compute_trend_direction(row)
        
        if np.isnan(pred):
            signal = "hold"
        elif trend_direction == "up" and pred <= 0:
            signal = "hold"  # Block shorts in uptrend
        elif trend_direction == "down" and pred >= 0:
            signal = "hold"  # Block longs in downtrend
        elif pred > thr:
            signal = "long"
        elif pred < -thr:
            signal = "short"
        else:
            signal = "hold"

        # Regime gate: skip entries in choppy markets (only trend/high_vol)
        row_regime = row.get("regime", "trend")
        if signal in ("long", "short") and row_regime == "chop":
            signal = "hold"

        # Phase 2: extreme-volatility gate (entry only)
        if signal in ("long", "short") and gate_extreme_vol:
            row = df_val.iloc[i]
            vol_12 = row.get("vol_12", 0.0)
            vol_48 = row.get("vol_48", 0.0)
            vol_ratio = vol_12 / max(vol_48, 1e-8)
            if classify_vol_state(vol_ratio, extreme_vol_ratio) == "extreme":
                signal = "hold"

        # Update current trade's tactical_pred if entering
        if broker.current_trade is not None and 'tactical_pred' in broker.current_trade:
            broker.current_trade['tactical_pred'] = round(float(pred), 6)

        # Step broker
        broker.step(i, signal, aligned_meta_params[i])

    # Close any open position at end
    broker.close_all()

    # Get results
    trades_df = broker.get_trades_df()
    equity_curve_df = broker.get_equity_curve_df()
    metrics = broker.get_metrics()

    # Log summary
    log_info("=" * 60)
    log_info("SIMULATION COMPLETE")
    log_info(f"  Trades:     {metrics['num_trades']}")
    log_info(f"  Return:     {metrics['total_return_pct']:.2%}")
    log_info(f"  Sharpe:     {metrics['sharpe']:.2f}")
    log_info(f"  Max DD:     {metrics['max_drawdown_pct']:.2%}")
    log_info(f"  Win Rate:   {metrics['win_rate']:.1%}")
    log_info(f"  Profit Fac: {metrics['profit_factor']:.2f}")
    log_info(f"  Final Eq:   {broker.equity:.6f}")
    log_info("=" * 60)

    return trades_df, metrics, equity_curve_df


# ── Quick Simulation (for testing) ─────────────────────────────────────
@suppress_trade_csv
def quick_simulate(
    df_val: pd.DataFrame,
    predictions: pd.Series,
    threshold: float = ABSOLUTE_THRESHOLD,
) -> Dict[str, float]:
    """
    Quick simulation with fixed params (no strategic ML).
    Useful for testing tactical model alone.
    """
    broker = MockBroker(df=df_val)
    broker.current_meta = {
        "stake_long_frac": STAKE_LONG_FRAC_DEFAULT,
        "stake_short_frac": STAKE_SHORT_FRAC_DEFAULT,
        "stop_loss_frac": STOP_LOSS_FRAC_DEFAULT,
        "take_profit_frac": TAKE_PROFIT_FRAC_DEFAULT,
        "max_hold_hours": MAX_HOLD_HOURS_DEFAULT,
        "recommended_leverage": LEVERAGE_DEFAULT,
        "regime": "trend",
    }

    # Phase 2: adaptive threshold state
    pred_history: List[float] = []

    for i in range(len(df_val)):
        pred = predictions.iloc[i] if i < len(predictions) else 0.0

        # Phase 2: adaptive threshold from rolling |pred| history (excl. warmup NaNs)
        thr = threshold
        if _cfg_flag("ADAPTIVE_THRESHOLD_ENABLED", True) and not np.isnan(pred):
            pred_history.append(float(pred))
            if len(pred_history) > _cfg_flag("ADAPTIVE_LOOKBACK", 200):
                pred_history = pred_history[-_cfg_flag("ADAPTIVE_LOOKBACK", 200):]
            thr = adaptive_threshold(
                pd.Series(pred_history),
                lookback=_cfg_flag("ADAPTIVE_LOOKBACK", 200),
                quantile=_cfg_flag("ADAPTIVE_QUANTILE", 0.95),
                min_threshold=_cfg_flag("ADAPTIVE_MIN_THRESHOLD", 0.002),
                max_threshold=_cfg_flag("ADAPTIVE_MAX_THRESHOLD", 0.02),
                fallback=threshold,
            )

        # Convert prediction to signal with trend filter (Fix #1)
        row = df_val.iloc[i]
        trend_direction = _compute_trend_direction(row)
        
        if np.isnan(pred):
            signal = "hold"
        elif trend_direction == "up" and pred <= 0:
            signal = "hold"  # Block shorts in uptrend
        elif trend_direction == "down" and pred >= 0:
            signal = "hold"  # Block longs in downtrend
        elif pred > thr:
            signal = "long"
        elif pred < -thr:
            signal = "short"
        else:
            signal = "hold"

        # Regime gate: skip entries in choppy markets (only trend/high_vol)
        row_regime = row.get("regime", "trend")
        if signal in ("long", "short") and row_regime == "chop":
            signal = "hold"

        # Phase 2: extreme-volatility gate (entry only)
        if signal in ("long", "short") and _cfg_flag("GATE_EXTREME_VOL", True):
            row = df_val.iloc[i]
            vol_12 = row.get("vol_12", 0.0)
            vol_48 = row.get("vol_48", 0.0)
            vol_ratio = vol_12 / max(vol_48, 1e-8)
            if classify_vol_state(vol_ratio, _cfg_flag("EXTREME_VOL_RATIO", 1.8)) == "extreme":
                signal = "hold"

        broker.step(i, signal)

    broker.close_all()
    return broker.get_metrics()