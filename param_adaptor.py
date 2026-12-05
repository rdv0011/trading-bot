"""
Dynamic Parameter Adaptation Framework
=====================================

Adapts key strategy parameters based on observed market conditions and
model behavior, with hard safety bounds to prevent runaway behavior.

Adapted parameters:
  1. ABSOLUTE_THRESHOLD_SHORT        → based on prediction magnitude distribution
  2. Vanish threshold params         → base_threshold, alpha, base_atr (based on ATR volatility)
  3. RSI bounds (long/short min/max) → based on RSI volatility
  4. Drift detection thresholds      → based on prediction compression / win rate / PSI
  5. Trend filter params             → slope_lookback, slope_multiplier (based on EMA slope volatility)

Each adapter is independent (single responsibility), reads-only from shared
rolling histories, and writes back adapted parameter values to the strategy
instance. Hard clamp bounds prevent runaway. All changes are logged.
"""

from __future__ import annotations

from collections import deque
from config import _cfg_flag
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

import logging
import numpy as np

import numpy as np

log = logging.getLogger("param_adaptor")


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _mean_std(vals: List[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.array(vals, dtype=float)
    return float(arr.mean()), float(arr.std())


# ─────────────────────────────────────────────────────────────────────────────
# Configuration dataclasses (safe bounds)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ShortThresholdConfig:
    """Adaptation bounds for ABSOLUTE_THRESHOLD_SHORT."""
    current: float = 0.0005
    min_val: float = 0.0001
    max_val: float = 0.005
    min_pred_mean: float = 0.0005   # if mean |pred| below this → raise threshold
    max_pred_mean: float = 0.0015   # if mean |pred| above this → lower threshold
    pred_std_multiplier: float = 2.0  # threshold = mean |pred| * multiplier


@dataclass
class VanishThresholdConfig:
    """Adaptation bounds for liquidity vanish threshold params."""
    base_threshold: float = 50.0
    base_threshold_min: float = 20.0
    base_threshold_max: float = 100.0
    alpha: float = 0.3
    alpha_min: float = 0.1
    alpha_max: float = 0.5
    base_atr: float = 350.0
    base_atr_min: float = 100.0
    base_atr_max: float = 600.0
    clamp_min: float = 20.0
    clamp_max: float = 75.0
    high_vol_threshold: float = 2.0   # ATR std > 2× median → more tolerant
    low_vol_threshold: float = 0.5    # ATR std < 0.5× median → more sensitive


@dataclass
class RSIBoundsConfig:
    """Adaptation bounds for RSI confirmation params."""
    rsi_min_long: float = 40.0
    rsi_max_long: float = 70.0
    rsi_min_short: float = 30.0
    rsi_max_short: float = 60.0
    rsi_min_long_lo: float = 20.0
    rsi_min_long_hi: float = 50.0
    rsi_max_long_lo: float = 60.0
    rsi_max_long_hi: float = 90.0
    rsi_min_short_lo: float = 10.0
    rsi_min_short_hi: float = 40.0
    rsi_max_short_lo: float = 50.0
    rsi_max_short_hi: float = 80.0
    high_vol_threshold: float = 15.0   # RSI std > 15 → tighten bounds
    low_vol_threshold: float = 5.0     # RSI std < 5 → relax bounds


@dataclass
class DriftThresholdConfig:
    """Adaptation bounds for drift detection params."""
    psi_threshold: float = 0.25
    psi_min: float = 0.15
    psi_max: float = 0.40
    pred_mag_min: float = 0.010
    pred_mag_min_min: float = 0.005
    pred_mag_min_max: float = 0.020
    perf_decay_win_rate: float = 0.30
    perf_decay_min: float = 0.20
    perf_decay_max: float = 0.45


@dataclass
class TrendFilterConfig:
    """Adaptation bounds for trend filter params."""
    slope_lookback: int = 50
    slope_lookback_min: int = 20
    slope_lookback_max: int = 100
    slope_multiplier: float = 0.5  # threshold = multiplier × ATR
    slope_multiplier_min: float = 0.2
    slope_multiplier_max: float = 1.0
    high_vol_threshold: float = 2.0   # slope std > 2× median → wider lookback
    low_vol_threshold: float = 0.5    # slope std < 0.5× median → narrower lookback


# ─────────────────────────────────────────────────────────────────────────────
# Rolling history trackers
# ─────────────────────────────────────────────────────────────────────────────

class RollingTracker:
    """Keeps fixed-size rolling histories of market metrics used by adapters."""

    def __init__(self, maxlen: int = 200) -> None:
        self.atr_values: Deque[float] = deque(maxlen=maxlen)
        self.ema_slope_values: Deque[float] = deque(maxlen=maxlen)
        self.rsi_values: Deque[float] = deque(maxlen=maxlen)
        self.pred_values: Deque[float] = deque(maxlen=maxlen)
        self.vol_ratio_values: Deque[float] = deque(maxlen=maxlen)
        self.trade_pnl_values: Deque[float] = deque(maxlen=maxlen)
        self.psi_values: Deque[float] = deque(maxlen=maxlen)

    def add_atr(self, value: float) -> None:
        self.atr_values.append(float(value))

    def add_ema_slope(self, value: float) -> None:
        self.ema_slope_values.append(float(value))

    def add_rsi(self, value: float) -> None:
        self.rsi_values.append(float(value))

    def add_pred(self, value: float) -> None:
        self.pred_values.append(float(value))

    def add_vol_ratio(self, value: float) -> None:
        self.vol_ratio_values.append(float(value))

    def add_trade_pnl(self, value: float) -> None:
        self.trade_pnl_values.append(float(value))

    def add_psi(self, value: float) -> None:
        self.psi_values.append(float(value))


# ─────────────────────────────────────────────────────────────────────────────
# Parameter Adaptor
# ─────────────────────────────────────────────────────────────────────────────

class ParameterAdaptor:
    """
    Orchestrates dynamic adaptation of all tunable parameters.

    Adapters are invoked once per live iteration. Each adapter:
      1. Reads relevant rolling histories (read-only)
      2. Computes target parameter values based on market conditions
      3. Applies gradual adjustment (max 10% per call)
      4. Clamps to safe bounds
      5. Logs changes

    The adapted values are stored on the strategy instance and consumed
    by the entry gating / liquidity gate / trend filter / drift detector.
    """

    # Minimum number of data points before any adapter can act
    MIN_SAMPLES = 50

    def __init__(self, strategy: Any) -> None:
        self.strategy = strategy
        self.cfg = strategy.config

        # Adaptation tracking
        self._last_adapt_iter: int = 0
        self._adapt_interval: int = 10   # adapt at most every N iterations
        self._adapt_count: int = 0

        # Rolling trackers
        self.tracker = RollingTracker(maxlen=200)

        # Short‑threshold adaptation state
        self._short_adapt_streak: int = 0

        # Config objects (mutable, updated by adapters)
        self.short_thr_cfg = ShortThresholdConfig(
            current=float(_cfg_flag("ABSOLUTE_THRESHOLD_SHORT", 0.0005, self.cfg))
        )
        self.vanish_cfg = VanishThresholdConfig(
            base_threshold=50.0,
            alpha=0.3,
            base_atr=350.0,
        )
        self.rsi_cfg = RSIBoundsConfig()
        self.drift_cfg = DriftThresholdConfig()
        self.trend_cfg = TrendFilterConfig()

    # ── entry point ────────────────────────────────────────────────────────

    def adapt(self, iteration: int, last_row: Any, pred: float,
              atr14: float, ema_slope: float, rsi_last: Optional[float],
              ema_period: int) -> None:
        """
        Run all adapters.  Call once per live iteration after drift detection
        but before entry gating so adapted values apply to the current decision.
        """
        # Throttle adaptation to avoid oscillation
        if iteration - self._last_adapt_iter < self._adapt_interval:
            return

        # Need enough samples for statistical decisions
        if len(self.tracker.pred_values) < self.MIN_SAMPLES:
            return

        # Push latest metrics into trackers
        if atr14 is not None:
            self.tracker.add_atr(atr14)
        if ema_slope is not None:
            self.tracker.add_ema_slope(ema_slope)
        if rsi_last is not None and not np.isnan(rsi_last):
            self.tracker.add_rsi(rsi_last)
        if pred is not None and not np.isnan(pred):
            self.tracker.add_pred(pred)

        vol_ratio = float(last_row.get("vol_12", 1.0) / max(float(last_row.get("vol_48", 1.0)), 1e-8))
        self.tracker.add_vol_ratio(vol_ratio)

        # Run adapters
        self._adapt_short_threshold()
        self._adapt_vanish_threshold()
        self._adapt_rsi_bounds()
        self._adapt_drift_thresholds()
        self._adapt_trend_filter()

        # Store adapted values back onto strategy for consumption by entry logic
        self._write_back_to_strategy()

        self._last_adapt_iter = iteration
        self._adapt_count += 1

    def _write_back_to_strategy(self) -> None:
        """Persist adapted parameter values onto the strategy instance."""
        s = self.strategy

        # 1. Short threshold (consumed in _live_iteration via _cfg_flag fallback)
        s._adapted_short_threshold = self.short_thr_cfg.current

        # 2. Vanish threshold params (consumed by _liquidity_entry_gate)
        s._adapted_vanish_base_threshold = self.vanish_cfg.base_threshold
        s._adapted_vanish_alpha = self.vanish_cfg.alpha
        s._adapted_vanish_base_atr = self.vanish_cfg.base_atr
        s._adapted_vanish_clamp_min = self.vanish_cfg.clamp_min
        s._adapted_vanish_clamp_max = self.vanish_cfg.clamp_max

        # 3. RSI bounds (consumed by _phase3_15m_confirm)
        s._adapted_rsi_min_long = self.rsi_cfg.rsi_min_long
        s._adapted_rsi_max_long = self.rsi_cfg.rsi_max_long
        s._adapted_rsi_min_short = self.rsi_cfg.rsi_min_short
        s._adapted_rsi_max_short = self.rsi_cfg.rsi_max_short

        # 4. Drift thresholds (consumed by DriftDetector.check_drift)
        s._adapted_drift_psi_threshold = self.drift_cfg.psi_threshold
        s._adapted_drift_pred_mag_min = self.drift_cfg.pred_mag_min
        s._adapted_drift_perf_decay_win_rate = self.drift_cfg.perf_decay_win_rate

        # 5. Trend filter params (consumed by trend filter logic)
        s._adapted_trend_slope_lookback = self.trend_cfg.slope_lookback
        s._adapted_trend_slope_multiplier = self.trend_cfg.slope_multiplier

    # ── 1. Short threshold adapter ────────────────────────────────────────

    def _adapt_short_threshold(self) -> None:
        """
        Adjust ABSOLUTE_THRESHOLD_SHORT based on prediction magnitude distribution.
        If predictions consistently exceed current threshold → lower threshold.
        If predictions consistently below → raise threshold (to reduce noise).
        """
        cfg = self.short_thr_cfg
        preds = np.array(list(self.tracker.pred_values)[-100:], dtype=float)
        if len(preds) < 20:
            return

        mean_abs = float(np.mean(np.abs(preds)))
        std_abs = float(np.std(np.abs(preds)))

        # Only adapt the short threshold when the model gives a strong overall signal.
        # If the mean absolute prediction is below the long‑side threshold we do not
        # relax the short side – this prevents short entries on weak / sideways signals.
        try:
            thr = float(self.strategy._current_threshold())
        except (AttributeError, Exception):
            thr = float(self.strategy.threshold) if hasattr(self.strategy, "threshold") else 0.0
        if thr <= 0.0:
            return

        if mean_abs < thr:
            self._short_adapt_streak = 0
            return

        # Track consecutive cycles where mean_abs exceeds max_pred_mean.
        if mean_abs > cfg.max_pred_mean:
            self._short_adapt_streak += 1
        else:
            self._short_adapt_streak = 0

        # Require 3 consecutive cycles before adjusting the short threshold
        # – this smooths out noisy flicker around the boundary.
        if self._short_adapt_streak < 3:
            return

        target = None
        if mean_abs > cfg.max_pred_mean and std_abs > 0:
            # Predictions are strong → lower threshold to capture more signals
            # Use a more conservative reduction factor (30 % instead of 50 %).
            target = mean_abs * 0.3  # threshold at 30 % of mean magnitude
        elif mean_abs < cfg.min_pred_mean:
            # Predictions are weak → raise threshold to avoid noise
            target = mean_abs * 2.0  # threshold at 2× mean magnitude

        if target is None:
            return

        # Gradual adjustment: max 10% per call toward target
        current = cfg.current
        step = (target - current) * 0.10
        new_val = _clamp(current + step, cfg.min_val, cfg.max_val)

        # Safety floor: short threshold must stay at least 10 % of the long‑side adaptive threshold.
        min_allowed = thr * 0.10
        if new_val < min_allowed:
            new_val = min_allowed

        if abs(new_val - current) > 1e-7:
            log.info(
                f"[PARAM_ADAPT] ABSOLUTE_THRESHOLD_SHORT: {current:.6f} → {new_val:.6f} "
                f"(mean|pred|={mean_abs:.6f} std={std_abs:.6f})"
            )
            cfg.current = new_val

    # ── 2. Vanish threshold adapter ──────────────────────────────────────

    def _adapt_vanish_threshold(self) -> None:
        """
        Adjust liquidity vanish threshold params based on ATR volatility.

        High ATR volatility → more tolerant (raise base_atr, lower alpha).
        Low ATR volatility → more sensitive (lower base_atr, raise alpha).
        """
        cfg = self.vanish_cfg
        atr_arr = np.array(list(self.tracker.atr_values)[-100:], dtype=float)
        if len(atr_arr) < 20:
            return

        atr_std = float(np.std(atr_arr))
        atr_med = float(np.median(atr_arr))
        if atr_med <= 0:
            return

        ratio = atr_std / atr_med

        # Track current alpha/base_atr targets
        new_alpha = cfg.alpha
        new_base_atr = cfg.base_atr

        if ratio > cfg.high_vol_threshold:
            # High volatility → be more tolerant (don't block too often)
            new_alpha = cfg.alpha * 0.9       # reduce sensitivity
            new_base_atr = cfg.base_atr * 1.1 # higher base = higher threshold at given ATR
        elif ratio < cfg.low_vol_threshold:
            # Low volatility → be more sensitive
            new_alpha = cfg.alpha * 1.1
            new_base_atr = cfg.base_atr * 0.9

        # Clamp and apply gradual changes
        new_alpha = _clamp(new_alpha, cfg.alpha_min, cfg.alpha_max)
        new_base_atr = _clamp(new_base_atr, cfg.base_atr_min, cfg.base_atr_max)

        if abs(new_alpha - cfg.alpha) > 1e-4 or abs(new_base_atr - cfg.base_atr) > 1e-2:
            log.info(
                f"[PARAM_ADAPT] Vanish threshold: alpha {cfg.alpha:.3f}→{new_alpha:.3f}, "
                f"base_atr {cfg.base_atr:.1f}→{new_base_atr:.1f} (ATR std/med={ratio:.2f})"
            )
            cfg.alpha = new_alpha
            cfg.base_atr = new_base_atr

    # ── 3. RSI bounds adapter ────────────────────────────────────────────

    def _adapt_rsi_bounds(self) -> None:
        """
        Adjust RSI confirmation bounds based on RSI volatility.

        High RSI volatility → tighten bounds (need stronger signal).
        Low RSI volatility → relax bounds (more opportunities).
        Applies separately to long and short bounds.
        """
        cfg = self.rsi_cfg
        rsi_arr = np.array(list(self.tracker.rsi_values)[-100:], dtype=float)
        if len(rsi_arr) < 20:
            return

        rsi_std = float(np.std(rsi_arr))

        def _shift(current: float, lo: float, hi: float, tighten: bool) -> float:
            if tighten:
                # Move bounds toward center (50 for longs, 50 for shorts conceptually)
                return _clamp(current * 0.95 + 50.0 * 0.05, lo, hi)
            else:
                return _clamp(current * 1.05, lo, hi)

        long_tighten = rsi_std > cfg.high_vol_threshold
        short_tighten = rsi_std > cfg.high_vol_threshold
        long_relax = rsi_std < cfg.low_vol_threshold
        short_relax = rsi_std < cfg.low_vol_threshold

        changed = False

        if long_tighten or long_relax:
            new_min = _shift(cfg.rsi_min_long, cfg.rsi_min_long_lo, cfg.rsi_min_long_hi,
                             long_tighten)
            new_max = _shift(cfg.rsi_max_long, cfg.rsi_max_long_lo, cfg.rsi_max_long_hi,
                             long_tighten)
            if new_min != cfg.rsi_min_long or new_max != cfg.rsi_max_long:
                log.info(
                    f"[PARAM_ADAPT] RSI long bounds: ({cfg.rsi_min_long:.1f},{cfg.rsi_max_long:.1f}) → "
                    f"({new_min:.1f},{new_max:.1f}) (RSI std={rsi_std:.1f})"
                )
                cfg.rsi_min_long = new_min
                cfg.rsi_max_long = new_max
                changed = True

        if short_tighten or short_relax:
            new_min = _shift(cfg.rsi_min_short, cfg.rsi_min_short_lo, cfg.rsi_min_short_hi,
                             short_tighten)
            new_max = _shift(cfg.rsi_max_short, cfg.rsi_max_short_lo, cfg.rsi_max_short_hi,
                             short_tighten)
            if new_min != cfg.rsi_min_short or new_max != cfg.rsi_max_short:
                log.info(
                    f"[PARAM_ADAPT] RSI short bounds: ({cfg.rsi_min_short:.1f},{cfg.rsi_max_short:.1f}) → "
                    f"({new_min:.1f},{new_max:.1f}) (RSI std={rsi_std:.1f})"
                )
                cfg.rsi_min_short = new_min
                cfg.rsi_max_short = new_max
                changed = True

        if changed:
            # Ensure min < max for each side
            cfg.rsi_min_long = min(cfg.rsi_min_long, cfg.rsi_max_long - 5.0)
            cfg.rsi_max_long = max(cfg.rsi_max_long, cfg.rsi_min_long + 5.0)
            cfg.rsi_min_short = min(cfg.rsi_min_short, cfg.rsi_max_short - 5.0)
            cfg.rsi_max_short = max(cfg.rsi_max_short, cfg.rsi_min_short + 5.0)

    # ── 4. Drift thresholds adapter ──────────────────────────────────────

    def _adapt_drift_thresholds(self) -> None:
        """
        Adjust drift detection thresholds based on observed drift behavior.

        If predictions remain compressed (mean|pred| below pred_mag_min) → raise pred_mag_min
        slightly so drift detector doesn't keep re-triggering on minor compression.
        If rolling win rate consistently below perf_decay → lower perf_decay_win_rate
        (less aggressive performance decay detection).
        If PSI values consistently high → raise psi_threshold.
        """
        cfg = self.drift_cfg
        preds = np.array(list(self.tracker.pred_values)[-100:], dtype=float)
        if len(preds) < 20:
            return

        mean_abs_pred = float(np.mean(np.abs(preds)))

        changed = False

        # Prediction compression → adjust pred_mag_min
        if mean_abs_pred < cfg.pred_mag_min * 0.8:
            # Predictions are weak; raise the floor so minor compression isn't drift
            target = cfg.pred_mag_min * 1.05
            new_val = _clamp(target, cfg.pred_mag_min_min, cfg.pred_mag_min_max)
            if new_val != cfg.pred_mag_min:
                log.info(
                    f"[PARAM_ADAPT] Drift pred_mag_min: {cfg.pred_mag_min:.4f} → {new_val:.4f} "
                    f"(mean|pred|={mean_abs_pred:.6f})"
                )
                cfg.pred_mag_min = new_val
                changed = True

        # PSI values (tracked separately) → adjust psi_threshold
        psi_arr = np.array(list(self.tracker.psi_values)[-50:], dtype=float)
        if len(psi_arr) >= 10:
            mean_psi = float(np.mean(psi_arr))
            if mean_psi > cfg.psi_threshold * 1.2:
                # PSI consistently near/above threshold → raise threshold slightly
                new_val = _clamp(cfg.psi_threshold * 1.1, cfg.psi_min, cfg.psi_max)
                if new_val != cfg.psi_threshold:
                    log.info(
                        f"[PARAM_ADAPT] Drift PSI threshold: {cfg.psi_threshold:.3f} → {new_val:.3f} "
                        f"(mean PSI={mean_psi:.3f})"
                    )
                    cfg.psi_threshold = new_val
                    changed = True

        # Performance decay → adjust win rate threshold
        pnl_arr = np.array(list(self.tracker.trade_pnl_values)[-50:], dtype=float)
        if len(pnl_arr) >= 20:
            win_rate = float(np.mean(pnl_arr > 0))
            if win_rate < cfg.perf_decay_win_rate * 0.8:
                # Win rate too low → lower decay detection threshold (less aggressive)
                new_val = _clamp(cfg.perf_decay_win_rate * 0.95, cfg.perf_decay_min,
                                 cfg.perf_decay_max)
                if new_val != cfg.perf_decay_win_rate:
                    log.info(
                        f"[PARAM_ADAPT] Drift perf_decay_win_rate: {cfg.perf_decay_win_rate:.3f} → "
                        f"{new_val:.3f} (win_rate={win_rate:.3f})"
                    )
                    cfg.perf_decay_win_rate = new_val
                    changed = True

        if not changed:
            # Mild mean-reversion: if conditions normal, slowly nudge back toward defaults
            default_pred_mag = 0.010
            if abs(cfg.pred_mag_min - default_pred_mag) > 1e-4:
                step = (default_pred_mag - cfg.pred_mag_min) * 0.02
                cfg.pred_mag_min = _clamp(cfg.pred_mag_min + step, cfg.pred_mag_min_min,
                                          cfg.pred_mag_min_max)

    # ── 5. Trend filter adapter ──────────────────────────────────────────

    def _adapt_trend_filter(self) -> None:
        """
        Adjust trend filter params based on EMA slope volatility.

        High slope volatility → longer lookback, higher slope multiplier (more stable).
        Low slope volatility → shorter lookback, lower multiplier (more responsive).
        """
        cfg = self.trend_cfg
        slope_arr = np.array(list(self.tracker.ema_slope_values)[-100:], dtype=float)
        if len(slope_arr) < 20:
            return

        slope_std = float(np.std(slope_arr))
        slope_med = float(np.median(np.abs(slope_arr)))
        if slope_med <= 0:
            return

        ratio = slope_std / max(slope_med, 1e-8)

        new_lookback = cfg.slope_lookback
        new_multiplier = cfg.slope_multiplier

        if ratio > cfg.high_vol_threshold:
            # High volatility → wider lookback, higher threshold
            new_lookback = min(cfg.slope_lookback_max, cfg.slope_lookback + 5)
            new_multiplier = _clamp(cfg.slope_multiplier * 1.1,
                                    cfg.slope_multiplier_min, cfg.slope_multiplier_max)
        elif ratio < cfg.low_vol_threshold:
            # Low volatility → narrower lookback, lower threshold
            new_lookback = max(cfg.slope_lookback_min, cfg.slope_lookback - 5)
            new_multiplier = _clamp(cfg.slope_multiplier * 0.9,
                                    cfg.slope_multiplier_min, cfg.slope_multiplier_max)

        if new_lookback != cfg.slope_lookback or new_multiplier != cfg.slope_multiplier:
            log.info(
                f"[PARAM_ADAPT] Trend filter: lookback {cfg.slope_lookback}→{new_lookback}, "
                f"slope_mult {cfg.slope_multiplier:.3f}→{new_multiplier:.3f} "
                f"(slope std/med={ratio:.2f})"
            )
            cfg.slope_lookback = new_lookback
            cfg.slope_multiplier = new_multiplier

    # ── public: allow trade PnL tracking ──────────────────────────────────

    def record_trade_pnl(self, pnl: float) -> None:
        self.tracker.add_trade_pnl(float(pnl))

    def record_psi(self, psi: float) -> None:
        self.tracker.add_psi(float(psi))
