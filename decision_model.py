# -*- coding: utf-8 -*-
"""
Decision Model — model-centric replacement for hand-tuned parameters
(formerly _update_meta_params_heuristic).

Replaces the heuristic regime map with model-driven parameter prediction.
Provides:
  * Regime detection (trend / high_vol / chop) from features
  * Optimal stake / SL / TP fractions
  * Confidence gating
  * Exit trigger suggestions (weak_reversal, trend_fade)
  * Scale-up suggestion
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import numpy as np


# ---------------------------------------------------------------------------
# Hard safety caps (project decisions, matching earlier decisions)
# ---------------------------------------------------------------------------
DEFAULT_TP_CAP = 0.05      # 5% hard cap on take-profit
DEFAULT_SL_CAP = 0.10      # 10% soft cap on stop-loss
MAX_SCALE_UP_FRAC = 0.5    # never scale up more than 50%

# Regime → stake multiplier (was hardcoded in _update_meta_params_heuristic)
REGIME_STAKE_MULT = {
    "trend": 1.0,
    "high_vol": 0.5,
    "chop": 0.0,
}

# Volatility state → scale-up modifier
VOL_MOD = {"low": 1.2, "normal": 1.0, "high": 0.7, "extreme": 0.4}

# Regime → max hold hours (mirrors config.REGIME_MAX_HOLD)
REGIME_MAX_HOLD = {"trend": 8.0, "high_vol": 2.0, "chop": 4.0}
# Expected ATR-based candles to reach TP (used to estimate time-to-TP)
EXPECTED_TP_ATR_MULT = 2.0
# Bar period in hours for time-to-TP conversion (tactical TF)
BAR_PERIOD_HOURS = 1.0


@dataclass
class RefinedDecision:
    """Refined decision after model-centric processing."""
    enter: bool
    side: str | None = None
    regime: str = "chop"
    volatility: str = "normal"
    confidence: float = 0.0
    # Dynamic TP/SL as fractions of entry price
    tp_frac: float = 0.0
    sl_frac: float = 0.0
    # Stake fractions
    stake_long_frac: float = 0.0
    stake_short_frac: float = 0.0
    # Model confidence for entry
    # Exit trigger suggestions (set by caller if position is open)
    exit_trigger: str | None = None
    # Exit action: "hold" | "partial_close" | "full_close"
    exit_action: str = "hold"
    # Fraction of position to close for partial_close (0..1)
    exit_frac: float = 1.0
    # Scale-up fraction suggestion
    scale_up_frac: float = 0.0
    # Partial-TP fraction (first R-multiple level)
    partial_tp_frac: float = 0.0
    # Pass-through from DecisionModel / heuristic meta-params
    allow_trading: bool = True
    recommended_leverage: float = 1.0
    max_exposure_frac: float = 0.5
    max_hold_hours: float = 4.0
    margin_type: str = "ISOLATED"


class DecisionModel:
    """
    Model-centric decision engine that replaces _update_meta_params_heuristic.

    Input features (from latest candle, last_row / df_feat):
      * vol_12, vol_48       → vol_ratio (12/48 EMA std dev ratio)
      * atr14                → 14-period ATR
      * ema_20, ema_100      → trend strength = |ema_20 - ema_100| / atr
      * abs_vol_ratio        → actual volume / rolling median volume
      * rsi                  → 14-period RSI (if available)
      * momentum             → 1-period momentum (price change %)
      * close                → current price (for ATR% computation)

    Output RefinedDecision contains all meta-parameters formerly set by
    _update_meta_params_heuristic, but computed adaptively from model logic
    (or the embedded heuristic when no trained strategic model is available).
    """

    def __init__(self, model_metadata: Optional[Dict[str, Any]] = None, tf_cfg: Any = None):
        meta = model_metadata or {}
        # Defaults — these match the old heuristic's base values
        self._default_tp_frac = float(meta.get("default_tp_frac", 0.04))   # 4% default
        self._default_sl_frac = float(meta.get("default_sl_frac", 0.02))   # 2% default
        self._tp_cap = float(meta.get("tp_cap", DEFAULT_TP_CAP))
        if self._tp_cap <= 0:
            self._tp_cap = DEFAULT_TP_CAP
        self._sl_soft_cap = float(meta.get("sl_soft_cap", DEFAULT_SL_CAP))
        if self._sl_soft_cap <= 0:
            self._sl_soft_cap = DEFAULT_SL_CAP
        self._min_confidence = float(meta.get("min_entry_confidence", 0.55))
        # Regime stake multipliers (fall back to REGIME_STAKE_MULT)
        rm = meta.get("regime_stake_multipliers")
        self._regime_stake_mult = {str(k): float(v) for k, v in rm.items()} if rm else {}
        # ATR scaling anchors
        self._atr_tp_mult = float(meta.get("atr_tp_mult", 0.5))
        self._atr_sl_mult = float(meta.get("atr_sl_mult", 1.5))
        # Partial TP levels
        self._partial_levels = int(meta.get("partial_levels", 3))

        # Runtime state
        self._pred_history: list = []

    # -----------------------------------------------------------------
    def record_prediction(self, pred: float) -> None:
        if pred is not None and not (isinstance(pred, float) and np.isnan(pred)):
            self._pred_history.append(float(pred))
        if len(self._pred_history) > 500:
            self._pred_history = self._pred_history[-500:]

    # -----------------------------------------------------------------
    def _detect_regime_from_features(self, features: Dict[str, Any]) -> str:
        """Detect regime from candle features (same logic as old _detect_regime + vol_ratio)."""
        vol_12 = features.get("vol_12", 0.0)
        vol_48 = features.get("vol_48", 0.0)
        atr = max(features.get("atr14", 0.0), 1e-8)
        ema_20 = features.get("ema_20", 0.0)
        ema_100 = features.get("ema_100", 0.0)
        abs_vol_ratio = features.get("abs_vol_ratio", 1.0)

        # Trend strength
        trend_strength = abs(ema_20 - ema_100) / atr if atr > 0 else 0.0
        # Vol ratio
        vol_ratio = vol_12 / max(vol_48, 1e-8)

        # Same thresholds as old code: vol_ratio < 1.0 → trend,
        # < 1.6 → high_vol, else chop
        if vol_ratio < 1.0:
            return "trend"
        elif vol_ratio < 1.6:
            return "high_vol"
        else:
            return "chop"

    # -----------------------------------------------------------------
    def _compute_sl_tp_from_atr(self, atr14: float, entry_price: float,
                                  base_tp_frac: float, base_sl_frac: float) -> tuple[float, float]:
        """ATR-scaled TP/SL, capped to project safety caps."""
        atr_frac_tp = (atr14 / max(entry_price, 1e-8)) * self._atr_tp_mult
        atr_frac_sl = (atr14 / max(entry_price, 1e-8)) * self._atr_sl_mult

        base_tp = min(base_tp_frac, self._tp_cap)
        base_sl = min(base_sl_frac, self._sl_soft_cap)

        tp_frac = max(0.0, min(base_tp, 0.6 * base_tp + 0.4 * atr_frac_tp))
        sl_frac = max(0.0, min(base_sl, 0.6 * base_sl + 0.4 * atr_frac_sl))
        tp_frac = min(tp_frac, self._tp_cap)
        sl_frac = min(sl_frac, self._sl_soft_cap)
        return tp_frac, sl_frac

    # -----------------------------------------------------------------
    def _compute_max_hold_hours(self, regime: str, atr14: float,
                                entry_price: float, tp_frac: float) -> float:
        """Compute max hold hours from regime base + ATR-based expected time-to-TP.

        - Base: regime-specific cap (trend=8h, high_vol=2h, chop=4h)
        - Extension: if we can estimate how long it should take price to reach TP
          based on ATR momentum, use the larger of base or expected time, so the
          model can hold longer in trending markets where TP may need more time.
        """
        # Regime base hold (4h = MAX_HOLD_HOURS_DEFAULT fallback)
        base_hold = REGIME_MAX_HOLD.get(regime, 4.0)

        # If we have ATR and TP fraction, estimate expected time to reach TP
        if atr14 > 0 and tp_frac > 0:
            atr_frac = atr14 / max(entry_price, 1e-8)
            # Expected bars to reach TP: tp_frac / (atr_frac * expected_atr_mult_to_tp)
            # A higher multiplier means we expect TP to take longer (more bars)
            expected_tp_bars = tp_frac / (atr_frac * EXPECTED_TP_ATR_MULT)
            expected_tp_hours = expected_tp_bars * BAR_PERIOD_HOURS
            # Use the larger of regime base or expected time, but cap at 48h
            max_hold = max(base_hold, expected_tp_hours)
            return min(max_hold, 48.0)
        return base_hold

    # -----------------------------------------------------------------
    def refine(
        self,
        *,
        features: Dict[str, Any] = None,
        tactical_pred: float = 0.0,
        current_regime: str = "chop",
        abs_vol_ratio: float = 1.0,
        position: float = 0.0,
    ) -> RefinedDecision:
        """
        Produce a RefinedDecision from market features + prediction.

        This replaces _update_meta_params_heuristic. Features dict should contain
        at minimum: vol_12, vol_48, atr14, ema_20, ema_100, abs_vol_ratio.
        Optional: rsi, momentum, close.

        The method:
          1. Detects regime from features (or uses passed current_regime)
          2. Scales stake by regime
          3. Computes ATR-scaled TP/SL with caps
          4. Estimates confidence from prediction stability / vol
          5. Suggests exit trigger if flip / trend fade detected
        """
        # 1️⃣ Regime detection
        if features is not None:
            regime = self._detect_regime_from_features(features)
        else:
            regime = current_regime

        # 2️⃣ Stake scaling by regime
        mult = self._regime_stake_mult.get(regime, REGIME_STAKE_MULT.get(regime, 0.0))
        stake_long_frac = 0.10 * mult   # base 10% long
        stake_short_frac = 0.05 * mult  # base 5% short

        # 3️⃣ ATR-based TP/SL — need atr14 and entry_price
        # If atr14 not provided, use base values from heuristic
        atr14 = features.get("atr14", 0.0) if features else 0.0
        entry_price = features.get("close", 1.0) if features else 1.0

        # Base TP/SL per regime (same as old heuristic)
        # trend: sl=0.015, tp_mult=2 → tp=0.03; high_vol: sl=0.03, tp_mult=2 → tp=0.06 but capped; chop: sl=0.02, tp_mult=2 → tp=0.04
        regime_base_sl = {"trend": 0.015, "high_vol": 0.030, "chop": 0.020}
        regime_tp_mult = {"trend": 2.0, "high_vol": 2.0, "chop": 2.0}

        base_sl = regime_base_sl.get(regime, 0.02)
        base_tp_frac = base_sl * regime_tp_mult.get(regime, 2.0)  # 2R target

        tp_frac, sl_frac = self._compute_sl_tp_from_atr(
            atr14, entry_price, base_tp_frac, base_sl
        )

        # 4️⃣ Confidence estimation
        # Use prediction stability: if pred history exists, compute fraction of
        # predictions with same sign; otherwise use a mild default.
        conf = 0.0
        if len(self._pred_history) >= 5:
            arr = np.array(self._pred_history, dtype=float)
            # Sign consistency: fraction of predictions with same sign as latest
            latest_sign = np.sign(tactical_pred) if tactical_pred != 0 else 0
            if latest_sign != 0:
                same_sign = (arr * latest_sign) > 0
                conf = float(np.mean(same_sign))
            else:
                conf = float(np.mean(np.abs(arr) > 0.001))  # magnitude activity
            conf = max(0.0, min(1.0, conf))
        elif tactical_pred != 0:
            # Single prediction: moderate confidence
            conf = 0.6
        else:
            conf = 0.3

        # Confidence gate
        if conf < self._min_confidence:
            return RefinedDecision(
                enter=False,
                side=None,
                regime=regime,
                volatility=features.get("vol_state", "normal") if features else "normal",
                confidence=conf,
                recommended_leverage=0.0,  # don't overwrite existing leverage
            )

        # 5️⃣ Exit trigger & action detection
        # --------------------------------------------------------------
        # A) Trend-fade trigger: high vol_ratio + weak prediction → trend_fade
        #    Set from features alone (no position needed).
        # B) Position-aware flip: prediction sign opposite to current position
        #    → full_close (strong) or partial_close (weak). This gives the
        #    "understand market behaviour" capability: detect local flips
        #    and decide whether to fully close or partially fix the position.

        # --- A) Trend-fade detection (features only) ---
        exit_trigger: str | None = None
        vol_ratio_val = features.get("vol_ratio", 0.0) if features else 0.0
        if vol_ratio_val > 1.6 and abs(tactical_pred) < 0.002:
            exit_trigger = "trend_fade"

        # --- B) Position-aware flip detection ---
        exit_action: str = "hold"
        exit_frac: float = 1.0
        flip_exit_trigger: str | None = None  # "weak_reversal" when a flip is seen

        if (
            position is not None
            and position != 0
            and not (isinstance(tactical_pred, float) and np.isnan(tactical_pred))
        ):
            pos_sign = 1.0 if position > 0 else -1.0
            try:
                pred_sign = float(np.sign(tactical_pred))
            except Exception:
                pred_sign = 0.0
            if pred_sign != 0.0 and pred_sign != pos_sign:
                # Local flip: prediction direction opposite to position
                if abs(tactical_pred) > 0.002:
                    # Strong flip → full close
                    exit_action = "full_close"
                    exit_frac = 1.0
                else:
                    # Weak flip → partial close (33%)
                    exit_action = "partial_close"
                    exit_frac = 0.33
                flip_exit_trigger = "weak_reversal"

        # A flip (B) takes priority over the feature-only trend_fade (A) for
        # the exit_trigger field, since the caller's weak-reversal handling
        # keys on exit_trigger. Keep trend_fade otherwise.
        if flip_exit_trigger is not None:
            exit_trigger = flip_exit_trigger

        # 6️⃣ Scale-up fraction
        vol_state_val = features.get("vol_state", "normal") if features else "normal"
        scale_up_frac = min(0.33 * VOL_MOD.get(vol_state_val, 1.0), MAX_SCALE_UP_FRAC) if conf > 0.5 else 0.0

        # 7️⃣ Partial TP fraction
        partial_tp_frac = tp_frac / max(1, self._partial_levels) if tp_frac > 0 else 0.0

        # 8️⃣ Regime-based leverage (matches legacy heuristic)
        regime_lev_map = {"trend": 5.0, "high_vol": 2.0, "chop": 1.0}
        recommended_leverage = regime_lev_map.get(regime, 1.0)

        # 9️⃣ Compute max_hold_hours from regime + ATR-based expected time-to-TP
        max_hold_hours = self._compute_max_hold_hours(
            regime, atr14, entry_price, tp_frac
        )

        return RefinedDecision(
            enter=True,
            side=("long" if tactical_pred > 0 else "short" if tactical_pred < 0 else None),
            regime=regime,
            volatility=vol_state_val,
            confidence=conf,
            tp_frac=tp_frac,
            sl_frac=sl_frac,
            stake_long_frac=stake_long_frac,
            stake_short_frac=stake_short_frac,
            exit_trigger=exit_trigger,
            exit_action=exit_action,
            exit_frac=exit_frac,
            scale_up_frac=scale_up_frac,
            partial_tp_frac=partial_tp_frac,
            recommended_leverage=recommended_leverage,
            max_hold_hours=max_hold_hours,
        )

    @staticmethod
    def from_metadata(model_metadata: Optional[Dict[str, Any]] = None, tf_cfg: Any = None) -> Optional["DecisionModel"]:
        """Factory: create DecisionModel from metadata dict."""
        if model_metadata is None:
            return None
        return DecisionModel(model_metadata=model_metadata, tf_cfg=tf_cfg)
