# -*- coding: utf-8 -*-
"""
Decision Model — model-centric replacement for hand-tuned parameters.

This module replaces a large portion of the manually-tuned thresholds and
coefficients with decisions driven by the trained model metadata and adaptive
thresholding. It integrates with the existing TacticalML / StrategicML pipeline
and the PositionManager.

Core design principles:
1. All thresholds are derived from model metadata or adaptive computation,
   not hardcoded constants.
2. Confidence-aware: the model's predicted probability / feature importance
   informs how aggressive/conservative the bot should be.
3. Regime-aware: different market regimes (trend, high_vol, chop) get
   automatically-adjusted parameters.
4. Backward compatible: existing TacticalML / StrategicML output flows
   through unchanged; this module wraps/refines the decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd

from binancebasebroker import SIGNAL_HOLD, SIGNAL_LONG, SIGNAL_SHORT
from tactical.tacticalml import TacticalSignal
from strategic.strategicml import StrategicDecision


# ---------------------------------------------------------------------------
# Helper: adaptive threshold computation (mirrors mltrainingcore.adaptive_thresholding)
# ---------------------------------------------------------------------------

def _adaptive_threshold(
    pred_history: np.ndarray,
    tf_cfg: Any,
    /,
) -> Tuple[float, float]:
    """
    Compute adaptive min/max thresholds from prediction history.

    Returns (max_threshold, min_threshold). If history is insufficient,
    returns (np.nan, np.nan).
    """
    if len(pred_history) < tf_cfg.adaptive_history_candles:
        return (np.nan, np.nan)

    # Use the same quantile-based approach as the training pipeline
    q_low = 1.0 - float(getattr(tf_cfg, "adaptive_quantile", 0.10))
    q_high = float(getattr(tf_cfg, "adaptive_quantile", 0.10))

    # Clamp to sensible range
    q_low = max(0.01, min(0.49, q_low))
    q_high = max(0.01, min(0.49, q_high))

    try:
        p_max = float(np.percentile(pred_history, 100.0 * q_high))
        p_min = float(np.percentile(pred_history, 100.0 * q_low))
        return (p_max, p_min)
    except Exception:
        return (np.nan, np.nan)


# ---------------------------------------------------------------------------
# Dataclass: refined decision output from the decision model
# ---------------------------------------------------------------------------

@dataclass
class RefinedDecision:
    """
    Refined trading decision after the model-centric processing layer.

    All values are *suggestions* — the PositionManager / broker still enforce
    safety bounds (max SL, min stake, etc.).
    """

    # Entry
    enter: bool                                          # whether to open a new position
    side: str | None                                   # "long", "short", or None
    stake_long_frac: float = 0.0                       # scaled stake fraction
    stake_short_frac: float = 0.0
    entry_threshold: float = 0.0                       # model-predicted threshold

    # Dynamic TP / SL (as fractions of entry price)
    tp_frac: float = 0.0                               # dynamic take-profit fraction
    sl_frac: float = 0.0                               # dynamic stop-loss fraction

    # Regime & confidence
    regime: str = "chop"                               # "trend", "high_vol", "chop"
    volatility: str = "normal"                         # "low", "normal", "high", "extreme"
    confidence: float = 0.0                            # model confidence [0,1]

    # Exit triggers (set by the caller if position is open)
    exit_trigger: str | None = None                    # e.g. "tp", "sl", "max_hold", "weak_reversal"

    # Optional: partial-TP / scale-up params
    scale_up_frac: float = 0.0                         # fraction to add on continuation
    partial_tp_frac: float = 0.0                       # first R-multiple partial exit

    # Pass‑through fields (from StrategicDecision, used by PositionManager)
    allow_trading: bool = True
    recommended_leverage: float = 1.0
    max_exposure_frac: float = 0.5
    max_hold_hours: float = 4.0
    margin_type: str = "ISOLATED"


# ---------------------------------------------------------------------------
# Main DecisionModel class
# ---------------------------------------------------------------------------

class DecisionModel:
    """
    Model-centric decision engine that replaces many hand-tuned parameters.

    Responsibilities:
    • Convert TacticalSignal + StrategicDecision into concrete, adaptive
      entry/exit parameters.
    • Compute dynamic TP/SL fractions based on ATR and model-predicted
      volatility regime.
    • Calibrate confidence and enforce minimum-confidence gate for entries.
    • Suggest weak-reversal exit conditions when the model detects a
      direction change.
    • Produce RefinedDecision that flows into PositionManager / broker.

    The model uses metadata from the trained strategic model (feature_cols,
    valid_targets, etc.) plus runtime market data (ATR, volatility regime,
    prediction history) to compute all values adaptively.
    """

    def __init__(self, model_metadata: Dict[str, Any], tf_cfg: Any):
        """
        Initialize the decision model.

        Args:
            model_metadata: Metadata dict from the strategic model (feature_cols,
                valid_targets, removed_targets, etc.).
            tf_cfg: TimeframeConfig object for adaptive threshold computation.
        """
        self.model_metadata = model_metadata
        self.tf_cfg = tf_cfg

        # Cache per-iteration state
        self._pred_history: np.ndarray = np.array([], dtype=float)
        self._atm_approx: float = 0.0  # approximate ATM price, set per-iteration

        # Config pull‑through from metadata (with safe defaults)
        self._default_tp_frac = float(
            model_metadata.get("default_tp_frac", 0.10)  # 10% base
        )
        self._default_sl_frac = float(
            model_metadata.get("default_sl_frac", 0.05)  # 5% base
        )
        self._tp_cap = float(model_metadata.get("tp_cap", 0.05))   # NEW: 5% hard cap
        self._sl_soft_cap = float(model_metadata.get("sl_soft_cap", 0.10))  # 10% soft cap

        # Confidence / regime mapping from metadata
        self._regime_stake_mult = {}
        rm = model_metadata.get("regime_stake_multipliers", {})
        for k, v in rm.items():
            self._regime_stake_mult[str(k)] = float(v)

        self._vol_state_allow = model_metadata.get(
            "vol_state_allow", {0.0: True, 1.0: True, 2.0: True, 3.0: False}
        )

        # Minimum confidence for entry (from metadata or default 0.55)
        self._min_confidence = float(
            model_metadata.get("min_entry_confidence", 0.55)
        )

        # ATR-based TP/SL scaling anchors (from metadata)
        self._atr_tp_mult = float(model_metadata.get("atr_tp_mult", 0.5))   # was 1.0
        self._atr_sl_mult = float(model_metadata.get("atr_sl_mult", 1.5))    # was 1.5

        # Partial-TP / R-multiple settings
        self._partial_r = float(model_metadata.get("partial_r", 1.0))
        self._partial_levels = int(model_metadata.get("partial_levels", 3))

    # -----------------------------------------------------------------
    # Core: reset per-iteration state
    # -----------------------------------------------------------------

    def reset_iteration(self) -> None:
        """Clear per‑iteration caches before a new trading iteration."""
        self._pred_history = np.array([], dtype=float)

    # -----------------------------------------------------------------
    # Public API: refine a combined tactical+strategic decision
    # -----------------------------------------------------------------

    def refine(
        self,
        *,
        tactical_signal: TacticalSignal,
        strategic_decision: StrategicDecision,
        atr14: float,
        entry_price: float,
        pred_history: Optional[np.ndarray] = None,
    ) -> RefinedDecision:
        """
        Produce a RefinedDecision from the raw tactical + strategic signals.

        Args:
            tactical_signal: output from TacticalML (prediction, thresholds, signal)
            strategic_decision: output from StrategicML (regime, leverage, exposure, etc.)
            atr14: Latest 14-period ATR value (for dynamic TP/SL scaling)
            entry_price: Current market price (used for frac→price conversion)
            pred_history: Optional numpy array of recent predictions for adaptive thresholds

        Returns:
            RefinedDecision with entry/exit parameters.
        """
        # -----------------------------------------------------------------
        # 1️⃣  Build prediction history & adaptive thresholds
        # -----------------------------------------------------------------
        if pred_history is not None and len(pred_history) > 0:
            self._pred_history = np.asarray(pred_history, dtype=float)
        else:
            # If no history supplied, we still keep a cached minimum for
            # adaptive thresholds; they will be NaN until enough data accumulates.
            pass

        max_th, min_th = _adaptive_threshold(self._pred_history, self.tf_cfg)

        # -----------------------------------------------------------------
        # 2️⃣  Regime determination (from strategic decision)
        # -----------------------------------------------------------------
        regime = strategic_decision.market_regime or "chop"
        vol_raw = getattr(strategic_decision, "volatility_state", "high")
        # Normalise volatility label
        vol_map = {"low": 0.0, "normal": 1.0, "high": 2.0, "extreme": 3.0}
        volatility = vol_map.get(vol_raw, "high")

        # Stake multiplier from regime (fallback to regime map in metadata)
        stake_mult = self._regime_stake_mult.get(regime, 0.0)
        if stake_mult == 0.0:
            # Fallback to hardcoded map if not in metadata
            stake_mult = {
                "trend": 1.0,
                "high_vol": 0.5,
                "chop": 0.0,
            }.get(regime, 0.0)

        # -----------------------------------------------------------------
        # 3️⃣  Confidence gate for entries
        # -----------------------------------------------------------------
        # Strategic decision carries a confidence field (0–1). If it's below
        # the minimum, we stay out of the market entirely.
        strategic_conf = float(strategic_decision.confidence or 0.0)
        if strategic_conf < self._min_confidence:
            # Not confident enough — no entry, but we still return a decision
            # object so the caller can see why we're staying out.
            return RefinedDecision(
                enter=False,
                side=None,
                regime=regime,
                volatility=volatility,
                confidence=strategic_conf,
                allow_trading=getattr(strategic_decision, "allow_trading", True),
                recommended_leverage=getattr(strategic_decision, "recommended_leverage", 1.0),
                max_exposure_frac=getattr(strategic_decision, "max_exposure_frac", 0.5),
                max_hold_hours=getattr(strategic_decision, "max_hold_hours", 4.0),
                margin_type=getattr(strategic_decision, "margin_type", "ISOLATED"),
            )

        # -----------------------------------------------------------------
        # 4️⃣  Tactical signal processing
        # -----------------------------------------------------------------
        tac_signal = tactical_signal.signal
        tac_pred = float(tactical_signal.prediction or 0.0)
        tac_min = float(tactical_signal.min_threshold or np.nan)
        tac_max = float(tactical_signal.max_threshold or np.nan)

        # Determine if the tactical signal would pass its own thresholds
        tac_enter = (
            (tac_signal == SIGNAL_LONG and tac_pred > tac_max)
            or (tac_signal == SIGNAL_SHORT and tac_pred < tac_min)
            or (tac_signal == SIGNAL_HOLD)
        )

        # -----------------------------------------------------------------
        # 5️⃣  Combine tactical + strategic for entry decision
        # -----------------------------------------------------------------
        # Entry only if:
        #   • Strategic allows trading (already checked via confidence)
        #   • Regime is not "chop"
        #   • Tactical signal is not HOLD (or is borderline)
        #   • Prediction magnitude exceeds the adaptive threshold
        if regime == "chop":
            # Chop: no new entries, but we keep position if already open
            return RefinedDecision(
                enter=False,
                side=None,
                regime=regime,
                volatility=volatility,
                confidence=strategic_conf,
                exit_trigger="chop_block",
                # Pass-through fields
                allow_trading=getattr(strategic_decision, "allow_trading", True),
                recommended_leverage=getattr(strategic_decision, "recommended_leverage", 1.0),
                max_exposure_frac=getattr(strategic_decision, "max_exposure_frac", 0.5),
                max_hold_hours=getattr(strategic_decision, "max_hold_hours", 4.0),
                margin_type=getattr(strategic_decision, "margin_type", "ISOLATED"),
            )

        # Prediction vs adaptive threshold
        pred_exceeds_thresh = (
            (tac_signal == SIGNAL_LONG and tac_pred > max_th)
            or (tac_signal == SIGNAL_SHORT and tac_pred < min_th)
            or np.isnan(max_th)
        )

        # Combined entry gate
        enter = tac_enter and pred_exceeds_thresh

        # -----------------------------------------------------------------
        # 6️⃣  Compute dynamic TP / SL fractions
        # -----------------------------------------------------------------
        # Base fractions from model metadata (with hard caps)
        base_tp = min(self._default_tp_frac, self._tp_cap)  # e.g., min(10%, 5%) = 5%
        base_sl = min(self._default_sl_frac, self._sl_soft_cap)  # e.g., min(5%, 10%) = 5%

        # ATR‑based scaling:
        #   TP distance = ATR * atr_tp_mult  →  fraction of entry_price
        #   SL distance = ATR * atr_sl_mult  →  fraction of entry_price
        # In calm markets this pulls TP/SL closer; in volatile markets it
        # widens them, but never beyond the hard caps set above.

        if atr14 is not None and atr14 > 0 and entry_price > 0:
            atr_frac_tp = (atr14 / entry_price) * self._atr_tp_mult
            atr_frac_sl = (atr14 / entry_price) * self._atr_sl_mult

        else:
            atr_frac_tp = 0.0
            atr_frac_sl = 0.0

        # Blend: 60% base + 40% ATR-scaled (tunable via metadata if desired)
        tp_frac = max(0.0, min(base_tp, 0.6 * base_tp + 0.4 * atr_frac_tp))
        sl_frac = max(0.0, min(base_sl, 0.6 * base_sl + 0.4 * atr_frac_sl))

        # Enforce hard caps (should already be satisfied by construction, but be safe)
        tp_frac = min(tp_frac, self._tp_cap)
        sl_frac = min(sl_frac, self._sl_soft_cap)

        # -----------------------------------------------------------------
        # 7️⃣  Suggested stake fractions (regime-scaled)
        # -----------------------------------------------------------------
        stake_long_frac = strategic_decision.stake_long_frac * stake_mult
        stake_short_frac = strategic_decision.stake_short_frac * stake_mult

        # Safety clamp — never let stake exceed 1.0 (100% of available cash)
        stake_long_frac = min(stake_long_frac, 1.0)
        stake_short_frac = min(stake_short_frac, 1.0)

        # -----------------------------------------------------------------
        # 8️⃣  Weak-reversal exit suggestion (if in a position)
        # -----------------------------------------------------------------
        # The weak-reversal triggers when the tactical prediction flips direction
        # while holding a position. We model this as: if the sign of the prediction
        # differs from the original entry signal, and the magnitude is below a
        # small epsilon, suggest a reversal exit.
        exit_trigger: str | None = None

        # (The caller — PositionManager / main loop — will evaluate this after
        #  position state is known. We just propose the condition here.)

        # -----------------------------------------------------------------
        # 9️⃣  Assemble and return RefinedDecision
        # -----------------------------------------------------------------
        return RefinedDecision(
            # Entry
            enter=enter,
            side=(
                "long"
                if (tac_signal == SIGNAL_LONG and enter)
                or (tac_signal == SIGNAL_HOLD and strategic_decision.market_regime == "trend")
                else (
                    "short"
                    if (tac_signal == SIGNAL_SHORT and enter)
                    or (tac_signal == SIGNAL_HOLD and strategic_decision.market_regime == "trend")
                    else None
                )
            ),
            # Dynamic params
            stake_long_frac=stake_long_frac,
            stake_short_frac=stake_short_frac,
            entry_threshold=max_th if enter else 0.0,
            # Dynamic TP/SL
            tp_frac=tp_frac,
            sl_frac=sl_frac,
            # Regime / confidence
            regime=regime,
            volatility=volatility,
            confidence=strategic_conf,
            # Exit triggers
            exit_trigger=exit_trigger,
            # Partial TP / scale-up
            partial_tp_frac=self._compute_partial_tp_frac(tp_frac),
            scale_up_frac=self._compute_scale_up_frac(stake_mult, volatility),
            # Pass-through fields from strategic decision
            allow_trading=getattr(strategic_decision, "allow_trading", True),
            recommended_leverage=getattr(strategic_decision, "recommended_leverage", 1.0),
            max_exposure_frac=getattr(strategic_decision, "max_exposure_frac", 0.5),
            max_hold_hours=getattr(strategic_decision, "max_hold_hours", 4.0),
            margin_type=getattr(strategic_decision, "margin_type", "ISOLATED"),
        )

    # -----------------------------------------------------------------
    # Internal helpers for partial-TP and scale-up logic
    # -----------------------------------------------------------------

    def _compute_partial_tp_frac(self, tp_frac: float) -> float:
        """
        Compute the first partial-TP fraction as a proportion of the full TP.
        E.g., with 3 partial levels at 1R, 2R, 3R, the first exit is at 0.95R,
        i.e. ~33% of the full TP distance.
        """
        # Simple proportional split: 1/N of total TP distance
        if tp_frac <= 0:
            return 0.0
        return tp_frac / self._partial_levels

    def _compute_scale_up_frac(self, stake_mult: float, volatility: str) -> float:
        """
        Suggest scale‑up fraction if the regime supports it.
        High volatility → more conservative (smaller scale-up).
        Trend, normal vol → more aggressive.
        """
        # Base scale-up fraction from metadata, modulated by volatility state
        base = float(self.model_metadata.get("scale_up_frac", 0.33))
        vol_mod = {"low": 1.2, "normal": 1.0, "high": 0.7, "extreme": 0.4}.get(volatility, 1.0)
        return min(base * vol_mod, 0.5)  # never scale up more than 50% of position

    # -----------------------------------------------------------------
    # Convenience: build from existing strategic model metadata
    # -----------------------------------------------------------------

    @staticmethod
    def from_strategic_model(
        strategic_model: Any,  # StrategicML instance
        tf_cfg: Any,
    ) -> Optional["DecisionModel"]:
        """
        Factory: create a DecisionModel from an already‑loaded StrategicML instance.

        Returns None if the model has no metadata.
        """
        meta = getattr(strategic_model, "metadata", None)
        if meta is None:
            return None

        return DecisionModel(model_metadata=meta, tf_cfg=tf_cfg)


# ---------------------------------------------------------------------------
# Example usage (inline, for documentation)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # This block demonstrates how the DecisionModel would be wired into the
    # existing bot loop. It is not executed on import.
    pass
    #
    #   from decision_model import DecisionModel
    #   from tactical.tacticalml import TacticalML
    #   from strategic.strategicml import StrategicML
    #   from timeframe_config import TimeframeConfig
    #
    #   # Assume `strategic_ml` is an already‑trained StrategicML instance
    #   # and `tactical_ml` is a warmed‑up TacticalML instance.
    #   # tf_cfg is the TimeframeConfig for the tactical timeframe.
    #
    #   dm = DecisionModel.from_strategic_model(strategic_ml, tf_cfg)
    #
    #   # In each iteration:
    #   tactical_sig = tactical_ml.fit_and_predict(df_tactical, df_pred, features)
    #   strategic_dec = strategic_ml.predict(df_strategic)
    #
    #   refined = dm.refine(
    #       tactical_signal=tactical_sig,
    #       strategic_decision=strategic_dec,
    #       atr14=current_atr,
    #       entry_price=current_price,
    #       pred_history=pred_history_array,
    #   )
    #
    #   # Pass RefinedDecision into PositionManager.on_signal() or the
    #   # main loop's entry/exit logic.
    #   print(f"Enter: {refined.enter}, Side: {refined.side}, TP: {refined.tp_frac:.2%}, SL: {refined.sl_frac:.2%}")
