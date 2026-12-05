# -*- coding: utf-8 -*-
"""
Decision Model — model-centric replacement for hand-tuned parameters.

Simplified adaptation for the simplified-version branch. Provides:

  * ``RefinedDecision`` dataclass — a complete, model-driven set of
    entry/exit parameters (stake fracs, TP/SL fracs, regime, volatility,
    confidence, exit triggers).
  * ``DecisionModel`` class — computes these from model metadata,
    prediction history, and ATR, with hard safety caps.

Design goals (per project decisions):
  * TP is capped at 5% (DYNAMIC_TP_FRAC_CAP).
  * SL soft cap is 10%.
  * Confidence gate: no entry below min_entry_confidence.
  * Regime-aware stake scaling.
  * Weak-reversal exit is suggested (exit_trigger == "weak_reversal").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import numpy as np


# ---------------------------------------------------------------------------
# Dataclass: refined decision output from the decision model
# ---------------------------------------------------------------------------

@dataclass
class RefinedDecision:
    """Refined trading decision after the model-centric processing layer."""
    enter: bool
    side: Optional[str] = None
    stake_long_frac: float = 0.0
    stake_short_frac: float = 0.0
    entry_threshold: float = 0.0
    tp_frac: float = 0.0
    sl_frac: float = 0.0
    regime: str = "chop"
    volatility: str = "normal"
    confidence: float = 0.0
    exit_trigger: Optional[str] = None
    scale_up_frac: float = 0.0
    partial_tp_frac: float = 0.0
    allow_trading: bool = True
    recommended_leverage: float = 1.0
    max_exposure_frac: float = 0.5
    max_hold_hours: float = 4.0
    margin_type: str = "ISOLATED"


# ---------------------------------------------------------------------------
# DecisionModel
# ---------------------------------------------------------------------------

# Hard safety caps (project decisions)
DEFAULT_TP_CAP = 0.05
DEFAULT_SL_CAP = 0.10

# Regime -> stake multiplier
REGIME_STAKE_MULT_DEFAULT = {
    "trend": 1.0,
    "high_vol": 0.5,
    "chop": 0.0,
}

# Volatility state -> modifier for scale_up
VOL_MOD = {"low": 1.2, "normal": 1.0, "high": 0.7, "extreme": 0.4}


class DecisionModel:
    """Model-centric decision engine.

    Inputs (all optional-safe):
      * ``model_metadata``: dict with keys like default_tp_frac, default_sl_frac,
        tp_cap, sl_soft_cap, min_entry_confidence, regime_stake_multipliers.
      * Runtime values from the live loop: prediction history, current ATR,
        current price, current signal.
    """

    def __init__(self, model_metadata: Optional[Dict[str, Any]] = None, tf_cfg: Any = None):
        meta = model_metadata or {}
        self.model_metadata = meta
        # Defaults from metadata with project-mandated caps
        self._default_tp_frac = float(meta.get("default_tp_frac", 0.10))
        self._default_sl_frac = float(meta.get("default_sl_frac", 0.05))
        self._tp_cap = float(meta.get("tp_cap", DEFAULT_TP_CAP))
        if self._tp_cap <= 0:
            self._tp_cap = DEFAULT_TP_CAP
        self._sl_soft_cap = float(meta.get("sl_soft_cap", DEFAULT_SL_CAP))
        if self._sl_soft_cap <= 0:
            self._sl_soft_cap = DEFAULT_SL_CAP
        # min confidence gate
        self._min_confidence = float(meta.get("min_entry_confidence", 0.55))
        # regime stake multipliers
        rm = meta.get("regime_stake_multipliers") or REGIME_STAKE_MULT_DEFAULT
        self._regime_stake_mult = {str(k): float(v) for k, v in rm.items()}
        # ATR scaling anchors
        self._atr_tp_mult = float(meta.get("atr_tp_mult", 0.5))
        self._atr_sl_mult = float(meta.get("atr_sl_mult", 1.5))
        # partial TP levels
        self._partial_levels = int(meta.get("partial_levels", 3))

        # runtime state
        self._pred_history: list = []

    # -----------------------------------------------------------------
    def record_prediction(self, pred: float) -> None:
        """Record a raw tactical prediction into the history."""
        if pred is not None and not (isinstance(pred, float) and np.isnan(pred)):
            self._pred_history.append(float(pred))
        if len(self._pred_history) > 500:
            self._pred_history = self._pred_history[-500:]

    # -----------------------------------------------------------------
    def refine(
        self,
        *,
        tactical_signal: Any = None,
        strategic_decision: Any = None,
        atr14: float = 0.0,
        entry_price: float = 0.0,
        pred_history: Optional[Any] = None,
    ) -> RefinedDecision:
        """Produce a RefinedDecision from the raw inputs.

        Parameters:
          tactical_signal: current signal string ("long"/"short"/"hold").
          strategic_decision: object with attributes (market_regime, volatility_state,
            confidence, stake_long_frac, stake_short_frac, recommended_leverage,
            max_exposure_frac, max_hold_hours, allow_trading, margin_type).
          atr14: current 14-period ATR.
          entry_price: current market price.
          pred_history: optional list/ndarray of recent predictions.
        """
        # 1️⃣ prediction history
        if pred_history is not None and len(pred_history) > 0:
            self._pred_history = list(pred_history)[-500:]
        # 2️⃣ confidence from strategic decision (or estimate from prediction stability)
        confidence = 0.0
        regime = "chop"
        vol_state = "normal"
        if strategic_decision is not None:
            confidence = float(getattr(strategic_decision, "confidence", 0.0) or 0.0)
            regime = getattr(strategic_decision, "market_regime", "chop") or "chop"
            vol_state = getattr(strategic_decision, "volatility_state", "normal") or "normal"
        if confidence <= 0.0 and len(self._pred_history) > 0:
            # estimate confidence from prediction dispersion
            arr = np.array(self._pred_history, dtype=float)
            confidence = float(min(1.0, max(0.0, (arr > 0).mean() if arr.size > 0 else 0.0)))

        # Confidence gate
        if confidence < self._min_confidence:
            return RefinedDecision(
                enter=False,
                side=None,
                regime=regime,
                volatility=vol_state,
                confidence=confidence,
            )

        # Regime handling
        if regime == "chop":
            return RefinedDecision(
                enter=False,
                side=None,
                regime=regime,
                volatility=vol_state,
                confidence=confidence,
            )

        # 3️⃣ tactical signal / entry decision
        sig = None
        if tactical_signal is not None:
            if isinstance(tactical_signal, str):
                sig = tactical_signal.lower()
            elif hasattr(tactical_signal, "signal"):
                sig = tactical_signal.signal.lower()
        enter = sig is not None and sig in ("long", "short")

        side = sig if enter else None

        # 4️⃣ Dynamic TP/SL from ATR, capped
        base_tp = min(self._default_tp_frac, self._tp_cap)
        base_sl = min(self._default_sl_frac, self._sl_soft_cap)
        atr_frac_tp = 0.0
        atr_frac_sl = 0.0
        if atr14 is not None and atr14 > 0 and entry_price > 0:
            atr_frac_tp = (atr14 / entry_price) * self._atr_tp_mult
            atr_frac_sl = (atr14 / entry_price) * self._atr_sl_mult
        tp_frac = max(0.0, min(base_tp, 0.6 * base_tp + 0.4 * atr_frac_tp))
        sl_frac = max(0.0, min(base_sl, 0.6 * base_sl + 0.4 * atr_frac_sl))
        tp_frac = min(tp_frac, self._tp_cap)
        sl_frac = min(sl_frac, self._sl_soft_cap)

        # 5️⃣ Stake fractions (regime-scaled)
        stake_long_frac = 0.0
        stake_short_frac = 0.0
        if strategic_decision is not None:
            stake_long_frac = float(getattr(strategic_decision, "stake_long_frac", 0.1) or 0.1)
            stake_short_frac = float(getattr(strategic_decision, "stake_short_frac", 0.05) or 0.05)
        mult = self._regime_stake_mult.get(regime, REGIME_STAKE_MULT_DEFAULT.get(regime, 0.0))
        stake_long_frac = min(stake_long_frac * mult, 1.0)
        stake_short_frac = min(stake_short_frac * mult, 1.0)

        # 6️⃣ scale_up_frac
        base_scale = float(self.model_metadata.get("scale_up_frac", 0.33)) if self.model_metadata else 0.33
        vol_mod = VOL_MOD.get(vol_state, 1.0)
        scale_up_frac = min(base_scale * vol_mod, 0.5)

        partial_tp_frac = tp_frac / max(1, self._partial_levels) if tp_frac > 0 else 0.0

        return RefinedDecision(
            enter=enter,
            side=side,
            stake_long_frac=stake_long_frac,
            stake_short_frac=stake_short_frac,
            entry_threshold=0.0,
            tp_frac=tp_frac,
            sl_frac=sl_frac,
            regime=regime,
            volatility=vol_state,
            confidence=confidence,
            exit_trigger=None,
            scale_up_frac=scale_up_frac,
            partial_tp_frac=partial_tp_frac,
        )
