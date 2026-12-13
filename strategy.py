"""
Model-Driven Strategy logic for Bitcoin Trading Bot.
Combines tactical (15m) signals with model-driven meta-parameters.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import json
from collections import deque
import time
import signal
import logging
from types import SimpleNamespace

logger = logging.getLogger(__name__)

import config as _config
from config import (
    ABSOLUTE_THRESHOLD,
    STAKE_LONG_FRAC_DEFAULT, STAKE_SHORT_FRAC_DEFAULT,
    STOP_LOSS_FRAC_DEFAULT, TAKE_PROFIT_FRAC_DEFAULT,
    MAX_HOLD_HOURS_DEFAULT, LEVERAGE_DEFAULT,
    SYMBOL, TACTICAL_TF,
    FEATURE_CACHE_TTL,
    ADAPTIVE_THRESHOLD_ENABLED, ADAPTIVE_LOOKBACK, ADAPTIVE_QUANTILE,
    ADAPTIVE_MIN_THRESHOLD, ADAPTIVE_MAX_THRESHOLD,
    ADAPTIVE_LIQ_ENABLED, ADAPTIVE_LIQ_LOOKBACK, ADAPTIVE_LIQ_QUANTILE,
    ADAPTIVE_LIQ_MIN_USD, ADAPTIVE_LIQ_MAX_USD,
    ADAPTIVE_LIQ_COOLDOWN_MIN,
    ADAPTIVE_TRAIL_UPDATE_ENABLED, ADAPTIVE_TRAIL_UPDATE_LOOKBACK,
    ADAPTIVE_TRAIL_UPDATE_QUANTILE, ADAPTIVE_TRAIL_UPDATE_MULT,
    ADAPTIVE_TRAIL_UPDATE_MIN, ADAPTIVE_TRAIL_UPDATE_MAX,
    TRAILING_STOP_ENABLED, TRAILING_ATR_MULT, TRAILING_BREAKEVEN_MULT,
    TRAILING_MIN_DISTANCE_ATR_MULT, TRAILING_CHANDELIER_ENABLED, TRAILING_CHANDELIER_MULT,
    GATE_EXTREME_VOL, EXTREME_VOL_RATIO,
    SCALING_ENABLED, MAX_SCALE_COUNT, SCALE_CONFIRM_BARS, SCALE_STAKE_FRAC,
    PARTIAL_EXIT_ENABLED, PARTIAL_EXIT_FRACTION, REVERSAL_FULL_CLOSE_STREAK,
    TRADE_COOLDOWN_ENABLED, TRADE_COOLDOWN_MINUTES,
    MIN_TREES,
    DYNAMIC_SIZING_ENABLED, DYNAMIC_SIZING_ABS_VOL_THRESHOLD,
    DYNAMIC_SIZING_MIN_FRAC, DYNAMIC_SIZING_MAX_FRAC,
    LIQ_ENTRY_SPREAD_BPS, LIQ_ENTRY_MIN_DEPTH_USD, LIQ_ENTRY_MAX_VANISH_PCT,
    LIQ_ENTRY_MIN_INTENSITY_USD, LIQ_IMBALANCE_ENABLED, LIQ_IMBALANCE_THRESHOLD,
    LIQ_FUNDING_ENABLED, LIQ_FUNDING_THRESHOLD_BPS,
    COST_TRACKING_ENABLED, COST_STAKE_POWER_ADJUST, COST_STAKE_POWER_MIN,
    COST_STAKE_POWER_MAX, COST_SLIPPAGE_TOD_ENABLED, COST_SLIPPAGE_TOD_WINDOWS,
    CIRCUIT_BREAKER_ENABLED, CIRCUIT_BREAKER_MAX_DAILY_LOSS_PCT,
    CIRCUIT_BREAKER_MAX_CONSECUTIVE_LOSSES, CIRCUIT_BREAKER_COOLDOWN_HOURS,
    CIRCUIT_BREAKER_MAX_DRAWDOWN_PCT,
    ABSOLUTE_THRESHOLD_SHORT, ADAPTIVE_MIN_THRESHOLD, ADAPTIVE_MAX_THRESHOLD,
    LIQ_EXIT_ADAPTIVE_QUANTILE, LIQ_EXIT_ADAPTIVE_MIN_USD, LIQ_EXIT_ADAPTIVE_MAX_USD,
    LIQ_EXIT_GRACE_PERIOD_MIN, LIQ_EXIT_TREND_RELAX_ENABLED, LIQ_EXIT_TREND_RELAX_MULT,
    TREND_FILTER_ENABLED, TREND_FILTER_EMA_PERIOD, TREND_FILTER_REQUIRE_ALIGNMENT,
    DRIFT_DETECT_PSI_THRESHOLD, MIN_PREDICTION_MAGNITUDE, PERFORMANCE_DECAY_WIN_RATE,
    CONFIRM_15M_ENABLED, CONFIRM_15M_TF, CONFIRM_15M_LIMIT, CONFIRM_15M_RSI_PERIOD,
    CONFIRM_15M_RSI_MIN_LONG, CONFIRM_15M_RSI_MAX_LONG, CONFIRM_15M_RSI_MIN_SHORT,
    CONFIRM_15M_RSI_MAX_SHORT, CONFIRM_15M_VOLUME_MIN_ZSCORE, CONFIRM_15M_MOMENTUM_MIN,
    CONFIRM_15M_RSI_MAX_LONG_TREND, CONFIRM_15M_RSI_MIN_SHORT_TREND,
    is_testnet_env,
)
from logger import log_info, log_debug, log_warning, log_error, log_trade_entry, log_trade_exit, log_equity, log_cost_summary, log_edge_summary
from model import CatBoostModel, rolling_tactical_predict, META_PARAM_BOUNDS, _clamp_float
from data import (make_features_df, make_labels_df,
                  adaptive_threshold, adaptive_liquidity_threshold, adaptive_trailing_threshold,
                  adaptive_vol_threshold, adaptive_spread_threshold, adaptive_depth_threshold,
                  compute_atr_from_klines, compute_vol_ratio_from_klines,
                  compute_rsi, compute_momentum, compute_volume_zscore,
                  classify_vol_state, classify_abs_vol_state)
from param_adaptor import ParameterAdaptor
from decision_model import DecisionModel, RefinedDecision


# ── Market Structure Drift Detection ────────────────────────────────────────
# Detects when the underlying market structure has shifted enough to invalidate the
# frozen full-history tactical model. When drift exceeds thresholds, the bot
# automatically retrains on the recent window so signals recover.
class DriftDetector:
    """Lightweight detector for market structure shifts that invalidate the frozen full-history tactical model."""
    
    def __init__(self, feature_cols: Optional[List[str]] = None):
        self.feature_cols = feature_cols or []
        self.feature_buffer = deque(maxlen=600)   # recent feature rows per iteration
        self.pred_buffer = deque(maxlen=200)      # recent predictions
        self.trade_buffer = deque(maxlen=200)     # recent closed trades (pnl sign)
        self.drift_count = 0
    
    @property
    def current_window(self):
        return pd.DataFrame()
    
    def reset(self):
        """Clear all buffers after a retrain so drift must re-accumulate."""
        self.feature_buffer.clear()
        self.pred_buffer.clear()
        self.trade_buffer.clear()
        self.drift_count = 0
    
    def update(self, row: pd.Series, pred: float):
        """Append latest row features and prediction to buffers."""
        # `row` is a pandas Series (one feature row); Series has .index, not .columns.
        row_index = row.index
        feats_row = {f: row.get(f, 0) for f in self.feature_cols if f in row_index}
        self.feature_buffer.append(feats_row)
        self.pred_buffer.append(pred)
    
    def check_drift(self, rolling_trades=None, psi_threshold=None,
                    pred_mag_min=None, perf_decay_win_rate=None) -> bool:
        """Return True if any drift threshold is exceeded.

        Optional adapted thresholds override the config constants; when None,
        the module-level config constants are used (preserving legacy behavior).
        """
        self.drift_count = 0
        if len(self.pred_buffer) < 10 or len(self.feature_buffer) < 50:
            return False

        # Use adapted thresholds if provided, else fallback to config constants
        if psi_threshold is None:
            psi_threshold = DRIFT_DETECT_PSI_THRESHOLD
        if pred_mag_min is None:
            pred_mag_min = MIN_PREDICTION_MAGNITUDE
        if perf_decay_win_rate is None:
            perf_decay_win_rate = PERFORMANCE_DECAY_WIN_RATE
        
        # 1. Feature distribution shift (PSI-like): compare most recent 100 rows vs previous 200
        if len(self.feature_buffer) >= 300:
            recent_features = pd.DataFrame(list(self.feature_buffer)[-100:])
            prior_features = pd.DataFrame(list(self.feature_buffer)[-200:-100])
            
            psi_total = 0.0
            for feat in list(self.feature_cols)[:8]:  # top 8 numeric features
                if feat not in prior_features.columns or feat not in recent_features.columns:
                    continue
                ref = prior_features[feat].fillna(0)
                tgt = recent_features[feat].fillna(0)
                if len(ref) == 0 or len(tgt) == 0:
                    continue
                breakpoints = np.unique(np.percentile(ref, np.linspace(0, 100, 11)))
                psi = 0.0
                for b in breakpoints:
                    target_prop = float((tgt <= b).mean())
                    reference_prop = float((ref <= b).mean())
                    if target_prop > 0 and reference_prop > 0:
                        psi += (target_prop - reference_prop) * np.log(target_prop / reference_prop)
                psi_total += abs(psi)
            
            if psi_total > psi_threshold:
                self.drift_count += 1
                log_debug(f"Drift detected (feature PSI total={psi_total:.3f})")
        
        # 2. Prediction magnitude decay (compression toward zero)
        if len(self.pred_buffer) >= 20:
            recent_preds = list(self.pred_buffer)[-20:]
            mean_abs = float(np.mean([abs(p) for p in recent_preds]))
            if mean_abs < pred_mag_min:
                self.drift_count += 1
                log_debug(f"Prediction compression: mean |pred|={mean_abs:.6f}")
        
        # 3. Performance decay (rolling win rate)
        if rolling_trades and len(rolling_trades) >= 20:
            recent_trades = rolling_trades[-20:]
            wins = sum(1 for t in recent_trades if t.get('pnl', 0) > 0)
            win_rate = wins / len(recent_trades)
            if win_rate < perf_decay_win_rate * 0.7:
                self.drift_count += 1
                log_debug(f"Performance decay: win_rate={win_rate:.3f}")
                log_debug(f"Performance decay: win_rate={win_rate:.3f}")
        
        return self.drift_count > 0


# ── Flag Reader (runtime overrides → injected cfg → module config) ─────
RUNTIME_OVERRIDES_PATH = Path(__file__).parent / "runtime_overrides.json"
_RUNTIME_OVERRIDES: Dict[str, Any] = {}
_RUNTIME_OVERRIDES_MTIME: float = 0.0


def reload_runtime_overrides(path: Path = RUNTIME_OVERRIDES_PATH) -> bool:
    """Refresh live-tunable flags from a JSON file (e.g. runtime_overrides.json).

    Call this repeatedly (the live loop does, each iteration); it only re-parses
    the file when mtime actually changes. Values are applied to every _cfg_flag()
    read, letting flags like LIQ_EXIT_SPREAD_BPS be tuned on a running bot
    without restart. Fail-open: a missing file, corrupt JSON, or non-dict content
    leaves the previous overrides unchanged and returns False (never halts).

    Returns:
        True if overrides were (re)loaded, False if the file was missing,
        unchanged, or unparsable.
    """
    global _RUNTIME_OVERRIDES_MTIME
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    if mtime == _RUNTIME_OVERRIDES_MTIME:
        return False
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        log_warning(
            f"Runtime overrides file unparsable ({path}): {exc}; keeping previous overrides"
        )
        _RUNTIME_OVERRIDES_MTIME = mtime  # don't re-parse the same broken file every tick
        return False
    if not isinstance(data, dict):
        log_warning(
            f"Runtime overrides file {path}: expected JSON object, got {type(data).__name__}; "
            "keeping previous overrides"
        )
        _RUNTIME_OVERRIDES_MTIME = mtime
        return False
    _RUNTIME_OVERRIDES.update(data)
    _RUNTIME_OVERRIDES_MTIME = mtime
    log_info(f"Runtime overrides loaded from {path}: {_RUNTIME_OVERRIDES}")
    return True


# Import _cfg_flag from config to avoid circular imports
from config import _cfg_flag, _RUNTIME_OVERRIDES

# ── Signal Conversion ───────────────────────────────────────────────────
def prediction_to_signal(
    pred: float,
    threshold: float = ABSOLUTE_THRESHOLD,
    short_threshold: float = None,
    trend_direction: str = "neutral"  # "up", "down", "neutral"
) -> str:
    """Convert tactical prediction to trading signal with optional trend filter.

    Args:
        pred: Model prediction
        threshold: Threshold for long signals
        short_threshold: Threshold for short signals (defaults to threshold)
        trend_direction: "up", "down", or "neutral" - if trend filter enabled,
                         only signals aligned with trend are allowed
    """
    if short_threshold is None:
        short_threshold = threshold

    if np.isnan(pred):
        return "hold"

    # Apply trend filter BEFORE threshold check so strong counter-trend
    # signals are actually blocked (Fix #1: was returning early before trend check)
    if trend_direction == "up" and pred <= 0:
        log_debug(f"[TREND BLOCK] trend=up blocking short pred={pred:+.6f}")
        return "hold"  # Block shorts in uptrend
    if trend_direction == "down" and pred >= 0:
        log_debug(f"[TREND BLOCK] trend=down blocking long pred={pred:+.6f}")
        return "hold"  # Block longs in downtrend

    # Check threshold after trend alignment
    if pred > threshold:
        return "long"
    if pred < -short_threshold:
        return "short"

    return "hold"


# ── Default Meta-Parameters ─────────────────────────────────────────────
DEFAULT_META = {
    "stake_long_frac": STAKE_LONG_FRAC_DEFAULT,
    "stake_short_frac": STAKE_SHORT_FRAC_DEFAULT,
    "stop_loss_frac": STOP_LOSS_FRAC_DEFAULT,
    "take_profit_frac": TAKE_PROFIT_FRAC_DEFAULT,
    "max_hold_hours": MAX_HOLD_HOURS_DEFAULT,
    "recommended_leverage": LEVERAGE_DEFAULT,
    "regime": "trend",
}


# ── DualMLStrategy Class ────────────────────────────────────────────────
class DualMLStrategy:
    """
    Single-ML Strategy:
    - Tactical ML (1h): Entry/exit signals via walk-forward prediction
    - Meta-parameters computed heuristically from regime/volatility (no strategic model)
    """

    def __init__(
        self,
        broker: Any,  # BinanceBroker or MockBroker
        config: Any = None,
        tactical_model: Optional[CatBoostModel] = None,
        feature_cols: Optional[List[str]] = None,
        tactical_tf_cfg: Any = None,
        model_dir: Optional[str] = None,
        liquidity_monitor: Any = None,
    ):
        self.broker = broker
        self.config = config
        self.liquidity_monitor = liquidity_monitor

        # Models (tactical only)
        self.tactical_model = tactical_model
        self.model_dir = model_dir
        self._last_saved_at = {
            mt: (getattr(m, "metadata", {}) or {}).get("saved_at")
            for mt, m in (("tactical", tactical_model),)
            if m is not None
        }

        # Feature columns
        self.feature_cols = feature_cols or []

        # Timeframe configs (for walk-forward window sizes)
        self.tactical_tf_cfg = tactical_tf_cfg

        # State
        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time: Optional[datetime] = None
        self.current_meta = DEFAULT_META.copy()
        self.current_trade: Optional[Dict] = None

        # Phase 2 adaptive threshold state
        self.pred_history: List[float] = []
        self._last_tactical_pred: float = 0.0
        self._nan_pred_count: int = 0  # Track consecutive NaN predictions

        # Adaptive liquidity threshold state
        self.trade_intensity_history: List[float] = []
        self._last_liq_exit_time: Optional[datetime] = None

        # Adaptive trailing SL update threshold state
        self.atr_history: List[float] = []

        # Adaptive extreme volatility threshold state
        self.vol_ratio_history: List[float] = []

        # Market structure drift detection state
        self._drift = DriftDetector(feature_cols)
        self._rolling_trades: List[Dict] = []

        # Adaptive spread/depth threshold state
        self.spread_history: List[float] = []
        self.depth_history: List[float] = []

        # ── Dynamic Parameter Adaptor ──
        # Dynamically adapts key parameters based on observed market conditions
        # and model behavior, with hard safety bounds.
        self._param_adaptor = ParameterAdaptor(self)


        # ── DecisionModel: model-centric parameter replacement ──
        model_meta = getattr(tactical_model, "metadata", None) if tactical_model is not None else {}
        self.decision_model = DecisionModel(
            model_metadata=model_meta or {},
            tf_cfg=tactical_tf_cfg,
        )

        # Refined decision state (from DecisionModel)
        self._last_refined_decision: Optional[RefinedDecision] = None
        self._last_exit_trigger: Optional[str] = None
        self.scale_up_frac: float = 0.0

        # Phase 2/3 state (mirrors MockBroker in simulate.py)
        self.trail_extreme = 0.0
        self.scale_count = 0
        self.same_dir_streak = 0
        self.reversal_streak = 0
        self.last_entry_time: Optional[datetime] = None

        # Partial exit tracking (R-multiple based profit taking)
        self._partial_exits_hit: int = 0           # Number of R-levels taken (0, 1, 2, 3)
        self._next_partial_r_level: int = 1        # Next R-level to target (1, 2, 3)

        # Phase 1 feature-frame cache: {timeframe_key: (cached_at, df_feat, last_ts)}
        self._feature_cache: Dict[str, Tuple[float, Any, Any]] = {}
        self._last_atr14: float = 0.0
        self._initial_qty: float = 0.0

        # Hybrid trailing SL/TP sync state (exchange-side order prices)
        self._last_synced_sl_price: Optional[float] = None
        self._last_synced_tp_price: Optional[float] = None
        self._last_sl_update_ts: float = 0.0

        # Cost tracking for Cost-to-Edge optimization
        self._cost_history: List[Dict] = []           # Track realized costs per trade
        self._recent_cost_ratios: List[float] = []    # Track cost/edge ratios
        self._slippage_tod_history: Dict[str, List[float]] = {}  # slippage by time window

        # Circuit breaker state
        self._daily_pnl: float = 0.0                  # Track daily PnL
        self._daily_start_equity: float = 0.0         # Equity at start of day
        self._last_day: int = 0                       # Track day rollover
        self._consecutive_losses: int = 0             # Track consecutive losing trades
        self._circuit_breaker_triggered: bool = False # Whether circuit breaker is active
        self._circuit_breaker_trigger_time: Optional[datetime] = None  # When triggered
        self._circuit_breaker_reason: str = ""        # Reason for trigger
        self._max_equity_seen: float = 0.0            # Track peak equity for drawdown

        # Phase 2: rolling raw prediction history (for retrain cadence only)

        # Threshold
        self.threshold = getattr(config, 'ABSOLUTE_THRESHOLD', ABSOLUTE_THRESHOLD) if config else ABSOLUTE_THRESHOLD

        # Walk-forward retraining (read dynamically from config in _live_iteration)
        self.candles_since_retrain = 0
        self.model_refresh_every = getattr(config, 'MODEL_REFRESH_EVERY', 50) if config else 50

    def seed_trade_intensity_history(self, initial_intensity: float, num_samples: int = 50) -> None:
        """Seed the trade_intensity_history with an estimated initial value.
        
        This gives the adaptive liquidity threshold a sensible starting point
        instead of using the hardcoded fallback during warmup.
        
        Args:
            initial_intensity: Estimated trade intensity in USD/s from recent market data
            num_samples: Number of history samples to pre-populate (default 50)
        """
        if initial_intensity is None or initial_intensity <= 0:
            log_warning("Invalid initial trade intensity, skipping history seeding")
            return
        
        # Clamp to configured bounds
        min_usd = float(_cfg_flag("ADAPTIVE_LIQ_MIN_USD", 5000.0, self.config))
        max_usd = float(_cfg_flag("ADAPTIVE_LIQ_MAX_USD", 50000.0, self.config))
        clamped = max(min_usd, min(max_usd, initial_intensity))
        
        # Pre-populate history with the clamped value
        # Use slightly varied values to avoid percentile calculation issues
        import random
        self.trade_intensity_history = [
            clamped * (1 + random.uniform(-0.05, 0.05)) 
            for _ in range(num_samples)
        ]
        
        log_info(
            f"[LIQUIDITY INIT] Seeded trade_intensity_history with {num_samples} samples "
            f"around {clamped:.0f} USD/s (raw={initial_intensity:.0f}, bounds=[{min_usd:.0f}, {max_usd:.0f}])"
        )

    def seed_atr_history(self, df_klines: pd.DataFrame, num_samples: int = 50) -> None:
        """Seed the atr_history with ATR values computed from historical klines.
        
        This gives the adaptive trailing update threshold a realistic starting point
        instead of using the hardcoded fallback during warmup.
        
        Args:
            df_klines: DataFrame with OHLCV columns (high, low, close)
            num_samples: Number of history samples to pre-populate (default 50)
        """
        if df_klines is None or len(df_klines) < 20:
            log_warning("Insufficient klines data for ATR history seeding")
            return
        
        # Compute ATR from klines
        atr_series = compute_atr_from_klines(df_klines, period=14)
        if atr_series is None or len(atr_series) == 0 or atr_series.dropna().empty:
            log_warning("ATR computation failed, skipping history seeding")
            return
        
        # Get recent valid ATR values
        valid_atr = atr_series.dropna().tail(min(num_samples, len(atr_series.dropna())))
        if len(valid_atr) < 5:
            log_warning(f"Only {len(valid_atr)} valid ATR values, need at least 5")
            return
        
        # Store raw ATR values (adaptive_trailing_threshold handles min/max internally)
        # Add slight variation to avoid percentile edge cases
        import random
        self.atr_history = [
            float(val * (1 + random.uniform(-0.02, 0.02))) 
            for val in valid_atr
        ]
        
        log_info(
            f"[ATR INIT] Seeded atr_history with {len(self.atr_history)} samples "
            f"median={valid_atr.median():.2f} (raw median={atr_series.dropna().median():.2f})"
        )

    def seed_vol_history(self, df_klines: pd.DataFrame, num_samples: int = 50) -> None:
        """Seed the vol_ratio_history with values computed from historical klines.
        
        This gives the adaptive extreme volatility threshold a realistic starting point
        instead of using the hardcoded fallback during warmup.
        
        Args:
            df_klines: DataFrame with OHLCV columns (high, low, close)
            num_samples: Number of history samples to pre-populate (default 50)
        """
        if df_klines is None or len(df_klines) < 60:  # Need at least long_window (48) + 1
            log_warning("Insufficient klines data for vol_ratio history seeding")
            return
        
        # Compute vol_ratio from klines using sliding windows
        close = df_klines["close"]
        log_ret = np.log(close / close.shift(1))
        
        short_window = 12
        long_window = 48
        
        # Calculate rolling vol_ratio for each point
        vol_short = log_ret.rolling(short_window).std()
        vol_long = log_ret.rolling(long_window).std()
        vol_ratio_series = vol_short / vol_long.replace(0, np.nan)
        
        # Get recent valid values
        valid_ratios = vol_ratio_series.dropna().tail(min(num_samples, len(vol_ratio_series.dropna())))
        if len(valid_ratios) < 5:
            log_warning(f"Only {len(valid_ratios)} valid vol_ratio values, need at least 5")
            return
        
        # Store with slight variation to avoid percentile edge cases
        import random
        self.vol_ratio_history = [
            float(val * (1 + random.uniform(-0.02, 0.02))) 
            for val in valid_ratios
        ]
        
        log_info(
            f"[VOL INIT] Seeded vol_ratio_history with {len(self.vol_ratio_history)} samples "
            f"median={valid_ratios.median():.3f} (raw median={vol_ratio_series.dropna().median():.3f})"
        )

    def seed_spread_depth_history(self, num_samples: int = 20) -> None:
        """Seed spread/depth history by fetching orderbook snapshots via REST.
        
        This gives the adaptive liquidity gate thresholds realistic starting points
        instead of using hardcoded fallbacks during warmup.
        
        Args:
            num_samples: Number of snapshots to fetch (default 20)
        """
        try:
            from orderbook import _fetch_snapshot_rest
        except ImportError:
            log_warning("Orderbook module not available, skipping spread/depth seeding")
            return
        
        spreads = []
        depths = []
        
        for i in range(num_samples):
            snap = _fetch_snapshot_rest(timeout=5.0)
            if snap is None:
                continue
            
            try:
                bids = snap.get("bids", [])
                asks = snap.get("asks", [])
                if not bids or not asks:
                    continue
                
                best_bid = float(bids[0][0])
                best_ask = float(asks[0][0])
                mid = (best_bid + best_ask) / 2.0
                spread_bps = (best_ask - best_bid) / mid * 10000.0
                
                # Calculate depth within 50 bps
                depth_span = mid * 50.0 / 10000.0
                depth_bid = sum(float(p) * float(q) for p, q in bids if float(p) >= mid - depth_span)
                depth_ask = sum(float(p) * float(q) for p, q in asks if float(p) <= mid + depth_span)
                depth_total = depth_bid + depth_ask
                
                if spread_bps > 0 and depth_total > 0:
                    spreads.append(spread_bps)
                    depths.append(depth_total)
                    
            except Exception as e:
                log_debug(f"Failed to parse snapshot {i}: {e}")
                continue
            
            # Small delay between requests
            import time
            time.sleep(0.1)
        
        if len(spreads) < 5 or len(depths) < 5:
            log_warning(f"Only {len(spreads)} spread / {len(depths)} depth samples, need at least 5 each")
            return
        
        # Store with slight variation
        import random
        self.spread_history = [
            float(val * (1 + random.uniform(-0.01, 0.01))) 
            for val in spreads
        ]
        self.depth_history = [
            float(val * (1 + random.uniform(-0.02, 0.02))) 
            for val in depths
        ]
        
        log_info(
            f"[BOOK INIT] Seeded spread_history ({len(self.spread_history)} samples, "
            f"median={np.median(spreads):.2f} bps) and "
            f"depth_history ({len(self.depth_history)} samples, "
            f"median={np.median(depths):.0f} USD)"
        )

    # ── Simulation Mode ────────────────────────────────────────────────
    def run_simulation(
        self,
        df_val: pd.DataFrame,
        tactical_preds: pd.Series,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Run simulation on validation data using pre-computed predictions.
        This is the primary simulation path (called from simulate.py).
        """
        log_info("Running DualMLStrategy simulation...")

        # Reset state
        self._reset_state()

        # Delegate to broker's simulation (which handles position management)
        # This method exists for interface compatibility
        # The actual simulation logic is in simulate.py's run_simulation

        trades_df = self.broker.get_trades_df() if hasattr(self.broker, 'get_trades_df') else pd.DataFrame()
        metrics = self.broker.get_metrics() if hasattr(self.broker, 'get_metrics') else {}

        return trades_df, metrics

    def _reset_state(self) -> None:
        """Reset strategy state."""
        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = None
        self.current_meta = DEFAULT_META.copy()
        self.current_trade = None
        self.candles_since_retrain = 0

        # Phase 2/3 state
        self.pred_history = []
        self.trail_extreme = 0.0
        self.scale_count = 0
        self.same_dir_streak = 0
        self.reversal_streak = 0
        self.last_entry_time = None
        self._feature_cache = {}
        self._last_atr14 = 0.0
        self._initial_qty = 0.0

        # Adaptive threshold histories (seeded at startup, not reset on simulation)
        # self.trade_intensity_history = []  # Keep seeded values
        # self.atr_history = []              # Keep seeded values
        # self.vol_ratio_history = []        # Keep seeded values
        # self.spread_history = []           # Keep seeded values
        # self.depth_history = []            # Keep seeded values

        # Hybrid trailing sync state
        self._last_synced_sl_price = None
        self._last_synced_tp_price = None
        self._last_sl_update_ts = 0.0

        # Circuit breaker state (preserve across simulations, but reset on live restart)
        # self._daily_pnl = 0.0
        # self._daily_start_equity = 0.0
        # self._last_day = 0
        # self._consecutive_losses = 0
        # self._circuit_breaker_triggered = False
        # self._circuit_breaker_trigger_time = None
        # self._circuit_breaker_reason = ""
        # self._max_equity_seen = 0.0

    def _retrain_tactical(self, df_raw: pd.DataFrame) -> None:
        """Retrain the tactical model on the recent window (mirrors walk-forward)."""
        from catboost import CatBoostRegressor
        from model import TARGET_COLUMN
        import config as cfg_module
        from strategy import _cfg_flag
        import numpy as np

        df_feat = make_features_df(df_raw, timeframe=TACTICAL_TF)
        df_lbl = make_labels_df(df_feat, timeframe=TACTICAL_TF).dropna()
        if len(df_lbl) < 100 or not self.feature_cols:
            return
        feats = [c for c in self.feature_cols if c in df_lbl.columns]
        X = df_lbl[feats].fillna(0)
        y = df_lbl[TARGET_COLUMN].fillna(0)

        # Compute sample weights for balanced regression (if enabled)
        sample_weight = None
        if _cfg_flag("TACTICAL_BALANCE_SAMPLES", True, cfg_module):
            # Split into train/val (80/20)
            n = len(X)
            n_train = int(np.floor(n * 0.8))
            y_train = y.iloc[:n_train]
            
            train_pos = (y_train > 0).sum()
            train_neg = (y_train <= 0).sum()
            total_train = len(y_train)
            
            if train_pos > 0 and train_neg > 0:
                # Compute weights: weight = total / (2 * class_count)
                pos_weight = total_train / (2 * train_pos)
                neg_weight = total_train / (2 * train_neg)
                
                # Clip weights to configured bounds
                min_w = float(_cfg_flag("TACTICAL_MIN_CLASS_WEIGHT", 0.1, cfg_module))
                max_w = float(_cfg_flag("TACTICAL_MAX_CLASS_WEIGHT", 5.0, cfg_module))
                pos_weight = float(np.clip(pos_weight, min_w, max_w))
                neg_weight = float(np.clip(neg_weight, min_w, max_w))
                
                sample_weight = np.where(y > 0, pos_weight, neg_weight).astype(float)
                pos_pct = train_pos / total_train * 100
                neg_pct = train_neg / total_train * 100
                log_debug(f"  Walk-forward retrain balance: pos={pos_pct:.1f}% ({train_pos}), neg={neg_pct:.1f}% ({train_neg})")
                log_debug(f"  Walk-forward retrain weights: pos={pos_weight:.3f}, neg={neg_weight:.3f}")

        base = CatBoostRegressor(**self.tactical_model.params)
        fit_params = {
            "X": X, "y": y,
            "verbose": False,
        }
        if sample_weight is not None:
            fit_params["sample_weight"] = sample_weight
        base.fit(**fit_params)
        n_trees = getattr(base, "tree_count_", 0)
        if n_trees < MIN_TREES:
            log_warning(
                f"Tactical retrain produced only {n_trees} tree(s) "
                f"(< {MIN_TREES}); retraining without early stopping..."
            )
            base2 = CatBoostRegressor(**self.tactical_model.params)
            base2.fit(X, y, verbose=False)
            n_trees = getattr(base2, "tree_count_", 0)
            base = base2
        self.tactical_model.model = base
        log_debug(f"Tactical model retrained on {len(df_lbl)} recent candles ({n_trees} trees)")

    def _tactical_model_is_degenerate(self) -> bool:
        """True when the loaded tactical model is a degenerate artifact.

        The frozen model can be early-stopped at iteration 0 (1 tree), which
        predicts ~constant values that never cross the threshold. When
        detected, the live loop retrains immediately instead of being blind
        for the first retrain_every candles.
        """
        model = getattr(self.tactical_model, "model", None)
        if model is None:
            return False  # handled by the model-is-None branch in the caller
        n_trees = getattr(model, "tree_count_", None)
        if n_trees is None:
            return False  # attribute unavailable -> assume healthy
        return n_trees < MIN_TREES

    # ── Live Trading Mode ──────────────────────────────────────────────
    def sync_exchange_position(self, symbol: Optional[str] = None) -> bool:
        """Adopt any open position already on the exchange at startup.

        Called once before ``run_live_loop`` begins. If a previous process
        left a position open (killed session, crash), the live bot would
        otherwise start flat and trade blindly beside it — opening a new
        (possibly opposite) position while the orphan is unmanaged. This
        mirrors the exchange position into strategy state so SL/TP,
        trailing, liquidity and manual-shutdown exits manage it instead.

        Fail-open: any query/parse error is treated as "no position" so a
        transient API hiccup never blocks startup.

        Returns:
            True  -> caller may proceed (position adopted, or account flat).
            False -> an open position exists but adoption is disabled
                     (``ADOPT_EXISTING_POSITION=False``); refuse to start.
        """
        symbol = symbol or getattr(self.broker, "symbol", "BTCUSDT")

        try:
            pos = self.broker.get_position(symbol)
        except Exception as e:
            log_warning(f"Position sync: query failed ({e}); starting flat")
            self.position = 0.0
            return True

        # Defensive parse: broker mocks / odd payloads must never crash startup.
        if pos is None:
            log_info("Position sync: no open position on exchange, starting flat")
            self.position = 0.0
            return True

        amount_raw = getattr(pos, "amount", None)
        entry_raw = getattr(pos, "entry_price", None)
        if not isinstance(amount_raw, (int, float)) or not isinstance(entry_raw, (int, float)):
            log_warning("Position sync: unparseable position payload, starting flat")
            self.position = 0.0
            return True

        amount = float(amount_raw)
        entry_price = float(entry_raw)

        if abs(amount) < 1e-9:
            log_info("Position sync: no open position on exchange, starting flat")
            self.position = 0.0
            return True

        if not _cfg_flag("ADOPT_EXISTING_POSITION", True, self.config):
            log_error(
                f"Position sync: exchange holds {amount:+.6f} {symbol} "
                f"@ {entry_price:.2f} but ADOPT_EXISTING_POSITION=False; "
                "refusing to start (close it manually or enable adoption)"
            )
            return False

        side = "long" if amount > 0 else "short"
        self.position = 1.0 if amount > 0 else -1.0
        self.entry_price = entry_price
        # Conservative: max_hold counts from adoption, not true fill time.
        self.entry_time = datetime.now()
        self._initial_qty = abs(amount)
        self.trail_extreme = entry_price
        self.last_entry_time = self.entry_time
        self.scale_count = 0
        self.same_dir_streak = 0
        self.reversal_streak = 0
        self._partial_exits_hit = 0
        self._next_partial_r_level = 1

        # Try to detect existing SL/TP from exchange (best effort)
        existing_sl = None
        existing_tp = None
        if hasattr(self.broker, "get_open_algo_orders"):
            try:
                open_orders = self.broker.get_open_algo_orders(symbol)
                for order in open_orders:
                    if order.get("type") == "STOP_MARKET" and order.get("side") == ("SELL" if side == "long" else "BUY"):
                        existing_sl = float(order.get("stopPrice", 0))
                    elif order.get("type") == "TAKE_PROFIT_MARKET" and order.get("side") == ("SELL" if side == "long" else "BUY"):
                        existing_tp = float(order.get("stopPrice", 0))
            except Exception as e:
                log_debug(f"Position sync: could not fetch open algo orders: {e}")

        # Validate position size is reasonable (not dust)
        min_qty = 1e-8
        if abs(amount) < min_qty:
            log_warning(f"Position sync: position size {abs(amount)} too small (dust), starting flat")
            self.position = 0.0
            return True

        # Rebuild a trade record so exit accounting/PnL logging works normally.
        meta = self.current_meta or DEFAULT_META.copy()
        stake_frac = meta.get(
            "stake_long_frac" if side == "long" else "stake_short_frac",
            STAKE_LONG_FRAC_DEFAULT if side == "long" else STAKE_SHORT_FRAC_DEFAULT,
        )
        self.current_trade = log_trade_entry(
            signal_time=self.entry_time,
            fill_time=self.entry_time,
            symbol=symbol,
            side=side,
            requested_price=self.entry_price,
            fill_price=self.entry_price,
            qty=abs(amount),
            stake_frac=stake_frac,
            leverage=meta.get("recommended_leverage", LEVERAGE_DEFAULT),
            stop_loss=meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT),
            take_profit=meta.get("take_profit_frac", TAKE_PROFIT_FRAC_DEFAULT),
            max_hold_hours=meta.get("max_hold_hours", MAX_HOLD_HOURS_DEFAULT),
            regime=meta.get("regime", "trend"),
            tactical_pred=self._last_tactical_pred,
            decision_meta=meta.copy(),
            equity_before=self.broker.get_equity(),
        )

        # Sync trailing state if we found existing SL/TP
        if existing_sl is not None:
            self._last_synced_sl_price = existing_sl
            if hasattr(self.broker, "_last_synced_sl_price"):
                self.broker._last_synced_sl_price = existing_sl
            log_info(f"Position sync: adopted existing SL={existing_sl:.2f}")
        if existing_tp is not None:
            self._last_synced_tp_price = existing_tp
            if hasattr(self.broker, "_last_synced_tp_price"):
                self.broker._last_synced_tp_price = existing_tp
            log_info(f"Position sync: adopted existing TP={existing_tp:.2f}")

        log_info(
            f"ADOPTED existing {side.upper()} qty={abs(amount):.6f} "
            f"entry={self.entry_price:.2f} | managing exchange position "
            f"(max_hold counts from adoption; existing SL/TP brackets reused)"
        )
        return True

    def run_live_loop(
        self,
        sleep_seconds: int = 60,
        max_iterations: Optional[int] = None,
    ) -> None:
        """
        Run live trading loop.
        Fetches data, makes predictions, executes trades.
        """
        log_info("=" * 60)
        log_info("Starting LIVE trading loop")
        log_info(f"  Sleep: {sleep_seconds}s")
        log_info("=" * 60)

        self._sleep_seconds = sleep_seconds
        self._tactical_window = getattr(self, "_tactical_window", 200)

        self._install_shutdown_signal_handlers()

        model_refresh_every = self.model_refresh_every
        iteration = 0
        while max_iterations is None or iteration < max_iterations:
            try:
                iteration += 1
                reload_runtime_overrides()
                if self.model_dir and iteration % model_refresh_every == 0:
                    self._refresh_models()
                self._live_iteration()

                summary_every = int(
                    _cfg_flag("DECISION_LOG_INTERVAL", 300, self.config)
                )
                if summary_every > 0 and iteration % summary_every == 0:
                    self._log_state_summary(iteration, sleep_seconds)
            except KeyboardInterrupt:
                log_info("Interrupted by user")
                self._close_all_positions("manual_shutdown")
                break
            except Exception as e:
                log_error(f"Live iteration error: {e}")
                log_error(f"Retrying in {sleep_seconds}s...")

            try:
                time.sleep(sleep_seconds)
            except KeyboardInterrupt:
                log_info("Interrupted by user")
                self._close_all_positions("manual_shutdown")
                break

    def _refresh_models(self) -> None:
        """Hot-swap tactic model from disk when a newer model is found.

        Training may run in a separate process; reload when the on-disk meta
        'saved_at' is newer than the model currently loaded so live trading
        picks up freshly trained models without a restart.
        """
        from model import CatBoostModel
        if not self.model_dir:
            return
        # Only refresh tactical model (strategic model was removed in Phase 1)
        # (strategic model was deprecated and eliminated — no disk artifacts,
        # no hot-swap, no mid-trade state changes).
        model_type = "tactical"
        current = getattr(self, f"{model_type}_model", None)
        if current is None:
            return
        meta_path = Path(self.model_dir) / f"model_{model_type}_meta.json"
        if not meta_path.exists():
            return
        try:
            with open(meta_path) as f:
                frozen_saved_at = json.load(f).get("saved_at")
        except (json.JSONDecodeError, OSError):
            return
        if not frozen_saved_at or frozen_saved_at == self._last_saved_at.get(model_type):
            return
        try:
            fresh = CatBoostModel(model_type=model_type, model_dir=self.model_dir)
            fresh.load()
        except Exception as e:
            log_warning(f"Hot-swap {model_type} model failed: {e}")
            return
        setattr(self, f"{model_type}_model", fresh)
        self._last_saved_at[model_type] = frozen_saved_at
        log_info(f"Hot-swapped {model_type} model (saved_at={frozen_saved_at})")
        if model_type == "tactical":
            new_feats = list((fresh.metadata or {}).get("feature_cols", []))
            if new_feats:
                self.feature_cols = new_feats
                self.candles_since_retrain = self.retrain_every

    def _install_shutdown_signal_handlers(self) -> None:
        """Close positions on SIGTERM/SIGHUP so the exchange is never left orphaned.

        ``tmux kill-session`` delivers SIGHUP and systemd stop delivers SIGTERM;
        without a handler the process dies mid-loop and leaves an open position
        that the next boot must re-adopt. Routing both signals through the same
        graceful close path as Ctrl+C keeps that invariant.
        """
        def _shutdown_handler(signum, _frame):
            log_info(f"Received signal {signum}, closing all positions")
            try:
                self._close_all_positions("manual_shutdown")
            except Exception as e:
                log_error(f"Signal shutdown close failed: {e}")
            finally:
                raise SystemExit(0)

        try:
            signal.signal(signal.SIGTERM, _shutdown_handler)
            signal.signal(signal.SIGHUP, _shutdown_handler)
        except (ValueError, OSError) as e:
            log_warning(f"Could not install shutdown signal handlers: {e}")

    def _close_all_positions(self, reason: str = "manual_shutdown") -> None:
        """Force-close any open position and cancel open orders on shutdown."""
        if self.position != 0:
            price = self.broker.get_last_price()
            if price > 0:
                try:
                    self._exit_position(reason, price, datetime.now())
                except Exception as e:
                    log_error(f"Shutdown close failed: {e}")
            else:
                log_warning(f"Shutdown: could not fetch price to close {self.position:+}")
        try:
            self.broker.cancel_open_orders()
        except Exception as e:
            log_error(f"Shutdown cancel orders failed: {e}")
        log_info("All positions closed, open orders cancelled")

    def _cached_features(self, df_raw: pd.DataFrame, timeframe: str) -> Optional[pd.DataFrame]:
        """Phase 1: TTL-cached feature-frame build.

        Reuses the previously built feature frame while it is fresh
        (FEATURE_CACHE_TTL seconds) AND the latest raw candle is unchanged.
        Live data is appended one candle at a time, so a fresh cache with the
        same last timestamp is always valid. Falls back to rebuilding.
        """
        now_ts = time.time()
        last_ts = df_raw.index[-1] if df_raw is not None and len(df_raw) > 0 else None

        cached = self._feature_cache.get(timeframe)
        if cached is not None:
            cached_at, cached_feat, cached_last = cached
            ttl = float(_cfg_flag("FEATURE_CACHE_TTL", FEATURE_CACHE_TTL, self.config))
            if (now_ts - cached_at) < ttl and cached_last == last_ts:
                return cached_feat

        df_feat = make_features_df(df_raw, timeframe=timeframe)
        if df_feat is None or len(df_feat) == 0:
            return None
        self._feature_cache[timeframe] = (now_ts, df_feat, last_ts)
        return df_feat

    def _current_threshold(self) -> float:
        """Phase 2: adaptive threshold from recent |preds| (fallback: static)."""
        if not _cfg_flag("ADAPTIVE_THRESHOLD_ENABLED", True, self.config):
            return self.threshold
        return adaptive_threshold(
            pd.Series(self.pred_history),
            lookback=int(_cfg_flag("ADAPTIVE_LOOKBACK", 200, self.config)),
            quantile=float(_cfg_flag("ADAPTIVE_QUANTILE", 0.95, self.config)),
            min_threshold=float(_cfg_flag("ADAPTIVE_MIN_THRESHOLD", 0.002, self.config)),
            max_threshold=float(_cfg_flag("ADAPTIVE_MAX_THRESHOLD", 0.02, self.config)),
            fallback=self.threshold,
        )

    def _check_circuit_breaker(self, now: datetime) -> bool:
        """Check circuit breaker conditions. Returns True if trading should continue, False if halted."""
        if not _cfg_flag("CIRCUIT_BREAKER_ENABLED", True, self.config):
            return True

        # Initialize daily tracking on first run
        current_day = now.timetuple().tm_yday
        if self._last_day == 0:
            self._last_day = current_day
            self._daily_start_equity = self.broker.get_equity()
            self._max_equity_seen = self._daily_start_equity
            self._daily_pnl = 0.0

        # Day rollover: reset daily PnL
        if current_day != self._last_day:
            self._last_day = current_day
            self._daily_start_equity = self.broker.get_equity()
            self._max_equity_seen = self._daily_start_equity
            self._daily_pnl = 0.0
            log_info(f"[CIRCUIT BREAKER] New day: reset daily PnL tracking, start_equity={self._daily_start_equity:.2f}")

        # Check cooldown period after trigger
        if self._circuit_breaker_triggered:
            if self._circuit_breaker_trigger_time is not None:
                elapsed_hours = (now - self._circuit_breaker_trigger_time).total_seconds() / 3600.0
                cooldown_hours = float(_cfg_flag("CIRCUIT_BREAKER_COOLDOWN_HOURS", 4, self.config))
                if elapsed_hours >= cooldown_hours:
                    # Cooldown expired, reset circuit breaker
                    self._circuit_breaker_triggered = False
                    self._circuit_breaker_trigger_time = None
                    self._consecutive_losses = 0
                    self._daily_pnl = 0.0
                    self._daily_start_equity = self.broker.get_equity()
                    self._max_equity_seen = self._daily_start_equity
                    log_info(f"[CIRCUIT BREAKER] Cooldown expired ({cooldown_hours:.0f}h), resuming trading")
                else:
                    log_info(f"[CIRCUIT BREAKER] Trading halted: {self._circuit_breaker_reason} (cooldown: {cooldown_hours - elapsed_hours:.1f}h remaining)")
                    return False
            else:
                return False

        # Get current equity
        current_equity = self.broker.get_equity()

        # Update max equity seen (for drawdown calculation)
        if current_equity > self._max_equity_seen:
            self._max_equity_seen = current_equity

        # 1. Max daily loss check
        max_daily_loss_pct = float(_cfg_flag("CIRCUIT_BREAKER_MAX_DAILY_LOSS_PCT", 5.0, self.config))
        if self._daily_start_equity > 0:
            daily_loss_pct = (self._daily_start_equity - current_equity) / self._daily_start_equity * 100.0
            if daily_loss_pct >= max_daily_loss_pct:
                self._trigger_circuit_breaker(f"Daily loss {daily_loss_pct:.2f}% >= {max_daily_loss_pct:.1f}%")
                return False

        # 2. Max drawdown check (from peak equity)
        max_drawdown_pct = float(_cfg_flag("CIRCUIT_BREAKER_MAX_DRAWDOWN_PCT", 10.0, self.config))
        if self._max_equity_seen > 0:
            drawdown_pct = (self._max_equity_seen - current_equity) / self._max_equity_seen * 100.0
            if drawdown_pct >= max_drawdown_pct:
                self._trigger_circuit_breaker(f"Max drawdown {drawdown_pct:.2f}% >= {max_drawdown_pct:.1f}%")
                return False

        # 3. Consecutive losses check
        max_consecutive = int(_cfg_flag("CIRCUIT_BREAKER_MAX_CONSECUTIVE_LOSSES", 3, self.config))
        if self._consecutive_losses >= max_consecutive:
            self._trigger_circuit_breaker(f"Consecutive losses {self._consecutive_losses} >= {max_consecutive}")
            return False

        return True

    def _trigger_circuit_breaker(self, reason: str) -> None:
        """Trigger the circuit breaker, halting all trading."""
        self._circuit_breaker_triggered = True
        self._circuit_breaker_trigger_time = datetime.now()
        self._circuit_breaker_reason = reason
        log_warning(f"[CIRCUIT BREAKER TRIGGERED] {reason} - Trading halted for {_cfg_flag('CIRCUIT_BREAKER_COOLDOWN_HOURS', 4, self.config)} hours")

        # Close any open position immediately
        if self.position != 0:
            current_price = self.broker.get_last_price()
            if current_price > 0:
                self._exit_position("circuit_breaker", current_price, datetime.now())

    def _apply_decision_model(
        self,
        last_row: pd.Series,
        tactical_pred: float,
        trend_direction: str = "neutral",
        threshold: float = 0.0,
    ) -> Optional[RefinedDecision]:
        """
        Model-centric meta-parameter computation (replaces _update_meta_params_heuristic).

        Uses the DecisionModel to derive regime, stake/TP/SL fractions, leverage,
        and max_hold from market features. Falls back to the heuristic if no
        DecisionModel is configured or if refinement fails.

        Fix: Suppress weak_reversal exit when position is trend-aligned AND
        prediction magnitude is below threshold (noise). This prevents
        premature exits on trend-aligned trades due to brief prediction flips.
        """
        if self.decision_model is not None:
            # Build a features dict from the latest candle row
            features = {
                "vol_12": float(last_row.get("vol_12", 0.0) or 0.0),
                "vol_48": float(last_row.get("vol_48", 0.0) or 0.0),
                "atr14": float(last_row.get("atr14", 0.0) or 0.0),
                "ema_20": float(last_row.get("ema_20", 0.0) or 0.0),
                "ema_100": float(last_row.get("ema_100", 0.0) or 0.0),
                "abs_vol_ratio": float(last_row.get("abs_vol_ratio", 1.0) or 1.0),
                "close": float(last_row.get("close", 1.0) or 1.0),
            }
            try:
                self.decision_model.record_prediction(tactical_pred)
                refined = self.decision_model.refine(
                    features=features,
                    tactical_pred=tactical_pred,
                    current_regime=self.current_meta.get("regime", "chop"),
                    abs_vol_ratio=features["abs_vol_ratio"],
                    position=self.position,
                )
                if refined is not None:
                    # ── Fix: Suppress weak_reversal on trend-aligned noise ──
                    # If position is trend-aligned (short in downtrend, long in uptrend)
                    # and the prediction flipped but is BELOW threshold (noise),
                    # don't trigger weak_reversal exit. Let trailing stop handle it.
                    if (
                        refined.exit_trigger == "weak_reversal"
                        and self.position != 0
                        and threshold > 0
                        and abs(tactical_pred) < threshold
                    ):
                        pos_sign = 1.0 if self.position > 0 else -1.0
                        trend_sign = 1.0 if trend_direction == "up" else (-1.0 if trend_direction == "down" else 0.0)
                        # Position aligned with trend: don't exit on noise
                        if pos_sign == trend_sign and trend_sign != 0.0:
                            log_debug(
                                f"[WEAK_REV SUPPRESSED] pos={self.position:+.0f} trend={trend_direction} "
                                f"pred={tactical_pred:+.6f} thr={threshold:.6f} | "
                                f"noise flip on trend-aligned trade, letting trailing stop handle"
                            )
                            refined.exit_trigger = None
                            refined.exit_action = "hold"
                            refined.exit_frac = 1.0
                    # ──────────────────────────────────────────────────────

                    # Apply model-derived meta params
                    if refined.tp_frac > 0 and refined.sl_frac > 0:
                        self.current_meta["take_profit_frac"] = refined.tp_frac
                        self.current_meta["stop_loss_frac"] = refined.sl_frac
                    if refined.stake_long_frac > 0:
                        self.current_meta["stake_long_frac"] = refined.stake_long_frac
                    if refined.stake_short_frac > 0:
                        self.current_meta["stake_short_frac"] = refined.stake_short_frac
                    # Freeze max_hold_hours at entry/adoption: only update when flat
                    # (position == 0) so we don't reset it from current regime during trade
                    if refined.max_hold_hours > 0 and self.position == 0:
                        self.current_meta["max_hold_hours"] = refined.max_hold_hours
                    if refined.recommended_leverage > 0:
                        self.current_meta["recommended_leverage"] = refined.recommended_leverage
                    if refined.max_exposure_frac > 0:
                        self.current_meta["max_exposure_frac"] = refined.max_exposure_frac
                    self.current_meta["regime"] = refined.regime
                    self.current_meta["volatility"] = refined.volatility
                    self.current_meta["allow_trading"] = refined.allow_trading
                    # Apply model-decided scale-up fraction
                    self.scale_up_frac = float(refined.scale_up_frac or 0.0)
                    self.current_meta["scale_up_frac"] = self.scale_up_frac
                    self.current_meta["margin_type"] = refined.margin_type
                    self.current_meta["model_side"] = refined.side
                    # Store model confidence for entry/exit gating
                    self.current_meta["model_confidence"] = refined.confidence
                    # Store refined decision for exit logic
                    self._last_refined_decision = refined
                    self._last_exit_trigger = refined.exit_trigger
                    log_info(
                        f"DECISION_MODEL: regime={refined.regime} vol={refined.volatility} "
                        f"tp={refined.tp_frac:.2%} sl={refined.sl_frac:.2%} "
                        f"stake={refined.stake_long_frac:.2%} conf={refined.confidence:.2f} "
                        f"exit_action={refined.exit_action} exit_frac={refined.exit_frac} "
                        f"trigger={refined.exit_trigger}"
                    )
                    return refined
            except Exception as e:
                log_warning(f"DecisionModel refine failed: {e}; falling back to heuristic")
        return None

    def _live_iteration(self) -> None:
        """Fetch data, predict, and act on the latest candle."""
        now = datetime.now()
        iteration = getattr(self, "_iteration", 0)
        self._iteration = iteration + 1

        # Circuit breaker check (run first, before any trading logic)
        if not self._check_circuit_breaker(now):
            return

        # Tactical (15m) data + feature frame (Phase 1: TTL cache)
        df_tactical = self.broker.get_historical_prices(
            self.broker.symbol, self._tactical_window, TACTICAL_TF
        )
        if df_tactical is None or len(df_tactical) < self._tactical_window:
            log_warning("Insufficient tactical data, skipping iteration")
            return

        df_feat = self._cached_features(df_tactical, TACTICAL_TF)
        if df_feat is None or len(df_feat) == 0 or not self.feature_cols:
            log_warning("Tactical features incomplete, skipping iteration")
            return

        # Walk-forward tactical retrain (mirrors rolling_tactical_predict used
        # by simulation): periodically rebuild the model on the recent window so
        # live matches sim. The frozen full-history model compresses predictions
        # to ~0 (never crosses threshold); the recent-window retrain recovers
        # the signal that simulation exploits.
        # NOTE: Set WALKFORWARD_RETRAIN_EVERY=0 in config to disable walk-forward
        # retraining and rely solely on the balanced full-history model.
        self.candles_since_retrain = getattr(self, "candles_since_retrain", 0) + 1
        retrain_every = int(_cfg_flag("WALKFORWARD_RETRAIN_EVERY", 10, self.config))
        if retrain_every > 0 and (self.candles_since_retrain >= retrain_every
                or self.tactical_model is None
                or self.tactical_model.model is None
                or self._tactical_model_is_degenerate()):
            self._retrain_tactical(df_tactical)
            self.candles_since_retrain = 0

        # Predict + adaptive threshold (Phase 2)
        row = df_feat.iloc[[-1]][[c for c in self.feature_cols if c in df_feat.columns]].fillna(0)
        pred = float(self.tactical_model.predict(row, list(row.columns)).iloc[0])
        if not np.isnan(pred):
            self.pred_history.append(float(pred))
            lookback = int(_cfg_flag("ADAPTIVE_LOOKBACK", 200, self.config))
            if len(self.pred_history) > lookback:
                self.pred_history = self.pred_history[-lookback:]
        self._last_tactical_pred = float(pred) if not np.isnan(pred) else 0.0
        thr = self._current_threshold()

        last_row = df_feat.iloc[-1]
        current_atr14 = float(last_row.get("atr14", 0.0) or 0.0)

        # Trend filter: compute fast EMA trend direction for quick reaction.
        #
        # Two-part detection (model-centric):
        #   1. Fast DecisionModel-style regime signal (vol_ratio = vol_12 / vol_48;
        #      regime "trend" when vol_ratio < 1.0) which flags trend formation
        #      ahead of the EMA.
        #   2. Fast EMA confirmation (period 20, slope lookback 5 bars) for direction.
        #
        # Together these catch trends far earlier than the old EMA(50) /
        # slope-lookback-50 setup, so short entries open near the start of a
        # local downtrend instead of much later.
        trend_direction = "neutral"
        fast_trend_from_model = False
        if _cfg_flag("TREND_FILTER_ENABLED", True, self.config):
            # Fast regime signal from current bar features (same vol_ratio logic
            # as DecisionModel._detect_regime_from_features): low vol_ratio
            # means ordered/trending price action.
            vol_12 = float(last_row.get("vol_12", 0.0) or 0.0)
            vol_48 = float(last_row.get("vol_48", 0.0) or 0.0)
            vol_ratio = vol_12 / max(vol_48, 1e-8)
            fast_trend_from_model = vol_ratio < 1.0

            # Use fast EMA period (default 20) for quicker trend detection
            ema_period = int(_cfg_flag("TREND_FILTER_EMA_PERIOD", 20, self.config))
            close_prices = df_tactical["close"]
            if len(close_prices) >= ema_period:
                ema_series = close_prices.ewm(span=ema_period, adjust=False).mean()
                ema = ema_series.iloc[-1]
                current_price = close_prices.iloc[-1]

                # Short slope lookback (default 5 bars) for fast reaction to trend changes.
                # Allow ParameterAdaptor to override with adapted values if present.
                slope_lookback = int(getattr(self, "_adapted_trend_slope_lookback",
                                             _cfg_flag("TREND_FILTER_EMA_SLOPE_LOOKBACK", 5, self.config)))
                ema_prev = ema_series.iloc[-1 - slope_lookback] if len(ema_series) > slope_lookback else ema
                ema_slope = ema - ema_prev

                # Slope-aware trend: price must be on the "correct" side of the EMA
                # AND the EMA itself must be rising (for up) / falling (for down).
                # This prevents longs while price is momentarily above a flat/rolling-over EMA.
                if current_price > ema and ema_slope > 0:
                    trend_direction = "up"
                elif current_price < ema and ema_slope < 0:
                    trend_direction = "down"

                # Only allow trading if the slope magnitude is significant
                # (lowered threshold so gentle trends still register)
                slope_mult = float(getattr(self, "_adapted_trend_slope_multiplier",
                                           _cfg_flag("TREND_FILTER_SLOPE_MULT", 0.1, self.config)))
                if abs(ema_slope) < slope_mult * max(current_atr14, 1e-8):
                    trend_direction = "neutral"

                # DecisionModel regime as primary fast trend signal:
                # model reacts to trend formation via vol_ratio before EMA catches up.
                # When model says "trend", trust it but still require EMA slope
                # confirmation for direction. This prevents false flips during
                # pullbacks in an uptrend (price < EMA but slope > 0).
                if fast_trend_from_model:
                    if current_price > ema and ema_slope > 0:
                        trend_direction = "up"
                    elif current_price < ema and ema_slope < 0:
                        trend_direction = "down"
                    # If price near EMA or slope doesn't confirm, keep EMA-based direction

                log_info(
                    f"[TREND FILTER] EMA({ema_period})={ema:.2f}, price={current_price:.2f}, "
                    f"ema_slope={ema_slope:+.2f} ({slope_lookback}b), vol_ratio={vol_ratio:.2f}, "
                    f"fast_trend={fast_trend_from_model}, trend={trend_direction}"
                )

        # Stash latest ATR14 for the trailing stop (Phase 2)
        self._last_atr14 = current_atr14

        # Use separate short threshold (prefer adapted value from ParameterAdaptor)
        short_thr = float(getattr(self, "_adapted_short_threshold", _cfg_flag("ABSOLUTE_THRESHOLD_SHORT", 0.0005, self.config)))

        # Apply trend filter if enabled
        require_alignment = _cfg_flag("TREND_FILTER_REQUIRE_ALIGNMENT", True, self.config)
        if not require_alignment:
            trend_direction = "neutral"

        # Store trend direction for use in LIQ_EXIT relaxation
        self._last_trend_direction = trend_direction

        signal = prediction_to_signal(
            pred, thr,
            short_threshold=short_thr,
            trend_direction=trend_direction
        )

        # last_row and current_atr14 are set above (used by the trend filter
        # and DecisionModel meta-params).

        # ── Market Structure Drift Detection ─────────────────────────────
        # Track prediction distribution for drift detection
        self._drift.update(last_row, pred)
        if self._drift.check_drift(self._rolling_trades):
            log_warning("Market structure drift detected → retraining tactical model")
            self._retrain_tactical(df_tactical)
            self.candles_since_retrain = 0
            # Only clear prediction history when drift is severe (multiple simultaneous
            # signals). A single condition (e.g. minor prediction compression) should not
            # reset the adaptive threshold; the walk-forward retrain handles adaptation.
            if self._drift.drift_count >= 2:
                self.pred_history.clear()
            self._drift.reset()
            self._drift.reset()

        # ── DecisionModel: model-centric meta-params (replaces heuristic) ──
        # Pass trend_direction and threshold for weak_reversal suppression fix
        self._apply_decision_model(last_row, pred, trend_direction=trend_direction, threshold=thr)

        # Fast trend signal from DecisionModel regime (vol_ratio based, reacts in ~12-48 bars)
        # Use this as a quick trend indicator before the slower EMA filter
        # fast_trend_from_model = self.current_meta.get("regime") == "trend"  # removed - regime handled inline

        # ── Dynamic Parameter Adaptation ── ──
        # Run parameter adapters after meta-params update and drift detection,
        # but before entry gating so adapted values apply to current decision.
        self._param_adaptor.adapt(
            iteration=self._iteration,
            last_row=last_row,
            pred=pred,
            atr14=self._last_atr14,
            ema_slope=ema_slope if 'ema_slope' in locals() else None,
            rsi_last=None,  # will be fetched in phase3 if needed
        )

        current_price = self.broker.get_last_price()
        if current_price <= 0:
            log_warning("Price fetch failed, skipping iteration")
            return

        # Exits are ALWAYS evaluated before entry gating (trailing stop must
        # run during hold/chop too, matching simulate.step()).
        exit_reason = self._check_exits(current_price, now)
        if exit_reason is not None and self.position != 0:
            self._exit_position(exit_reason, current_price, now)

        # ── Weak Reversal Exit ──────────────────────────────────────────
        # If model predicts opposite direction (even weakly, below threshold)
        # while holding a position, close at breakeven rather than waiting for SL.
        # This prevents riding a winning position into a loss when the model
        # detects a reversal but the signal doesn't cross the entry threshold.
        if (
            self.position != 0
            and _cfg_flag("WEAK_REVERSAL_EXIT_ENABLED", True, self.config)
            and self._last_exit_trigger is not None
            and self.position != 0
        ):
            # Use model's suggested exit action if available
            if self._last_exit_trigger == "weak_reversal":
                pnl_pct = (
                    (current_price - self.entry_price) / self.entry_price
                    if self.position > 0
                    else (self.entry_price - current_price) / self.entry_price
                )
                log_info(
                    f"WEAK REVERSAL EXIT: pos={self.position:+.0f} pred={pred:+.6f} "
                    f"thr={thr:.6f} pnl={pnl_pct:+.4%} price={current_price:.2f} "
                    f"entry={self.entry_price:.2f} exit_action={self._last_refined_decision.exit_action} "
                    f"exit_frac={self._last_refined_decision.exit_frac}"
                )
                if self._last_refined_decision.exit_action == "full_close":
                    self._exit_position("weak_reversal", current_price, now)
                elif self._last_refined_decision.exit_action == "partial_close":
                    # Partial close driven by the model (weak local flip).
                    # Use exit_frac (0.33 for weak reversal) not partial_tp_frac
                    # which is for profit-taking R-multiples (Fix #2).
                    frac = float(self._last_refined_decision.exit_frac or 0.0)
                    if 0.0 < frac < 1.0:
                        fill_price = self.broker.close_position_fraction(
                            self.broker.symbol, fraction=frac
                        )
                        if fill_price is not None:
                            # Shrink tracked qty so downstream sizing/trailing
                            # operate on the remaining position.
                            if self.current_trade is not None:
                                qty = abs(self.current_trade.get("qty", 0.0))
                                self.current_trade["qty"] = qty * (1.0 - frac)
                            if self._initial_qty > 0:
                                self._initial_qty *= (1.0 - frac)
                            log_info(
                                f"DECISION_MODEL PARTIAL CLOSE {frac:.0%} @ {fill_price:.2f} "
                                f"remaining_qty={self._initial_qty:.6f}"
                            )
                        else:
                            # Fix #2b: if qty below minimum, escalate to full close
                            log_warning("DecisionModel partial close failed (no fill); escalating to full close")
                            self._exit_position("weak_reversal", current_price, now)
                    else:
                        log_warning(f"DecisionModel partial close: invalid frac={frac}; escalating to full close")
                        self._exit_position("weak_reversal", current_price, now)
                # Fix #3: don't return early - continue to trailing sync below
            elif self._last_exit_trigger == "trend_fade":
                # Optional: handle trend fade by tightening SL or exiting
                # For now we'll just log and continue - could implement partial close here
                pass

        # Sync trailing SL/TP to exchange when position is still open
        if self.position != 0:
            self._sync_trailing_orders(current_price)

        # ── Decision logging (Phase 2/3 reasons) ───────────────────────
        regime = self.current_meta.get("regime", "unknown")
        adaptive_on = bool(_cfg_flag("ADAPTIVE_THRESHOLD_ENABLED", True, self.config))
        thr_mode = "adapt" if (adaptive_on and len(self.pred_history) >= 20) else "static"
        vol_12 = last_row.get("vol_12", 0.0)
        vol_48 = last_row.get("vol_48", 0.0)
        vol_ratio = vol_12 / max(vol_48, 1e-8)
        
        # Update vol_ratio history for adaptive extreme vol threshold
        if np.isfinite(vol_ratio) and vol_ratio > 0:
            self.vol_ratio_history.append(float(vol_ratio))
            lookback = int(_cfg_flag("ADAPTIVE_VOL_LOOKBACK", 200, self.config))
            if len(self.vol_ratio_history) > lookback:
                self.vol_ratio_history = self.vol_ratio_history[-lookback:]
        
        # Use adaptive threshold if history is available, else fallback to static
        if _cfg_flag("ADAPTIVE_VOL_ENABLED", True, self.config) and len(self.vol_ratio_history) >= 20:
            extreme_vol_threshold = adaptive_vol_threshold(
                pd.Series(self.vol_ratio_history),
                lookback=lookback,
                quantile=float(_cfg_flag("ADAPTIVE_VOL_QUANTILE", 0.95, self.config)),
                min_threshold=float(_cfg_flag("ADAPTIVE_VOL_MIN", 1.2, self.config)),
                max_threshold=float(_cfg_flag("ADAPTIVE_VOL_MAX", 3.0, self.config)),
                fallback=float(_cfg_flag("EXTREME_VOL_RATIO", 1.8, self.config)),
            )
            vol_mode = "adapt"
        else:
            extreme_vol_threshold = float(_cfg_flag("EXTREME_VOL_RATIO", 1.8, self.config))
            vol_mode = "static"
        
        vol_state = classify_vol_state(vol_ratio, extreme_vol_threshold)
        
        # Absolute volume ratio (Oct 5 post-mortem: relative vol_ratio masks volume vacuums)
        abs_vol_ratio = last_row.get("abs_vol_ratio", 1.0)
        abs_vol_state = classify_abs_vol_state(
            abs_vol_ratio, float(_cfg_flag("ABS_VOL_RATIO_CRITICAL", 0.10, self.config))
        )
        cooldown_left = 0.0
        if (
            self.position == 0
            and self.last_entry_time is not None
        ):
            _cd_min = float(_cfg_flag("TRADE_COOLDOWN_MINUTES", 30, self.config))
            cooldown_left = max(
                0.0, _cd_min - (now - self.last_entry_time).total_seconds() / 60.0
            )

        # Phase 2: extreme-volatility gate blocks ENTRIES only (exits already done)
        vol_blocked = False
        if signal in ("long", "short") and _cfg_flag("GATE_EXTREME_VOL", True, self.config):
            if vol_state == "extreme":
                vol_blocked = True
                signal = "hold"
                log_warning(
                    f"GATE vol: extreme vol_ratio={vol_ratio:.2f} "
                    f"(>={extreme_vol_threshold:.2f} {vol_mode}) "
                    f"blocked {pred:+.6f} entry"
                )

        # Phase 2b: absolute volume gate blocks ENTRIES when market activity
        # is too low (e.g., weekend, overnight, volume vacuum).
        # abs_vol_ratio = actual_volume / rolling_median_volume
        # Low abs_vol means unreliable price discovery → higher slippage risk.
        abs_vol_blocked = False
        if (signal in ("long", "short")
                and _cfg_flag("GATE_ABS_VOL_ENABLED", True, self.config)):
            abs_vol_critical = float(_cfg_flag("ABS_VOL_RATIO_CRITICAL", 0.10, self.config))
            if abs_vol_ratio < abs_vol_critical:
                abs_vol_blocked = True
                signal = "hold"
                log_warning(
                    f"GATE abs_vol: abs_vol_ratio={abs_vol_ratio:.3f} "
                    f"(<{abs_vol_critical:.3f}) blocked {pred:+.6f} entry"
                )

        # Phase 1-2: liquidity gate blocks ENTRIES only (exits ran above).
        # Fail-open: stale/missing book data does NOT block (LIQUIDITY_FAIL_OPEN_ON_STALE).
        liq_blocked = None
        if (signal in ("long", "short")
                and _cfg_flag("GATE_LIQUIDITY", True, self.config)
                and self.liquidity_monitor is not None):
            liq_blocked = self._liquidity_entry_gate(signal)
            if liq_blocked:
                signal = "hold"
                log_warning(
                    f"GATE liq: {liq_blocked} blocked {pred:+.6f} entry"
                )

        # Chop/hold gate blocks ENTRIES only (exits ran above)
        halt_regime = self.current_meta.get("regime") in ("chop", "halt")
        if halt_regime or signal == "hold":
            if self.current_meta.get("regime") == "chop" and signal in ("long", "short"):
                log_warning(
                    f"GATE regime: chop market blocked {signal} entry "
                    f"(pred={pred:+.6f} thr={thr:.6f})"
                )
            reason = (
                "abs_vol_gate" if abs_vol_blocked
                else "vol_gate" if vol_blocked
                else "liq_gate" if liq_blocked
                else "halt_regime" if self.current_meta.get("regime") == "halt"
                else "chop_gate" if self.current_meta.get("regime") == "chop"
                else "below_thr" if np.isnan(pred) or abs(pred) <= thr
                else "gate_blocked"  # pred exceeds threshold but signal=hold (trend/cooldown/spread/etc.)
            )

            # Log offending feature values when absolute volume collapses below critical threshold.
            if abs_vol_ratio < float(_cfg_flag("ABS_VOL_RATIO_CRITICAL", 0.10, self.config)):
                row_vals = last_row.to_dict()
                log_debug(
                    f"[{self._iteration}] abs_vol_ratio={abs_vol_ratio:.3f} "
                    f"<critical={float(_cfg_flag('ABS_VOL_RATIO_CRITICAL', 0.10, self.config)):.3f}; "
                    f"offending features: {row_vals}"
                )
            thr_detail = ""
            vol_detail = ""
            if thr_mode == "adapt":
                q95 = int(_cfg_flag("ADAPTIVE_QUANTILE", 0.95, self.config) * 100)
                lookback = _cfg_flag("ADAPTIVE_LOOKBACK", 200, self.config)
                thr_detail = f" q95={q95} lookback={lookback} preds={len(self.pred_history)}"
            if vol_mode == "adapt":
                vq = int(_cfg_flag("ADAPTIVE_VOL_QUANTILE", 0.95, self.config) * 100)
                vlookback = _cfg_flag("ADAPTIVE_VOL_LOOKBACK", 200, self.config)
                vol_detail = f" q{vq} lookback={vlookback} hist={len(self.vol_ratio_history)}"
            if np.isnan(pred):
                self._nan_pred_count += 1
            else:
                self._nan_pred_count = 0

            if self._nan_pred_count > 5:
                log_warning(
                    f"High NaN prediction frequency: {self._nan_pred_count} consecutive NaN preds at iter={self._iteration}"
                )

            log_info(
                f"DECISION iter={self._iteration} pred={pred:+.6f} "
                f"thr={thr:.6f}({thr_mode}{thr_detail}) regime={regime} vol={vol_ratio:.2f}({vol_state}{vol_detail}) "
                f"abs_vol={abs_vol_ratio:.3f}({abs_vol_state}) "
                f"pos={self.position:+.6f} price={current_price:.2f} "
                f"atr14={self._last_atr14:.4f} cooldown_left={cooldown_left:.1f}m "
                f"signal=hold reason={reason}"
            )
            return

        # Cooldown blocks new flat entries only
        if (
            self.position == 0
            and signal in ("long", "short")
            and _cfg_flag("TRADE_COOLDOWN_ENABLED", True, self.config)
            and self.last_entry_time is not None
        ):
            elapsed_min = (now - self.last_entry_time).total_seconds() / 60.0
            if elapsed_min < float(_cfg_flag("TRADE_COOLDOWN_MINUTES", 30, self.config)):
                log_debug(
                    f"DECISION iter={self._iteration} pred={pred:+.6f} "
                    f"thr={thr:.6f}({thr_mode}) regime={regime} vol={vol_ratio:.2f}({vol_state}) "
                    f"pos={self.position:+.6f} price={current_price:.2f} "
                    f"atr14={self._last_atr14:.4f} cooldown_left={cooldown_left:.1f}m "
                    f"signal=hold reason=cooldown"
                )
                signal = "hold"

        # Spread-aware entry gate (Improvement 3): block entries when spread
        # is wide — wide spreads mean higher entry costs for the same expected move.
        if signal in ("long", "short") and self.position == 0:
            spread_bps = 0.0
            if hasattr(self.broker, "get_market_snapshot"):
                try:
                    bid, ask, mid = self.broker.get_market_snapshot()
                    if mid > 0:
                        spread_bps = (ask - bid) / mid * 10000
                except Exception as e:
                    log_debug(f"Spread gate: failed to get market snapshot: {e}")
            spread_threshold = float(_cfg_flag("SPREAD_ENTRY_GATE_BPS", 20, self.config))
            if spread_bps > spread_threshold:
                signal = "hold"
                log_warning(
                    f"GATE spread: {spread_bps:.1f}bps > {spread_threshold:.1f}bps "
                    f"blocked {pred:+.6f} entry"
                )

        # Allow trading gate from DecisionModel (Improvement 6): if the model
        # has signaled that trading is not allowed, skip entry entirely.
        if not self.current_meta.get("allow_trading", True):
            log_warning("Model disallows trading; skipping entry")
            signal = "hold"

        # Extreme volatility gate from DecisionModel (Improvement 3)
        if self.current_meta.get("volatility") == "extreme":
            log_warning("Model reports extreme volatility; skipping entry")
            signal = "hold"

        if signal in ("long", "short"):
            log_debug(
                f"DECISION iter={self._iteration} pred={pred:+.6f} "
                f"thr={thr:.6f}({thr_mode}) regime={regime} vol={vol_ratio:.2f}({vol_state}) "
                f"abs_vol={abs_vol_ratio:.3f}({abs_vol_state}) "
                f"pos={self.position:+.6f} price={current_price:.2f} "
                f"atr14={self._last_atr14:.4f} cooldown_left={cooldown_left:.1f}m "
                f"signal={signal}"
            )

        # Entry / same-direction scaling / opposite-direction partial exit
        if self.position == 0 and signal in ("long", "short"):
            conf = self._phase3_15m_confirm(signal, current_price, now, pred=pred, threshold=thr, abs_vol_ratio=abs_vol_ratio)
            if not conf:
                log_info(f"15m confirmation failed ({signal} {pred:+.6f}); holding")
                return
            log_info(f"15m confirmation PASSED ({signal} {pred:+.6f} thr={thr:.5f})")
            self._enter_position(signal, current_price, now, pred=pred, threshold=thr, abs_vol_ratio=abs_vol_ratio)
        elif signal in ("long", "short") and self.position != 0:
            same_dir = (
                (signal == "long" and self.position > 0)
                or (signal == "short" and self.position < 0)
            )
            if same_dir:
                self._scale_in_live(signal, current_price, now, pred=pred, threshold=thr, abs_vol_ratio=abs_vol_ratio)
            else:
                self._handle_opposite_live(signal, current_price, now)

    def _log_state_summary(self, iteration: int, sleep_seconds: int) -> None:
        price = 0.0
        try:
            price = self.broker.get_last_price()
        except Exception as e:
            log_debug(f"_log_state_summary: get_last_price failed: {e}")
        equity = 0.0
        try:
            equity = self.broker.get_equity()
        except Exception as e:
            log_debug(f"_log_state_summary: get_equity failed: {e}")
        hist = [abs(p) for p in self.pred_history if p == p]
        recent = hist[-200:]
        pred_stats = {
            "preds": len(self.pred_history),
            "recent_n": len(recent),
            "recent_mean": (sum(recent) / len(recent)) if recent else 0.0,
        }
        regime = self.current_meta.get("regime", "unknown")
        summary_every = int(_cfg_flag("DECISION_LOG_INTERVAL", 300, self.config))
        if self.position != 0:
            log_info(
                f"SUM iter={iteration} pos={self.position:+.6f} "
                f"entry={self.entry_price:.2f} price={price:.2f} equity={equity:.6f} "
                f"regime={regime} preds={pred_stats['preds']} "
                f"recent_|pred|_mean={pred_stats['recent_mean']:.6f} "
                f"trail_extreme={self.trail_extreme:.2f} scale_count={self.scale_count}"
            )
        else:
            log_info(
                f"SUM iter={iteration} FLAT pos=0.0 price={price:.2f} equity={equity:.6f} "
                f"regime={regime} preds={pred_stats['preds']} "
                f"recent_|pred|_mean={pred_stats['recent_mean']:.6f} "
                f"next_summary_in={sleep_seconds * summary_every}s"
            )

    # ── Confidence-Weighted Position Sizing ──────────────────────────────
    def _atr_based_risk_position(self, equity: float, stop_loss_frac: float,
                                 atr14: float, price: float) -> float:
        """Compute position size from ATR-based risk (1% of equity per trade).

        Improvement #8: position_size = equity * risk_pct / (stop_loss_distance / price)
        stop_loss_distance = max(stop_loss_frac * price, atr14 * stop_loss_mult)

        Uses 1% risk per trade as the baseline risk control.
        """
        risk_pct = 0.01  # 1% risk per trade
        if price <= 0 or stop_loss_frac <= 0:
            return 0.0
        sl_distance = max(stop_loss_frac * price, atr14 * stop_loss_frac)
        position_size = equity * risk_pct / (sl_distance / price)
        return float(position_size)

    def _confidence_scaled_stake(self, base_stake: float, pred: float, threshold: float,
                                  abs_vol_ratio: float = 1.0, model_confidence: float | None = None) -> float:
        """Scale stake fraction by prediction confidence and volatility.

        Uses sqrt scaling (diminishing returns) with a hard cap to avoid
        over-exposure on outlier predictions.
        
        Also applies:
        - Dynamic sizing: reduces stake when abs_vol_ratio > threshold (elevated vol)
        - Cost-to-edge adjustment: adjusts confidence power based on recent cost ratios
        """
        if threshold <= 0 or pred == 0:
            return base_stake
        
        confidence = model_confidence if model_confidence is not None else abs(pred) / threshold
        
        # Cost-to-edge: adjust confidence power based on recent cost performance
        power = float(_cfg_flag("CONFIDENCE_STAKE_POWER", 0.5, self.config))
        if _cfg_flag("COST_STAKE_POWER_ADJUST", True, self.config) and self._recent_cost_ratios:
            avg_cost_ratio = sum(self._recent_cost_ratios) / len(self._recent_cost_ratios)
            # High cost ratio -> reduce power (more conservative) -> lower stakes
            # Low cost ratio -> increase power (more aggressive) -> higher stakes
            power_min = float(_cfg_flag("COST_STAKE_POWER_MIN", 0.3, self.config))
            power_max = float(_cfg_flag("COST_STAKE_POWER_MAX", 0.7, self.config))
            # Map cost_ratio ~1.0 to mid power, >1.5 to min power, <0.5 to max power
            if avg_cost_ratio > 1.0:
                power = max(power_min, power * (2.0 - avg_cost_ratio))
            else:
                power = min(power_max, power * (1.0 + (1.0 - avg_cost_ratio) * 0.5))
            power = float(np.clip(power, power_min, power_max))
        
        cap = float(_cfg_flag("CONFIDENCE_STAKE_CAP", 3.0, self.config))
        factor = min(confidence ** power, cap)
        
        # Dynamic position sizing: scale by inverse of abs_vol when elevated
        if _cfg_flag("DYNAMIC_SIZING_ENABLED", True, self.config):
            abs_vol_thresh = float(_cfg_flag("DYNAMIC_SIZING_ABS_VOL_THRESHOLD", 1.5, self.config))
            if abs_vol_ratio > abs_vol_thresh:
                # Reduce stake proportionally: 1/abs_vol capped at min_frac
                min_frac = float(_cfg_flag("DYNAMIC_SIZING_MIN_FRAC", 0.25, self.config))
                max_frac = float(_cfg_flag("DYNAMIC_SIZING_MAX_FRAC", 2.0, self.config))
                vol_factor = float(np.clip(1.0 / abs_vol_ratio, min_frac, max_frac))
                factor *= vol_factor
                log_debug(
                    f"[DYNAMIC SIZING] abs_vol={abs_vol_ratio:.2f} > {abs_vol_thresh:.1f} "
                    f"-> vol_factor={vol_factor:.3f}, adjusted factor={factor:.3f}"
                )
        
        return base_stake * factor

    def _liquidity_entry_gate(self, side: str) -> Optional[str]:
        """Return block reason if orderbook too thin for a new entry, else None.

        Uses the recorder's ``health_report()`` for hard-block checks
        (inverted book, dead tape) that override fail-open semantics, then
        falls back to per-metric gates on the raw snapshot.
        """
        mon = self.liquidity_monitor
        if mon is None:
            return None

        # ── Hard-blocks from health report (override fail-open) ──────────
        health = mon.health_report()
        if health["status"] == "no_data":
            return None if _cfg_flag("LIQUIDITY_FAIL_OPEN_ON_STALE", True, self.config) else "stale_book"
        if not health["safe_to_trade"]:
            if "inverted_book" in health["issues"]:
                return "inverted_book"
            if "dead_tape" in health["issues"]:
                return "dead_tape"

        # ── Per-metric gates (fail-open on stale) ────────────────────────
        snap = health["snap"]
        if not snap["fresh"] and not _cfg_flag("LIQUIDITY_FAIL_OPEN_ON_STALE", True, self.config):
            return "stale_book"
        
        # Update spread/depth history for adaptive thresholds
        spread_bps = snap.get("spread_bps", 0)
        depth_total = snap.get("depth_total_usd", 0)
        if spread_bps > 0:
            self.spread_history.append(float(spread_bps))
            lookback = int(_cfg_flag("ADAPTIVE_BOOK_LOOKBACK", 200, self.config))
            if len(self.spread_history) > lookback:
                self.spread_history = self.spread_history[-lookback:]
        if depth_total > 0:
            self.depth_history.append(float(depth_total))
            if len(self.depth_history) > lookback:
                self.depth_history = self.depth_history[-lookback:]
        
        # Adaptive or static spread threshold (ENTRY-specific)
        if _cfg_flag("ADAPTIVE_BOOK_ENABLED", True, self.config) and len(self.spread_history) >= 20:
            max_spread = adaptive_spread_threshold(
                pd.Series(self.spread_history),
                lookback=lookback,
                quantile=float(_cfg_flag("ADAPTIVE_SPREAD_QUANTILE", 0.75, self.config)),
                min_threshold=float(_cfg_flag("ADAPTIVE_SPREAD_MIN", 2.0, self.config)),
                max_threshold=float(_cfg_flag("ADAPTIVE_SPREAD_MAX", 20.0, self.config)),
                fallback=float(_cfg_flag("LIQ_ENTRY_SPREAD_BPS", 15.0, self.config)),
            )
            spread_mode = "adapt"
        else:
            max_spread = float(_cfg_flag("LIQ_ENTRY_SPREAD_BPS", 15.0, self.config))
            spread_mode = "static"
        
        if spread_bps > max_spread:
            log_debug(f"GATE spread: {spread_bps:.1f}bps > {max_spread:.1f}bps ({spread_mode})")
            return "spread"
        
        # Adaptive or static depth threshold (ENTRY-specific)
        side_depth = snap["depth_ask_usd"] if side == "long" else snap["depth_bid_usd"]
        if _cfg_flag("ADAPTIVE_BOOK_ENABLED", True, self.config) and len(self.depth_history) >= 20:
            min_depth = adaptive_depth_threshold(
                pd.Series(self.depth_history),
                lookback=lookback,
                quantile=float(_cfg_flag("ADAPTIVE_DEPTH_QUANTILE", 0.25, self.config)),
                min_threshold=float(_cfg_flag("ADAPTIVE_DEPTH_MIN", 20000.0, self.config)),
                max_threshold=float(_cfg_flag("ADAPTIVE_DEPTH_MAX", 500000.0, self.config)),
                fallback=float(_cfg_flag("LIQ_ENTRY_MIN_DEPTH_USD", 75000.0, self.config)),
            )
            depth_mode = "adapt"
        else:
            min_depth = float(_cfg_flag("LIQ_ENTRY_MIN_DEPTH_USD", 75000.0, self.config))
            depth_mode = "static"
        
        if side_depth < min_depth:
            log_debug(f"GATE depth: {side_depth:.0f} < {min_depth:.0f} ({depth_mode})")
            return "depth"
        
        # Market-based dynamic vanish threshold (adapted params from ParameterAdaptor)
        # Option C: Skip vanish gate in strong trends when entry aligns with trend
        trend_direction = getattr(self, "_last_trend_direction", "neutral")
        regime = self.current_meta.get("regime", "chop")
        if regime == "trend" and trend_direction in ("up", "down"):
            # Entry aligns with trend: long in uptrend, short in downtrend
            aligned = (side == "long" and trend_direction == "up") or \
                      (side == "short" and trend_direction == "down")
            if aligned:
                log_debug(f"GATE liq: vanish SKIPPED in {trend_direction} trend (regime={regime})")
            else:
                # Counter-trend entry still subject to vanish gate
                pass
        else:
            aligned = False
        
        if not aligned:
            vanish_base_threshold = float(_cfg_flag("LIQ_VANISH_BASE_THRESHOLD", 75.0, self.config))
            vanish_clamp_max = float(_cfg_flag("LIQ_VANISH_CLAMP_MAX", 95.0, self.config))
            vanish_ref_atr = float(_cfg_flag("LIQ_VANISH_REF_ATR", 800.0, self.config))
            atr14 = self._last_atr14  # float, must be available
            if atr14 is None or atr14 <= 0:
                dynamic_threshold = vanish_base_threshold
            else:
                # ATR-adjusted: scale threshold with ATR so normal volatility doesn't block entries
                # At ATR=ref_atr, threshold = base_threshold
                # At lower ATR, threshold decreases (min 50% of base)
                # At higher ATR, threshold increases (max clamp_max)
                dynamic_threshold = vanish_base_threshold * (atr14 / vanish_ref_atr)
                dynamic_threshold = min(vanish_clamp_max, max(vanish_base_threshold * 0.5, dynamic_threshold))
            
            if snap["vanish_pct"] > float(dynamic_threshold):
                log_warning(f"GATE liq: vanish blocked entry (vanish_pct={snap.get('vanish_pct', 0):.1f}% > {dynamic_threshold:.1f}%)")
                return "vanish"
        
        # Orderbook imbalance check (bid/ask depth ratio)
        if _cfg_flag("LIQ_IMBALANCE_ENABLED", True, self.config):
            depth_bid = snap.get("depth_bid_usd", 0)
            depth_ask = snap.get("depth_ask_usd", 0)
            if depth_bid > 0 and depth_ask > 0:
                imbalance_ratio = max(depth_bid, depth_ask) / min(depth_bid, depth_ask)
                imbalance_thresh = float(_cfg_flag("LIQ_IMBALANCE_THRESHOLD", 2.0, self.config))
                if imbalance_ratio > imbalance_thresh:
                    log_debug(f"GATE imbalance: ratio={imbalance_ratio:.2f} > {imbalance_thresh:.1f}")
                    return "imbalance"
        
        # Funding rate check
        if _cfg_flag("LIQ_FUNDING_ENABLED", True, self.config):
            funding_rate = snap.get("funding_rate", 0)
            funding_thresh = float(_cfg_flag("LIQ_FUNDING_THRESHOLD_BPS", 5.0, self.config)) / 10000.0  # bps to decimal
            if abs(funding_rate) > funding_thresh:
                log_debug(f"GATE funding: rate={funding_rate:.6f} > {funding_thresh:.6f}")
                return "funding"
        
        buy_ratio = snap["aggressor_buy_ratio"]
        if side == "long" and buy_ratio < float(_cfg_flag("LIQ_MIN_AGGRESSOR_RATIO", 0.35, self.config)):
            return "aggressor"
        if side == "short" and buy_ratio > float(_cfg_flag("LIQ_MAX_AGGRESSOR_RATIO", 0.65, self.config)):
            return "aggressor"
        
        # Adaptive or static trade intensity threshold (ENTRY-specific)
        intensity = snap["trade_intensity_usd_s"]
        if _cfg_flag("ADAPTIVE_LIQ_ENABLED", True, self.config):
            # Add to history
            self.trade_intensity_history.append(intensity)
            lookback = int(_cfg_flag("ADAPTIVE_LIQ_LOOKBACK", 200, self.config))
            if len(self.trade_intensity_history) > lookback:
                self.trade_intensity_history = self.trade_intensity_history[-lookback:]
            min_intensity = adaptive_liquidity_threshold(
                pd.Series(self.trade_intensity_history),
                lookback=lookback,
                quantile=float(_cfg_flag("ADAPTIVE_LIQ_QUANTILE", 0.25, self.config)),
                min_threshold=float(_cfg_flag("ADAPTIVE_LIQ_MIN_USD", 10000.0, self.config)),
                max_threshold=float(_cfg_flag("ADAPTIVE_LIQ_MAX_USD", 100000.0, self.config)),
            )
        else:
            min_intensity = float(_cfg_flag("LIQ_ENTRY_MIN_INTENSITY_USD", 30000.0, self.config))
        
        if intensity < min_intensity:
            return "intensity"
        return None
        intensity = snap["trade_intensity_usd_s"]
        if _cfg_flag("ADAPTIVE_LIQ_ENABLED", True, self.config):
            # Add to history
            self.trade_intensity_history.append(intensity)
            lookback = int(_cfg_flag("ADAPTIVE_LIQ_LOOKBACK", 200, self.config))
            if len(self.trade_intensity_history) > lookback:
                self.trade_intensity_history = self.trade_intensity_history[-lookback:]
            min_intensity = adaptive_liquidity_threshold(
                pd.Series(self.trade_intensity_history),
                lookback=lookback,
                quantile=float(_cfg_flag("ADAPTIVE_LIQ_QUANTILE", 0.25, self.config)),
                min_threshold=float(_cfg_flag("ADAPTIVE_LIQ_MIN_USD", 10000.0, self.config)),
                max_threshold=float(_cfg_flag("ADAPTIVE_LIQ_MAX_USD", 100000.0, self.config)),
            )
        else:
            min_intensity = float(_cfg_flag("LIQ_MIN_TRADE_INTENSITY_USD", 25000.0, self.config))
        
        if intensity < min_intensity:
            return "intensity"
        return None

    def _liquidity_exit_gate(self, current_time: datetime) -> Optional[str]:
        """Return 'liq_exit' when the book thins dangerously while holding.

        Logs which specific metric triggered the exit for debugging.
        """
        mon = self.liquidity_monitor
        if mon is None:
            return None
        snap = mon.snapshot()
        if snap is None or not snap["fresh"]:
            return None
        intensity = snap.get("trade_intensity_usd_s", float('inf'))
        spread_bps = snap.get("spread_bps", 0)
        depth = snap.get("depth_total_usd", 0)
        vanish = snap.get("vanish_pct", 0)
        tape_trades = snap.get("trade_count_ps", 0) * 60  # default window_sec = 60s
        
        # Adaptive or static trade intensity threshold for exit
        if _cfg_flag("ADAPTIVE_LIQ_ENABLED", True, self.config):
            # Add to history
            self.trade_intensity_history.append(intensity)
            lookback = int(_cfg_flag("ADAPTIVE_LIQ_LOOKBACK", 200, self.config))
            if len(self.trade_intensity_history) > lookback:
                self.trade_intensity_history = self.trade_intensity_history[-lookback:]
            
            # Use new LIQ_EXIT adaptive parameters for exit
            liq_quantile = float(_cfg_flag("LIQ_EXIT_ADAPTIVE_QUANTILE", 0.10, self.config))
            liq_min_usd = float(_cfg_flag("LIQ_EXIT_ADAPTIVE_MIN_USD", 3000.0, self.config))
            liq_max_usd = float(_cfg_flag("LIQ_EXIT_ADAPTIVE_MAX_USD", 50000.0, self.config))
            
            min_intensity = adaptive_liquidity_threshold(
                pd.Series(self.trade_intensity_history),
                lookback=lookback,
                quantile=liq_quantile,
                min_threshold=liq_min_usd,
                max_threshold=liq_max_usd,
            )
            
            # Trend relaxation: if strong trend in position direction, relax threshold
            if _cfg_flag("LIQ_EXIT_TREND_RELAX_ENABLED", True, self.config):
                trend_relax_mult = float(_cfg_flag("LIQ_EXIT_TREND_RELAX_MULT", 0.5, self.config))
                # Use stored trend direction from _live_iteration
                trend_direction = getattr(self, '_last_trend_direction', 'neutral')
                if self.position > 0 and trend_direction == "up":
                    # Long position in uptrend - relax threshold
                    min_intensity *= trend_relax_mult
                    log_debug(f"[LIQ_EXIT RELAX] Long in uptrend: threshold relaxed to {min_intensity:.0f}")
                elif self.position < 0 and trend_direction == "down":
                    # Short position in downtrend - relax threshold
                    min_intensity *= trend_relax_mult
                    log_debug(f"[LIQ_EXIT RELAX] Short in downtrend: threshold relaxed to {min_intensity:.0f}")
        else:
            min_intensity = float(_cfg_flag("LIQ_EXIT_MIN_TRADE_INTENSITY_USD", 25000.0, self.config))
        
        # Update spread/depth history for adaptive thresholds
        if spread_bps > 0:
            self.spread_history.append(float(spread_bps))
            lookback = int(_cfg_flag("ADAPTIVE_BOOK_LOOKBACK", 200, self.config))
            if len(self.spread_history) > lookback:
                self.spread_history = self.spread_history[-lookback:]
        if depth > 0:
            self.depth_history.append(float(depth))
            if len(self.depth_history) > lookback:
                self.depth_history = self.depth_history[-lookback:]
        
        # Always log liquidity state when in position (for debugging)
        if self.position != 0 and hasattr(self, '_liq_log_counter'):
            self._liq_log_counter += 1
        else:
            self._liq_log_counter = 1
        
        # Adaptive spread/depth thresholds for exit
        if _cfg_flag("ADAPTIVE_BOOK_ENABLED", True, self.config) and len(self.spread_history) >= 20:
            max_spread = adaptive_spread_threshold(
                pd.Series(self.spread_history),
                lookback=lookback,
                quantile=float(_cfg_flag("ADAPTIVE_SPREAD_QUANTILE", 0.75, self.config)),
                min_threshold=float(_cfg_flag("ADAPTIVE_SPREAD_MIN", 2.0, self.config)),
                max_threshold=float(_cfg_flag("ADAPTIVE_SPREAD_MAX", 20.0, self.config)),
                fallback=float(_cfg_flag("LIQ_EXIT_SPREAD_BPS", 100.0, self.config)),
            )
            spread_mode = "adapt"
        else:
            max_spread = float(_cfg_flag("LIQ_EXIT_SPREAD_BPS", 100.0, self.config))
            spread_mode = "static"
        
        if _cfg_flag("ADAPTIVE_BOOK_ENABLED", True, self.config) and len(self.depth_history) >= 20:
            min_depth = adaptive_depth_threshold(
                pd.Series(self.depth_history),
                lookback=lookback,
                quantile=float(_cfg_flag("ADAPTIVE_DEPTH_QUANTILE", 0.25, self.config)),
                min_threshold=float(_cfg_flag("ADAPTIVE_DEPTH_MIN", 20000.0, self.config)),
                max_threshold=float(_cfg_flag("ADAPTIVE_DEPTH_MAX", 500000.0, self.config)),
                fallback=float(_cfg_flag("LIQ_EXIT_MIN_DEPTH_USD", 500000.0, self.config)),
            )
            depth_mode = "adapt"
        else:
            min_depth = float(_cfg_flag("LIQ_EXIT_MIN_DEPTH_USD", 500000.0, self.config))
            depth_mode = "static"
        
        if self.position != 0 and self._liq_log_counter % 10 == 0:  # every 10 iterations (~10 min)
            log_info(
                f"[LIQ STATE] pos={self.position} intensity={intensity:.0f}/{min_intensity:.0f} "
                f"spread={spread_bps:.1f}/{max_spread:.1f}({spread_mode}) depth={depth:.0f}/{min_depth:.0f}({depth_mode}) "
                f"vanish={vanish:.1f}% tape={tape_trades:.0f} "
                f"adaptive={'on' if _cfg_flag('ADAPTIVE_LIQ_ENABLED', True, self.config) else 'off'}"
            )
        
        # Orderbook imbalance check for exit
        if _cfg_flag("LIQ_IMBALANCE_ENABLED", True, self.config):
            depth_bid = snap.get("depth_bid_usd", 0)
            depth_ask = snap.get("depth_ask_usd", 0)
            if depth_bid > 0 and depth_ask > 0:
                imbalance_ratio = max(depth_bid, depth_ask) / min(depth_bid, depth_ask)
                imbalance_thresh = float(_cfg_flag("LIQ_IMBALANCE_THRESHOLD", 2.0, self.config))
                if imbalance_ratio > imbalance_thresh:
                    log_warning(
                        f"LIQ_EXIT triggered: imbalance ratio={imbalance_ratio:.2f} "
                        f"> {imbalance_thresh:.1f}"
                    )
                    return "liq_exit"
        
        # Funding rate check for exit
        if _cfg_flag("LIQ_FUNDING_ENABLED", True, self.config):
            funding_rate = snap.get("funding_rate", 0)
            funding_thresh = float(_cfg_flag("LIQ_FUNDING_THRESHOLD_BPS", 5.0, self.config)) / 10000.0
            if abs(funding_rate) > funding_thresh:
                log_warning(
                    f"LIQ_EXIT triggered: funding rate={funding_rate:.6f} "
                    f"> {funding_thresh:.6f}"
                )
                return "liq_exit"
        
        if intensity < min_intensity:
            # Cooldown: prevent repeated LIQ_EXIT triggers in short succession
            cooldown_min = float(_cfg_flag("ADAPTIVE_LIQ_COOLDOWN_MIN", 15, self.config))
            if self._last_liq_exit_time is not None:
                elapsed_min = (current_time - self._last_liq_exit_time).total_seconds() / 60.0
                if elapsed_min < cooldown_min:
                    log_debug(
                        f"Skipping LIQ_EXIT: {cooldown_min:.0f}min cooldown "
                        f"(elapsed={elapsed_min:.1f}min)"
                    )
                    return None
            self._last_liq_exit_time = current_time
            
            log_warning(
                f"LIQ_EXIT triggered: trade_intensity={intensity:.0f} "
                f"< threshold={min_intensity:.0f} USD/s "
                f"(spread={spread_bps:.1f}bps, "
                f"depth={depth:.0f}USD, "
                f"vanish={vanish:.1f}%, "
                f"tape_trades={tape_trades:.0f}/min)"
            )
            return "liq_exit"
        if spread_bps > max_spread:
            log_warning(
                f"LIQ_EXIT triggered: spread={spread_bps:.1f}bps "
                f"> threshold={max_spread:.1f}bps ({spread_mode}) "
                f"(intensity={intensity:.0f}USD/s, "
                f"depth={depth:.0f}USD)"
            )
            return "liq_exit"
        if depth < min_depth:
            log_warning(
                f"LIQ_EXIT triggered: depth={depth:.0f}USD "
                f"< threshold={min_depth:.0f}USD ({depth_mode}) "
                f"(intensity={intensity:.0f}USD/s, "
                f"spread={spread_bps:.1f}bps)"
            )
            return "liq_exit"
        return None


    def _check_exits(self, current_price: float, current_time: datetime) -> Optional[str]:
        """Check if position should be exited. Returns exit reason or None.

        Priority: time-based exit -> SL/TP -> trailing stop -> liquidity emergency.
        Price-based exits fire first; liquidity gate acts as emergency override
        only when market structure is collapsing (Oct 5 post-mortem fix).
        """
        if self.position == 0:
            return None

        # Time-based exit with favorable-progress extension
        # Freeze-at-entry max_hold_hours comes from current_meta (not updated during trade)
        # but allow extension if position is profitable with favorable trend
        max_hold_eff = self.current_meta.get("max_hold_hours", MAX_HOLD_HOURS_DEFAULT)
        hours_held = 0.0
        if self.entry_time is not None:
            hours_held = (current_time - self.entry_time).total_seconds() / 3600
            # Favorable-progress/trend-aligned extension
            # If profitable and current regime is trend, extend hold by 50% (up to 2x)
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
        # After TIME_WEIGHTED_SL_TRIGGER of max_hold_hours, tighten SL to limit prolonged losses
        # BUT only for losing/stagnant positions — NOT for profitable trailing-protected ones
        # Use a separate variable to avoid mutating the original SL fraction used by trailing stop
        sl_frac = self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT)
        sl_frac_tightened = sl_frac
        if self.entry_time is not None and self.position != 0:
            hours_held = (current_time - self.entry_time).total_seconds() / 3600
            max_hold = self.current_meta.get("max_hold_hours", MAX_HOLD_HOURS_DEFAULT)
            if _cfg_flag("TIME_WEIGHTED_SL_ENABLED", True, self.config):
                trigger_pct = float(_cfg_flag("TIME_WEIGHTED_SL_TRIGGER", 0.75, self.config))
                if hours_held >= max_hold * trigger_pct:
                    # Restrict tightening to losing or stagnant positions only
                    # Check if position is profitable (would mean trailing stop is active)
                    if self.position > 0:
                        pnl_pct_local = (current_price - self.entry_price) / self.entry_price if self.entry_price > 0 else 0
                    else:
                        pnl_pct_local = (self.entry_price - current_price) / self.entry_price if self.entry_price > 0 else 0
                    # Only tighten if NOT profitable (losing/stagnant)
                    # Profitable positions are protected by trailing stop instead
                    if pnl_pct_local <= 0:
                        if _cfg_flag("TIME_WEIGHTED_SL_PROGRESSIVE", True, self.config):
                            # Progressive: linear from 0% at trigger → 50% at 100% max_hold
                            progress = (hours_held - max_hold * trigger_pct) / (max_hold * (1 - trigger_pct))
                            progress = min(max(progress, 0.0), 1.0)
                            sl_frac_tightened = sl_frac * (1 - 0.5 * progress)  # 100% → 50%
                        else:
                            # Immediate: halve at trigger point
                            sl_frac_tightened = sl_frac * 0.5

        # Calculate SL/TP prices based on position direction
        # TP uses the dynamic volatility-adjusted fraction so that TP executes
        # during moderate moves (calm markets pull TP closer to entry), instead
        # of waiting for the wide static bracket target.
        tp_frac_eff = self._compute_dynamic_tp_frac(
            self.current_meta.get("take_profit_frac", TAKE_PROFIT_FRAC_DEFAULT),
            self._last_atr14 or 0.0,
        )
        if self.position > 0:  # Long
            sl_price = self.entry_price * (1 - sl_frac_tightened)
            tp_price = self.entry_price * (1 + tp_frac_eff)
        else:  # Short
            sl_price = self.entry_price * (1 + sl_frac_tightened)
            tp_price = self.entry_price * (1 - tp_frac_eff)

        # DEBUG: Log SL check details
        if self.position != 0:
            if self.position > 0:  # Long: trigger when price <= SL
                sl_trigger = current_price <= sl_price
            else:  # Short: trigger when price >= SL
                sl_trigger = current_price >= sl_price
            log_debug(
                f"[SL CHECK] pos={self.position:+.6f} entry={self.entry_price:.2f} "
                f"sl_frac={sl_frac:.6f} sl_frac_tightened={sl_frac_tightened:.6f} "
                f"hours_held={hours_held:.2f} max_hold*0.5={max_hold * 0.5:.2f} "
                f"sl_price={sl_price:.2f} current={current_price:.2f} "
                f"trigger={sl_trigger}"
            )

        if self.position > 0:  # Long
            if current_price <= sl_price:
                return "sl"
            if current_price >= tp_price:
                return "tp"
        else:  # Short
            if current_price >= sl_price:
                return "sl"
            if current_price <= tp_price:
                return "tp"

        # Trailing stop (Phase 2): raise SL to breakeven, then trail at ATR multiple.
        # Mirrors MockBroker._check_exit_conditions in simulate.py. Live only
        # sees the last price (no intra-bar high/low), so trail_extreme is
        # updated from current_price each iteration.
        if _cfg_flag("TRAILING_STOP_ENABLED", True, self.config) and self.position != 0:
            atr14 = self._last_atr14
            if atr14 and atr14 > 0:
                # Use original (untightened) SL fraction for trailing stop calculations
                # This ensures breakeven and trailing levels are based on initial risk
                sl_frac = self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT)
                atr_mult = float(_cfg_flag("TRAILING_ATR_MULT", 1.2, self.config))
                be_mult = float(_cfg_flag("TRAILING_BREAKEVEN_MULT", 1.0, self.config))
                trail_immediate = _cfg_flag("TRAILING_START_IMMEDIATE", True, self.config)
                
                # Minimum trailing distance to prevent too-tight trails
                min_trail_atr_mult = float(_cfg_flag("TRAILING_MIN_DISTANCE_ATR_MULT", 0.5, self.config))
                min_trail_dist = min_trail_atr_mult * atr14
                
                # Chandelier exit variant
                chandelier_enabled = _cfg_flag("TRAILING_CHANDELIER_ENABLED", False, self.config)
                chandelier_mult = float(_cfg_flag("TRAILING_CHANDELIER_MULT", 3.0, self.config))
                
                if self.trail_extreme <= 0:
                    self.trail_extreme = self.entry_price
                if self.position > 0:
                    self.trail_extreme = max(self.trail_extreme, current_price)

                    # DEBUG: Log trailing SL check details
                    profit_dist = current_price - self.entry_price
                    breakeven_price = self.entry_price * (1 + be_mult * sl_frac)
                    base_sl = self.entry_price * (1 - sl_frac)
                    trail_sl = self.trail_extreme - atr_mult * atr14
                    
                    # Minimum trailing distance: ensure trail_sl is at least min_trail_dist below trail_extreme
                    if self.position > 0:
                        min_allowed_sl = self.trail_extreme - min_trail_dist
                        if trail_sl > min_allowed_sl:
                            trail_sl = min_allowed_sl
                    
                    # Chandelier exit: trail from highest high - chandelier_mult * ATR
                    if chandelier_enabled:
                        chandelier_sl = self.trail_extreme - chandelier_mult * atr14
                        trail_sl = min(trail_sl, chandelier_sl)  # More conservative (lower SL)
                    
                    if trail_immediate:
                        # Trail from entry immediately, floor at initial SL until 1R, then breakeven
                        if profit_dist >= sl_frac * self.entry_price:
                            # 1R reached: floor at breakeven
                            floor_sl = max(base_sl, breakeven_price)
                        else:
                            # Before 1R: floor at initial SL
                            floor_sl = base_sl
                        eff_sl = max(floor_sl, trail_sl)
                    else:
                        # Legacy: only trail after 1R + breakeven
                        if profit_dist >= sl_frac * self.entry_price:
                            if current_price <= self.entry_price:
                                return "trailing_sl"
                            trail_sl = self.entry_price - atr_mult * atr14
                            if current_price <= trail_sl:
                                return "trailing_sl"
                        else:
                            breakeven_price = self.entry_price * (1 + be_mult * sl_frac)
                            if self.trail_extreme >= breakeven_price:
                                eff_sl = max(base_sl, trail_sl)
                                if current_price <= eff_sl and eff_sl > base_sl:
                                    return "trailing_sl"
                    
                    log_debug(
                        f"[TRAIL CHECK] pos=long trail_extreme={self.trail_extreme:.2f} "
                        f"atr14={atr14:.2f} profit_dist={profit_dist:.2f} "
                        f"breakeven={breakeven_price:.2f} base_sl={base_sl:.2f} "
                        f"trail_sl={trail_sl:.2f} eff_sl={eff_sl:.2f} "
                        f"current={current_price:.2f} "
                        f"profit>=1R={profit_dist >= sl_frac * self.entry_price} "
                        f"trail_active={eff_sl > base_sl} "
                        f"below_eff={current_price <= eff_sl} "
                        f"floor={floor_sl if trail_immediate else 'legacy'}"
                    )
                    
                    if current_price <= eff_sl:
                        return "trailing_sl"
                        
                else:
                    self.trail_extreme = min(self.trail_extreme, current_price)
                    profit_dist = self.entry_price - current_price

                    # DEBUG: Log trailing SL check details for short
                    breakeven_price = self.entry_price * (1 - be_mult * sl_frac)
                    base_sl = self.entry_price * (1 + sl_frac)
                    trail_sl = self.trail_extreme + atr_mult * atr14
                    
                    # Minimum trailing distance: ensure trail_sl is at least min_trail_dist above trail_extreme
                    max_allowed_sl = self.trail_extreme + min_trail_dist
                    if trail_sl < max_allowed_sl:
                        trail_sl = max_allowed_sl
                    
                    # Chandelier exit: trail from lowest low + chandelier_mult * ATR
                    if chandelier_enabled:
                        chandelier_sl = self.trail_extreme + chandelier_mult * atr14
                        trail_sl = max(trail_sl, chandelier_sl)  # More conservative (higher SL for short)
                    
                    if trail_immediate:
                        # Trail from entry immediately, floor at initial SL until 1R, then breakeven
                        if profit_dist >= sl_frac * self.entry_price:
                            # 1R reached: floor at breakeven
                            floor_sl = min(base_sl, breakeven_price)
                        else:
                            # Before 1R: floor at initial SL
                            floor_sl = base_sl
                        eff_sl = min(floor_sl, trail_sl)
                    else:
                        # Legacy: only trail after 1R + breakeven
                        if profit_dist >= sl_frac * self.entry_price:
                            if current_price >= self.entry_price:
                                return "trailing_sl"
                            trail_sl = self.entry_price + atr_mult * atr14
                            if current_price >= trail_sl:
                                return "trailing_sl"
                        else:
                            breakeven_price = self.entry_price * (1 - be_mult * sl_frac)
                            if self.trail_extreme <= breakeven_price:
                                eff_sl = min(base_sl, trail_sl)
                                if current_price >= eff_sl and eff_sl < base_sl:
                                    return "trailing_sl"
                    
                    log_debug(
                        f"[TRAIL CHECK] pos=short trail_extreme={self.trail_extreme:.2f} "
                        f"atr14={atr14:.2f} profit_dist={profit_dist:.2f} "
                        f"breakeven={breakeven_price:.2f} base_sl={base_sl:.2f} "
                        f"trail_sl={trail_sl:.2f} eff_sl={eff_sl:.2f} "
                        f"current={current_price:.2f} "
                        f"profit>=1R={profit_dist >= sl_frac * self.entry_price} "
                        f"trail_active={eff_sl < base_sl} "
                        f"above_eff={current_price >= eff_sl} "
                        f"floor={floor_sl if trail_immediate else 'legacy'}"
                    )
                    
                    if current_price >= eff_sl:
                        return "trailing_sl"

        # ── Model reversal exit: prioritized over liquidity emergency ──────────
        # If the model has flagged a weak reversal while we hold a position (and
        # wants to close/trim), skip the liquidity emergency gate so the downstream
        # weak-reversal handler can close at breakeven instead of the lib gate
        # force-closing at an adverse price. Liquidity snapshots are noisy (esp. on
        # testnet); a model-confirmed thesis invalidation is the stronger signal.
        _rev = getattr(self, "_last_refined_decision", None)
        if (
            _cfg_flag("WEAK_REVERSAL_EXIT_ENABLED", True, self.config)
            and self.position != 0
            and self._last_exit_trigger == "weak_reversal"
            and _rev is not None
            and getattr(_rev, "exit_action", "hold") in ("full_close", "partial_close")
        ):
            log_info(
                f"[EXIT PRIORITY] deferring to weak_reversal exit "
                f"(skipping liq_exit) pos={self.position:+.0f} "
                f"action={getattr(_rev, 'exit_action', 'hold')} "
                f"frac={getattr(_rev, 'exit_frac', 1.0):.2f}"
            )
            return None

        # Liquidity emergency override: fires LAST, only when book structure
        # is collapsing. This ensures SL/TP/trailing stop get the first chance
        # to exit at reasonable prices. Fail-open: stale or missing book data
        # never forces an exit.
        if _cfg_flag("GATE_LIQUIDITY_EXIT", True, self.config):
            liq_reason = self._liquidity_exit_gate(current_time)
            if liq_reason is not None:
                # Grace period: suppress liq_exit shortly after entry to avoid
                # "entry shock" - the book may be thin at entry but recover.
                grace_min = float(_cfg_flag("LIQ_EXIT_GRACE_PERIOD_MIN", 10, self.config))
                if self.entry_time is not None:
                    elapsed_min = (current_time - self.entry_time).total_seconds() / 60.0
                    if elapsed_min < grace_min:
                        log_debug(
                            f"Skipping liq_exit: {grace_min:.0f}min grace period "
                            f"(elapsed={elapsed_min:.1f}min)"
                        )
                        liq_reason = None
                if liq_reason is not None:
                    return liq_reason

        return None

    def _compute_dynamic_tp_frac(self, base_tp_frac: float, atr14: float) -> float:
        """Compute dynamic take-profit fraction based on volatility.

        - Base fraction comes from meta params.
        - TP distance adapts to ATR: tp_frac >= DYNAMIC_TP_ATR_MULT * ATR / entry_price
          (minimum distance to avoid whipsaw in volatile markets).
        - Clamp between DYNAMIC_TP_FRAC_MIN and DYNAMIC_TP_FRAC_MAX.
        """
        if self.entry_price <= 0 or atr14 <= 0:
            return base_tp_frac

        tp_atr_mult = float(_cfg_flag("DYNAMIC_TP_ATR_MULT", 0.5, self.config))
        tp_min = float(_cfg_flag("DYNAMIC_TP_FRAC_MIN", 0.01, self.config))
        tp_max = float(_cfg_flag("DYNAMIC_TP_FRAC_MAX", 0.10, self.config))
        tp_cap = float(_cfg_flag("DYNAMIC_TP_FRAC_CAP", 0.05, self.config))

        # Minimum TP fraction derived from ATR (prevents TP from being too tight)
        atr_frac = tp_atr_mult * atr14 / self.entry_price

        # Dynamic TP fraction: scale TP distance with ATR, but never exceed the
        # configured base take_profit_frac or the hard cap on effective TP fraction.
        tp_frac = max(tp_min, min(base_tp_frac, atr_frac, tp_cap))

        # Clamp
        tp_frac = max(tp_min, min(tp_frac, tp_max))

        return tp_frac

    def _sync_trailing_orders(self, current_price: float) -> None:
        """Sync trailing SL/TP levels to the exchange when moved meaningfully.

        Calculates the strategy's trailing SL and TP, then calls the broker's
        update methods only if the new price differs from the last synced
        exchange price by at least TRAILING_SL_UPDATE_THRESHOLD (hybrid
        approach — minimises API calls while keeping protection tight).
        """
        if self.position == 0:
            return

        atr14 = self._last_atr14
        if not atr14 or atr14 <= 0:
            return

        sl_frac = self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT)
        tp_frac = self.current_meta.get("take_profit_frac", TAKE_PROFIT_FRAC_DEFAULT)
        atr_mult = float(_cfg_flag("TRAILING_ATR_MULT", 1.2, self.config))
        be_mult = float(_cfg_flag("TRAILING_BREAKEVEN_MULT", 1.0, self.config))
        
        # Minimum trailing distance to prevent too-tight trails
        min_trail_atr_mult = float(_cfg_flag("TRAILING_MIN_DISTANCE_ATR_MULT", 0.5, self.config))
        min_trail_dist = min_trail_atr_mult * atr14
        
        # Chandelier exit variant
        chandelier_enabled = _cfg_flag("TRAILING_CHANDELIER_ENABLED", False, self.config)
        chandelier_mult = float(_cfg_flag("TRAILING_CHANDELIER_MULT", 3.0, self.config))
        
        # Adaptive or static trailing SL update threshold
        atr_pct = atr14 / current_price if current_price > 0 else 0
        if _cfg_flag("ADAPTIVE_TRAIL_UPDATE_ENABLED", True, self.config):
            # Add ATR to history
            self.atr_history.append(atr14)
            lookback = int(_cfg_flag("ADAPTIVE_TRAIL_UPDATE_LOOKBACK", 50, self.config))
            if len(self.atr_history) > lookback:
                self.atr_history = self.atr_history[-lookback:]
            # adaptive_trailing_threshold returns threshold as price fraction
            # Now accepts price parameter to convert ATR to fraction
            threshold = adaptive_trailing_threshold(
                pd.Series(self.atr_history),
                current_price,
                lookback=lookback,
                quantile=float(_cfg_flag("ADAPTIVE_TRAIL_UPDATE_QUANTILE", 0.5, self.config)),
                mult=float(_cfg_flag("ADAPTIVE_TRAIL_UPDATE_MULT", 0.1, self.config)),
                min_threshold=float(_cfg_flag("ADAPTIVE_TRAIL_UPDATE_MIN", 0.001, self.config)),
                max_threshold=float(_cfg_flag("ADAPTIVE_TRAIL_UPDATE_MAX", 0.01, self.config)),
            )
            log_debug(f"[ADAPTIVE TRAIL THRESHOLD] ATR={atr14:.2f} ({atr_pct:.4%}) -> threshold={threshold:.4%} (lookback={lookback})")
        else:
            threshold = float(_cfg_flag("TRAILING_SL_UPDATE_THRESHOLD", 0.002, self.config))

        if self.trail_extreme <= 0:
            self.trail_extreme = self.entry_price

        # Check for R-multiple partial exits (profit taking)
        self._check_partial_exits(current_price)

        # Calculate trailing SL — always compute trailing level, but only use it
        # if it improves over the initial bracket SL. This avoids the "breakeven
        # threshold" problem where SL stays at initial level until 1R profit.
        if self.position > 0:  # Long
            self.trail_extreme = max(self.trail_extreme, current_price)
            base_sl = self.entry_price * (1 - sl_frac)          # Initial bracket SL
            trail_sl = self.trail_extreme - atr_mult * atr14    # Trailing SL from peak
            
            # Minimum trailing distance
            min_allowed_sl = self.trail_extreme - min_trail_dist
            if trail_sl > min_allowed_sl:
                trail_sl = min_allowed_sl
            
            # Chandelier exit
            if chandelier_enabled:
                chandelier_sl = self.trail_extreme - chandelier_mult * atr14
                trail_sl = min(trail_sl, chandelier_sl)
            
            new_sl = max(base_sl, trail_sl)                     # Use the better (higher) SL

            # TP: Use initial bracket TP as wide safety net (not trailed)
            # Profit taking is handled by partial exits at 1R/2R/3R
            new_tp = self.entry_price * (1 + tp_frac)

        else:  # Short
            self.trail_extreme = min(self.trail_extreme, current_price)
            base_sl = self.entry_price * (1 + sl_frac)          # Initial bracket SL
            trail_sl = self.trail_extreme + atr_mult * atr14    # Trailing SL from trough
            
            # Minimum trailing distance
            max_allowed_sl = self.trail_extreme + min_trail_dist
            if trail_sl < max_allowed_sl:
                trail_sl = max_allowed_sl
            
            # Chandelier exit
            if chandelier_enabled:
                chandelier_sl = self.trail_extreme + chandelier_mult * atr14
                trail_sl = max(trail_sl, chandelier_sl)
            
            new_sl = min(base_sl, trail_sl)                     # Use the better (lower) SL

            # TP: Use initial bracket TP as wide safety net
            new_tp = self.entry_price * (1 - tp_frac)

        # Log significant loss detection before syncing — only warn when the
        # position is actually in drawdown (PnL negative beyond threshold),
        # not merely because price is far from the stop-loss while in profit.
        if self.entry_price > 0:
            if self.position > 0:  # Long: profit when price rises above entry
                pnl_pct = (current_price - self.entry_price) / self.entry_price
            else:  # Short: profit when price falls below entry
                pnl_pct = (self.entry_price - current_price) / self.entry_price
            if pnl_pct < -0.03:  # 3% drawdown threshold for significant loss warning
                logger.warning(
                    f"[SIGNIFICANT LOSS DETECTED] Symbol: {self.broker.symbol}, "
                    f"Entry: {self.entry_price}, Current: {current_price}, "
                    f"Last Synced SL: {self._last_synced_sl_price}, "
                    f"PnL from entry: {pnl_pct:.4%}, "
                    f"Position: {self.position}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )

        # Compute initial bracket SL for comparison (trailing only improves on this)
        base_sl = self.entry_price * (1 - sl_frac) if self.position > 0 else self.entry_price * (1 + sl_frac)

        # Only attempt SL update if trailing has actually improved the SL beyond initial bracket level
        # For long: new_sl > base_sl (trailing moved SL up)
        # For short: new_sl < base_sl (trailing moved SL down)
        sl_improved = (self.position > 0 and new_sl > base_sl) or (self.position < 0 and new_sl < base_sl)

        # Sync SL to exchange if trailing improved it and moved meaningfully from last synced
        if sl_improved and (self._last_synced_sl_price is None or abs(new_sl - self._last_synced_sl_price) / self._last_synced_sl_price >= threshold):
            now = time.time()
            if now - self._last_sl_update_ts >= 60:  # 1-min cooldown between updates
                success = self.broker.update_sl_order(self.broker.symbol, new_sl, threshold)
                if success:
                    self._last_synced_sl_price = new_sl
                    self._last_sl_update_ts = now
                    logger.info(
                        f"[SL MOVED] Symbol: {self.broker.symbol}, "
                        f"New SL: {new_sl:.6f}, "
                        f"Previous SL: {self._last_synced_sl_price or 'N/A'}, "
                        f"Change: {abs(new_sl - (self._last_synced_sl_price or new_sl)) / new_sl:.4%}, "
                        f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                    )
                else:
                    # On testnet, False often means "threshold not met" — not an error
                    if is_testnet_env():
                        logger.debug(
                            f"[SL SIMULATED - NO CHANGE] Symbol: {self.broker.symbol}, "
                            f"Target SL: {new_sl:.6f}, Last Synced: {self._last_synced_sl_price}, "
                            f"Threshold not met or directional guard failed (testnet)"
                        )
                    else:
                        logger.error(
                            f"[SL ORDER FAILED TO BE PLACED] Symbol: {self.broker.symbol}, "
                            f"Target SL: {new_sl:.6f}, "
                            f"Entry: {self.entry_price}, Current Price: {current_price}, "
                            f"Position: {self.position}, ATR: {atr14:.6f}, "
                            f"Trail Extreme: {self.trail_extreme:.6f}, "
                            f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                        )
            else:
                logger.debug(
                    f"[SL UPDATE SKIPPED - COOLDOWN] Symbol: {self.broker.symbol}, "
                    f"New SL: {new_sl:.6f}, "
                    f"Last Update: {now - self._last_sl_update_ts:.1f}s ago, "
                    f"Cooldown: 60s"
                )
        elif not sl_improved:
            logger.debug(
                f"[SL TRAILING NOT ACTIVE] Symbol: {self.broker.symbol}, "
                f"Trailing SL: {new_sl:.6f} not better than initial SL: {base_sl:.6f}, "
                f"Trail Extreme: {self.trail_extreme:.6f}, ATR: {atr14:.6f}"
            )
        else:
            logger.debug(
                f"[SL NO CHANGE NEEDED] Symbol: {self.broker.symbol}, "
                f"New SL: {new_sl:.6f}, Last Synced: {self._last_synced_sl_price:.6f}, "
                f"Change: {abs(new_sl - self._last_synced_sl_price) / self._last_synced_sl_price:.4%}, "
                f"Threshold: {threshold:.4%}"
            )

        # Sync TP to exchange (dynamic TP sizing based on current volatility)
        # In calm markets TP moves closer to entry so profit locks in early;
        # in volatile markets TP stays wider to avoid premature hits from noise.
        tp_new_frac = self._compute_dynamic_tp_frac(tp_frac, atr14)
        needs_update = (
            self._last_synced_tp_price is None
            or abs(self.entry_price * (1 + tp_new_frac * self.position) - self._last_synced_tp_price) / self._last_synced_tp_price
            >= threshold
        )

        if needs_update:
            if self.position > 0:
                new_tp = self.entry_price * (1 + tp_new_frac)
            else:
                new_tp = self.entry_price * (1 - tp_new_frac)
            
            success = self.broker.update_tp_order(self.broker.symbol, new_tp, threshold)
            if success:
                self._last_synced_tp_price = new_tp
                logger.info(
                    f"[TP SET] Symbol: {self.broker.symbol}, "
                    f"Dynamic TP: {new_tp:.6f}, "
                    f"Entry: {self.entry_price:.2f}, "
                    f"Distance: {abs(new_tp - self.entry_price) / self.entry_price:.2%}, "
                    f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                )
            else:
                if is_testnet_env():
                    logger.debug(
                        f"[TP SIMULATED] Symbol: {self.broker.symbol}, "
                        f"Dynamic TP: {new_tp:.6f} (testnet simulation)"
                    )
                else:
                    logger.error(
                        f"[TP ORDER FAILED] Symbol: {self.broker.symbol}, "
                        f"Dynamic TP: {new_tp:.6f}, Entry: {self.entry_price:.2f}, Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
                    )
        else:
            if self.position > 0:
                new_tp = self.entry_price * (1 + tp_new_frac)
            else:
                new_tp = self.entry_price * (1 - tp_new_frac)
            logger.debug(
                f"[TP NO CHANGE NEEDED] Symbol: {self.broker.symbol}, "
                f"Dynamic TP: {new_tp:.6f}, "
                f"Last Synced: {self._last_synced_tp_price:.6f}, "
                f"Change: {abs(new_tp - self._last_synced_tp_price) / self._last_synced_tp_price:.4%}, "
                f"Threshold: {threshold:.4%}"
            )

    def _check_partial_exits(self, current_price: float) -> bool:
        """
        Check and execute partial exits at R-multiple levels.
        
        Profit-taking schedule (configurable):
        - 1R: Close R_PARTIAL_FRACTIONS[0] (default 33%)
        - 2R: Close R_PARTIAL_FRACTIONS[1] (default 33%)  
        - 3R: Close R_PARTIAL_FRACTIONS[2] (default 34%)
        - Remaining: Let trailing SL protect
        
        Buffer: R_PARTIAL_THRESHOLD_BUFFER (default 5%) triggers at 0.95R, 1.95R, 2.95R
        
        Returns True if a partial exit was executed.
        """
        if not _cfg_flag("R_PARTIAL_EXITS_ENABLED", True, self.config):
            return False
            
        max_levels = int(_cfg_flag("R_PARTIAL_LEVELS", 3, self.config))
        fractions = _cfg_flag("R_PARTIAL_FRACTIONS", [0.33, 0.33, 0.34], self.config)
        buffer = float(_cfg_flag("R_PARTIAL_THRESHOLD_BUFFER", 0.05, self.config))
        
        if self.position == 0 or self._partial_exits_hit >= max_levels:
            return False

        sl_frac = self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT)
        initial_risk = self.entry_price * sl_frac
        current_gain = (current_price - self.entry_price) if self.position > 0 else (self.entry_price - current_price)

        # Check if we've hit the next R-level (with buffer)
        target_gain = self._next_partial_r_level * initial_risk * (1 - buffer)
        if current_gain >= target_gain:
            # Execute partial exit
            fraction = fractions[self._partial_exits_hit] if self._partial_exits_hit < len(fractions) else fractions[-1]
            fill_price = self.broker.close_position_fraction(self.broker.symbol, fraction=fraction)
            
            if fill_price is not None:
                self._partial_exits_hit += 1
                self._next_partial_r_level += 1
                
                remaining = 1.0 - sum(fractions[:self._partial_exits_hit])
                logger.info(
                    f"[PARTIAL EXIT {self._partial_exits_hit}/{max_levels} @ {self._partial_exits_hit}R] "
                    f"Symbol: {self.broker.symbol}, "
                    f"Side: {'LONG' if self.position > 0 else 'SHORT'}, "
                    f"Fraction: {fraction:.0%}, Fill: {fill_price:.2f}, "
                    f"Entry: {self.entry_price:.2f}, Gain: {current_gain/initial_risk:.2f}R, "
                    f"Remaining position: {remaining:.0%}"
                )
                return True
        
        return False

    def _execute_signal(self, signal: str, current_price: float, current_time: datetime, pred: float = 0.0, threshold: float = 0.0) -> None:
        """Execute trading signal."""
        # Exit if reversal
        if signal == "long" and self.position < 0:
            self._exit_position("reversal", current_price, current_time)
        elif signal == "short" and self.position > 0:
            self._exit_position("reversal", current_price, current_time)

        # Enter if flat
        if self.position == 0 and signal in ("long", "short"):
            self._enter_position(signal, current_price, current_time, pred=pred, threshold=threshold)

    # ── Hybrid 15m Entry Confirmation Filter ─────────────────────
    def _phase3_15m_confirm(self, side: str, price: float, timestamp: datetime,
                            pred: float = 0.0, threshold: float = 0.0,
                            abs_vol_ratio: float = 1.0) -> bool:
        """Validate a 1h tactical signal using 15m data (RSI, volume, momentum).

        Fetches recent 15m candles and computes:
          - RSI(14): reject longs when oversold/overbought; reject shorts when
            the 15m RSI is in a conflicting zone.
          - Momentum: require recent absolute price change >= threshold.
          - Volume z-score: require a volume spike above threshold.

        Returns True if the signal is confirmed; False blocks the entry.
        """
        if not CONFIRM_15M_ENABLED:
            return True

        try:
            df_15m = self.broker.get_historical_prices(SYMBOL, CONFIRM_15M_LIMIT, CONFIRM_15M_TF)
        except Exception as e:
            log_debug(f"15m confirmation fetch failed: {e}")
            return False

        if df_15m is None or len(df_15m) < CONFIRM_15M_LIMIT:
            log_warning(f"Insufficient 15m data for confirmation ({len(df_15m) if df_15m is not None else 0} bars < {CONFIRM_15M_LIMIT})")
            return False

        close_15m = df_15m["close"]
        volume_15m = df_15m["volume"]

        rsi_15m = compute_rsi(close_15m, period=CONFIRM_15M_RSI_PERIOD)
        momentum_15m = compute_momentum(close_15m, period=1)
        vol_zscore_15m = compute_volume_zscore(volume_15m)

        rsi_last = float(rsi_15m.iloc[-1]) if len(rsi_15m) else np.nan
        mom_last = float(momentum_15m.iloc[-1]) if len(momentum_15m) else np.nan

        # RSI regime checks (validate on the *latest* 15m candle).
        # Longs: RSI must be in neutral zone (not oversold / not overbought).
        # Shorts: RSI must be extended (overbought >= MAX or oversold <= MIN).
        # In trending markets, relax RSI bounds to allow trend-following entries.
        regime = self.current_meta.get("regime", "unknown")
        is_trend = (regime == "trend")
        
        rsi_min_long = getattr(self, "_adapted_rsi_min_long", CONFIRM_15M_RSI_MIN_LONG)
        rsi_max_long = getattr(self, "_adapted_rsi_max_long", CONFIRM_15M_RSI_MAX_LONG)
        rsi_min_short = getattr(self, "_adapted_rsi_min_short", CONFIRM_15M_RSI_MIN_SHORT)
        rsi_max_short = getattr(self, "_adapted_rsi_max_short", CONFIRM_15M_RSI_MAX_SHORT)
        
        if is_trend:
            rsi_max_long = max(rsi_max_long, CONFIRM_15M_RSI_MAX_LONG_TREND)
            rsi_min_short = min(rsi_min_short, CONFIRM_15M_RSI_MIN_SHORT_TREND)

        if side == "long":
            rsi_ok = (rsi_last >= rsi_min_long) and (rsi_last <= rsi_max_long)
        else:  # short
            rsi_ok = (rsi_last <= rsi_max_short) and (rsi_last >= rsi_min_short)

        # Track RSI for parameter adaptation
        if not np.isnan(rsi_last):
            self._param_adaptor.tracker.add_rsi(rsi_last)

        # Momentum must be aligned with the signal direction (not just abs magnitude).
        mom_ok = (
            mom_last >= CONFIRM_15M_MOMENTUM_MIN if side == "long"
            else mom_last <= -CONFIRM_15M_MOMENTUM_MIN
        )
        vol_ok = vol_zscore_15m >= CONFIRM_15M_VOLUME_MIN_ZSCORE

        # DEBUG diagnostics: which of the three Phase-3 checks failed
        print(
            f"[phase3 DEBUG] side={side} rsi_last={rsi_last:.4f} "
            f"rsi_ok={rsi_ok} (rsi_min={rsi_min_short if side != 'long' else rsi_min_long}, "
            f"rsi_max={rsi_max_short if side != 'long' else rsi_max_long}) "
            f"mom_last={mom_last:.6f} mom_ok={mom_ok} "
            f"vol_zscore={vol_zscore_15m:.4f} vol_ok={vol_ok}",
            flush=True,
        )

        return rsi_ok and mom_ok and vol_ok

    def _enter_position(self, side: str, price: float, timestamp: datetime, pred: float = 0.0, threshold: float = 0.0, abs_vol_ratio: float = 1.0) -> None:
        """Open new position with optional confidence-weighted stake scaling."""
        # Validate entry side against model-decided side (Improvement 5)
        model_side = self.current_meta.get("model_side")
        if model_side is not None and model_side != side:
            log_warning(
                f"Model side {model_side} disagrees with entry side {side}; skipping entry"
            )
            return
        # ATR-based risk position sizing (improvement #8)
        atr14_val = getattr(self, '_last_atr14', 0.0)
        price_val = float(price)
        # Position size from ATR-based risk model (1% equity risk per trade)
        position_size = self._atr_based_risk_position(equity=self.broker.get_equity(),
                                                       stop_loss_frac=self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT),
                                                       atr14=atr14_val, price=price_val)
        base_stake_frac = (
            self.current_meta["stake_long_frac"]
            if side == "long"
            else self.current_meta["stake_short_frac"]
        )
        stake_frac = base_stake_frac * position_size

        leverage = self.current_meta["recommended_leverage"]

        # Confidence-weighted scaling (Improvement 1) + dynamic sizing
        if threshold > 0 and pred != 0:
            stake_frac = self._confidence_scaled_stake(base_stake_frac, pred, threshold, abs_vol_ratio=abs_vol_ratio, model_confidence=self.current_meta.get("model_confidence", None))
        else:
            stake_frac = base_stake_frac

        # Enforce max_exposure_frac (Improvement 7): cap total position notional
        max_exposure = float(self.current_meta.get("max_exposure_frac", 1.0))
        leverage_val = float(leverage) if leverage is not None else 1.0
        max_stake_frac = max_exposure / leverage_val if leverage_val > 0 else max_exposure
        if max_stake_frac > 0 and stake_frac > max_stake_frac:
            log_debug(
                f"Max exposure cap {max_exposure:.2f} exceeded; "
                f"capping stake_frac {stake_frac:.4f} -> {max_stake_frac:.4f}"
            )
            stake_frac = max_stake_frac

        result = self.broker.open_position(
            side=side,
            stake_frac=stake_frac,
            leverage=leverage,
            stop_loss_frac=self.current_meta["stop_loss_frac"],
            take_profit_frac=self.current_meta["take_profit_frac"],
            margin_type=self.current_meta.get("margin_type", "CROSSED"),
        )
        if result is None or not getattr(result, "success", False):
            log_warning(f"Entry {side.upper()} FAILED: {getattr(result, 'error', 'no result')}")
            return

        # Initialize trailing sync state from bracket result
        data = getattr(result, "data", {}) or {}
        self._last_synced_sl_price = data.get("sl_price")
        self._last_synced_tp_price = data.get("tp_price")

        # Fallback: calculate from entry_price and meta if not provided by broker
        sl_frac = self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT)
        tp_frac = self.current_meta.get("take_profit_frac", TAKE_PROFIT_FRAC_DEFAULT)
        entry_price = self.entry_price  # Will be set from actual_pos below, but use price for now
        if self._last_synced_sl_price is None:
            if side == "long":
                self._last_synced_sl_price = round(price * (1 - sl_frac), 2)
            else:
                self._last_synced_sl_price = round(price * (1 + sl_frac), 2)
        if self._last_synced_tp_price is None:
            if side == "long":
                self._last_synced_tp_price = round(price * (1 + tp_frac), 2)
            else:
                self._last_synced_tp_price = round(price * (1 - tp_frac), 2)

        # Also sync to broker for testnet simulation
        if hasattr(self.broker, "_last_synced_sl_price"):
            self.broker._last_synced_sl_price = self._last_synced_sl_price
        if hasattr(self.broker, "_last_synced_tp_price"):
            self.broker._last_synced_tp_price = self._last_synced_tp_price

        # Reconcile from broker's actual fill (source of truth)
        actual_pos = self.broker.get_position()
        self.position = 1.0 if side == "long" else -1.0
        self.entry_price = (actual_pos.entry_price if actual_pos else None) or price
        self.entry_time = timestamp
        qty = abs(actual_pos.amount) if actual_pos else 0.0
        self._initial_qty = qty

        # Phase 2/3 state: fresh entry resets streaks, trail, scale count
        self.last_entry_time = timestamp
        self.trail_extreme = 0.0
        self.scale_count = 0
        self.same_dir_streak = 0
        self.reversal_streak = 0
        self._partial_exits_hit = 0
        self._next_partial_r_level = 1

        # Market snapshot at signal time
        bid, ask, mid = 0.0, 0.0, 0.0
        if hasattr(self.broker, "get_market_snapshot"):
            bid, ask, mid = self.broker.get_market_snapshot()

        # Granular costs from broker result
        data = getattr(result, "data", {}) or {}
        commission = data.get("commission", 0.0)
        slippage = data.get("slippage", 0.0)

        # Create trade record with full timing/market/cost data
        self.current_trade = log_trade_entry(
            signal_time=timestamp,
            order_submit_time=timestamp,
            exchange_ack_time=timestamp,
            fill_time=timestamp,
            symbol="BTCUSDT",
            side=side,
            bid=bid,
            ask=ask,
            mid=mid,
            requested_price=self.entry_price,
            fill_price=self.entry_price,
            qty=qty,
            stake_frac=stake_frac,
            leverage=leverage,
            stop_loss=self.current_meta["stop_loss_frac"],
            take_profit=self.current_meta["take_profit_frac"],
            max_hold_hours=self.current_meta["max_hold_hours"],
            regime=self.current_meta["regime"],
            tactical_pred=self._last_tactical_pred,
            decision_meta=self.current_meta.copy(),
            equity_before=self.broker.get_equity(),
        )

        log_info(f"LIVE ENTRY {side.upper()} @ {self.entry_price:.2f} | Meta: {json.dumps(self.current_meta, default=str)}")

    def _scale_in_live(self, signal: str, price: float, timestamp: datetime, pred: float = 0.0, threshold: float = 0.0, abs_vol_ratio: float = 1.0) -> None:
        """Scale into an open position on a same-direction signal.

        Adds SCALE_STAKE_FRAC-sized stake (optionally confidence-scaled) via
        broker.scale_in, re-reconciles from the broker's actual fill, and re-
        places the TP/SL bracket on the enlarged position.
        """
        if self.position == 0 or self.current_trade is None:
            return
        if not _cfg_flag("SCALING_ENABLED", True, self.config):
            return

        self.same_dir_streak += 1
        confirm_bars = int(_cfg_flag("SCALE_CONFIRM_BARS", 2, self.config))
        if self.same_dir_streak < confirm_bars:
            return
        if self.scale_count >= int(_cfg_flag("MAX_SCALE_COUNT", 2, self.config)):
            self.same_dir_streak = 0
            return

        # Require minimum profit before scaling in (SCALE_MIN_PROFIT_R in R-multiples)
        min_profit_r = float(_cfg_flag("SCALE_MIN_PROFIT_R", 0.5, self.config))
        sl_frac = self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT)
        initial_risk = self.entry_price * sl_frac
        current_gain = (price - self.entry_price) if self.position > 0 else (self.entry_price - price)
        gain_r = current_gain / initial_risk if initial_risk > 0 else 0.0
        if gain_r < min_profit_r:
            log_debug(f"Scale-in skipped: profit {gain_r:.2f}R < minimum {min_profit_r:.2f}R")
            return

        # Scale-in quantity with model scale-up fraction or config default
        base_qty = self._initial_qty or abs(self.current_trade.get("qty", 0.0))
        scale_up_frac = float(getattr(self, "scale_up_frac", None) or _cfg_flag("SCALE_STAKE_FRAC", 0.33, self.config))
        add_qty = base_qty * scale_up_frac
        if threshold > 0 and pred != 0 and add_qty > 0:
            conf_factor = self._confidence_scaled_stake(1.0, pred, threshold, abs_vol_ratio=abs_vol_ratio, model_confidence=self.current_meta.get("model_confidence", None))
            add_qty = add_qty * conf_factor
        if add_qty <= 0:
            return

        broker_side = "BUY" if self.position > 0 else "SELL"
        result = self.broker.scale_in(self.broker.symbol, broker_side, add_qty)
        if result is None or not getattr(result, "amount", None):
            log_warning(f"Scale-in {signal.upper()} FAILED: {getattr(result, 'error', 'no result')}")
            self.same_dir_streak = 0
            return

        # Reconcile from broker's actual fill
        actual_pos = self.broker.get_position()
        if actual_pos is not None:
            self.entry_price = actual_pos.entry_price or self.entry_price
            self._initial_qty = abs(actual_pos.amount)
            self.current_trade["qty"] = self._initial_qty
        self.scale_count += 1
        self.same_dir_streak = 0

        # Preserve trailing progress before bracket replacement
        # Calculate current trailing SL/TP to compare with new initial bracket
        atr14 = self._last_atr14
        sl_frac = self.current_meta.get("stop_loss_frac", STOP_LOSS_FRAC_DEFAULT)
        tp_frac = self.current_meta.get("take_profit_frac", TAKE_PROFIT_FRAC_DEFAULT)
        atr_mult = float(_cfg_flag("TRAILING_ATR_MULT", 1.2, self.config))
        
        preserved_sl = None
        preserved_tp = None
        if atr14 and atr14 > 0 and self.trail_extreme > 0:
            if self.position > 0:  # Long
                trail_sl = self.trail_extreme - atr_mult * atr14
                initial_risk = self.entry_price * sl_frac
                current_gain = self.trail_extreme - self.entry_price
                if current_gain >= 2 * initial_risk:
                    tp_trail = self.entry_price + current_gain * 0.5
                    trail_tp = max(self.entry_price * (1 + tp_frac), tp_trail)
                else:
                    trail_tp = self.entry_price * (1 + tp_frac)
            else:  # Short
                trail_sl = self.trail_extreme + atr_mult * atr14
                initial_risk = self.entry_price * sl_frac
                current_gain = self.entry_price - self.trail_extreme
                if current_gain >= 2 * initial_risk:
                    tp_trail = self.entry_price - current_gain * 0.5
                    trail_tp = min(self.entry_price * (1 - tp_frac), tp_trail)
                else:
                    trail_tp = self.entry_price * (1 - tp_frac)
            preserved_sl = trail_sl
            preserved_tp = trail_tp

        # Re-place TP/SL bracket on the enlarged position
        try:
            self.broker.replace_bracket_order(
                self.broker.symbol,
                self._initial_qty,
                broker_side,
                tp_frac=tp_frac,
                sl_frac=sl_frac,
            )
            # Sync trailing state after bracket replacement
            # Use the better of (new initial bracket, preserved trailing) to avoid losing progress
            pos = self.broker.get_position()
            if pos and pos.entry_price:
                entry_price = pos.entry_price
                if self.position > 0:
                    initial_tp = round(entry_price * (1 + tp_frac), 2)
                    initial_sl = round(entry_price * (1 - sl_frac), 2)
                    # Use better (higher) SL and (higher) TP
                    self._last_synced_tp_price = max(initial_tp, round(preserved_tp, 2)) if preserved_tp else initial_tp
                    self._last_synced_sl_price = max(initial_sl, round(preserved_sl, 2)) if preserved_sl else initial_sl
                else:
                    initial_tp = round(entry_price * (1 - tp_frac), 2)
                    initial_sl = round(entry_price * (1 + sl_frac), 2)
                    # Use better (lower) SL and (lower) TP
                    self._last_synced_tp_price = min(initial_tp, round(preserved_tp, 2)) if preserved_tp else initial_tp
                    self._last_synced_sl_price = min(initial_sl, round(preserved_sl, 2)) if preserved_sl else initial_sl
                # Also sync to broker
                if hasattr(self.broker, "_last_synced_sl_price"):
                    self.broker._last_synced_sl_price = self._last_synced_sl_price
                if hasattr(self.broker, "_last_synced_tp_price"):
                    self.broker._last_synced_tp_price = self._last_synced_tp_price
                # Pre-compute trailing values for logging (avoids f-string format specifier bug)
                trailing_sl_str = f"{preserved_sl:.2f}" if preserved_sl is not None else "N/A"
                trailing_tp_str = f"{preserved_tp:.2f}" if preserved_tp is not None else "N/A"
                log_info(
                    f"[SCALE-IN BRACKET] Symbol: {self.broker.symbol}, "
                    f"Entry: {entry_price:.2f}, Initial SL: {initial_sl:.2f}, "
                    f"Trailing SL: {trailing_sl_str}, "
                    f"Synced SL: {self._last_synced_sl_price:.2f}, "
                    f"Initial TP: {initial_tp:.2f}, Trailing TP: {trailing_tp_str}, "
                    f"Synced TP: {self._last_synced_tp_price:.2f}"
                )
        except Exception as e:
            log_warning(f"replace_bracket_order after scale-in failed: {e}")

        log_info(
            f"LIVE SCALE-IN {signal.upper()} +{add_qty:.6f} -> {self._initial_qty:.6f} "
            f"@ {self.entry_price:.2f} (scale #{self.scale_count})"
        )

    def _handle_opposite_live(self, signal: str, price: float, timestamp: datetime) -> None:
        """Opposite-direction signal while in position.

        Disabled (legacy): no-op on opposite signal (live never flips).
        Enabled: first reversal partially closes PARTIAL_EXIT_FRACTION; on the
        REVERSAL_FULL_CLOSE_STREAK-th consecutive reversal, full close + flip.
        Mirrors MockBroker._handle_reversal in simulate.py.
        """
        if self.position == 0:
            return

        if not _cfg_flag("PARTIAL_EXIT_ENABLED", True, self.config):
            # Legacy: ignore opposite signals while in position (live never flips)
            self.same_dir_streak = 0
            self.reversal_streak = 0
            return

        self.same_dir_streak = 0
        self.reversal_streak += 1
        if self.reversal_streak >= int(_cfg_flag("REVERSAL_FULL_CLOSE_STREAK", 2, self.config)):
            # Persistent reversal: full close, then flip if signal persists
            self.reversal_streak = 0
            self._exit_position("reversal", price, timestamp)
            if self.position == 0 and signal in ("long", "short"):
                self._enter_position(signal, price, timestamp)
        else:
            # First reversal: close PARTIAL_EXIT_FRACTION, keep the rest
            fraction = float(_cfg_flag("PARTIAL_EXIT_FRACTION", 0.33, self.config))
            fill_price = self.broker.close_position_fraction(self.broker.symbol, fraction)
            if fill_price is not None and self.current_trade is not None:
                qty = abs(self.current_trade.get("qty", 0.0))
                self.current_trade["qty"] = qty * (1.0 - fraction)
                if self._initial_qty > 0:
                    self._initial_qty *= (1.0 - fraction)
                log_info(
                    f"LIVE PARTIAL EXIT {signal.upper()} {fraction:.0%} @ {fill_price:.2f} "
                    f"| qty {self.current_trade['qty']:.6f}"
                )
            else:
                log_warning(f"Partial exit {signal.upper()} failed (no fill)")

    def _exit_position(self, reason: str, price: float, timestamp: datetime) -> None:
        """Close current position."""
        if self.position == 0:
            return

        # Initialize all variables that might be used later
        avg_expected_profit = 0.0
        effective_cost = 0.0
        spread = slippage = commission = financing = 0.0
        trade_id = ""
        notional = 0.0
        raw_pnl = 0.0
        entry_price = 0.0
        side = "long" if self.position > 0 else "short"

        # Delegate to broker; broker.close_position() uses its own symbol/position
        close_result = self.broker.close_position()
        actual_fill = close_result.fill_price if close_result else (price if close_result is None else 0.0)

        if self.current_trade:
            entry_price = self.entry_price or actual_fill
            notional = abs(self.current_trade.get("qty", 0.0)) or 1.0
            raw_pnl = (
                (actual_fill - entry_price) * notional
                if self.position > 0
                else (entry_price - actual_fill) * notional
            )
            equity_before = self.current_trade.get("equity_before") or 1.0

            # Market snapshot at exit time
            bid, ask, mid = 0.0, 0.0, 0.0
            if hasattr(self.broker, "get_market_snapshot"):
                bid, ask, mid = self.broker.get_market_snapshot()

            # Granular costs from broker result
            spread = close_result.spread if close_result else 0.0
            slippage = close_result.slippage if close_result else 0.0
            commission = close_result.commission if close_result else 0.0
            financing = close_result.financing if close_result else 0.0

            # Average expected trade profit: use probability-weighted expectation
            # based on model prediction magnitude and historical win rate for the regime
            take_profit_frac = self.current_meta.get("take_profit_frac", 0.02)
            stop_loss_frac = self.current_meta.get("stop_loss_frac", 0.02)
            regime = self.current_meta.get("regime", "trend")
            
            # Heuristic win rate by regime (could be enhanced with historical tracking)
            regime_win_rates = {
                "trend": 0.45,
                "mean_reversion": 0.55,
                "chop": 0.40,
                "unknown": 0.42,
            }
            win_rate = regime_win_rates.get(regime, 0.42)
            
            # Model prediction confidence scales the win rate
            pred_confidence = min(abs(self._last_tactical_pred or 0.0) / 0.02, 1.0)  # normalize to ~2%
            win_rate_adj = win_rate * (0.8 + 0.4 * pred_confidence)  # 80%-120% of base
            
            # Probability-weighted expected profit per trade
            avg_win = take_profit_frac
            avg_loss = stop_loss_frac
            expected_profit_frac = win_rate_adj * avg_win - (1 - win_rate_adj) * avg_loss
            
            # Floor at 0 (don't log negative expectation for risk management)
            expected_profit_frac = max(expected_profit_frac, 0.0)
            avg_expected_profit = equity_before * expected_profit_frac

            log_trade_exit(
                trade=self.current_trade,
                exit_price=actual_fill,
                exit_reason=reason,
                pnl=raw_pnl,
                pnl_pct=raw_pnl / equity_before if equity_before else 0.0,
                equity_after=self.broker.get_equity(),
                spread=spread,
                slippage=slippage,
                commission=commission,
                financing=financing,
                avg_expected_trade_profit=avg_expected_profit,
            )

            # Log cost and edge summaries to CSV + logger
            trade_id = self.current_trade.get("fill_time", "")[:19].replace("-", "").replace(":", "").replace("T", "") or "0"
            effective_cost = spread + slippage + commission + financing
            log_cost_summary(
                trade_id=trade_id,
                side=side,
                spread_cost=spread,
                commission=commission,
                slippage=slippage,
                financing=financing,
                total_cost=effective_cost,
            )
            notional = abs(self.current_trade.get("qty", 0.0) or 1.0) * self.entry_price
            log_edge_summary(
                trade_id=trade_id,
                pred=self._last_tactical_pred,
                notional=notional,
                expected_profit=avg_expected_profit,
                total_cost=effective_cost,
            )
        
        # Cost-to-Edge tracking
        if _cfg_flag("COST_TRACKING_ENABLED", True, self.config):
            cost_ratio = effective_cost / max(avg_expected_profit, 1e-8) if avg_expected_profit > 0 else 0.0
            
            # Track slippage by time-of-day window
            if _cfg_flag("COST_SLIPPAGE_TOD_ENABLED", True, self.config):
                hour = timestamp.hour
                if 0 <= hour < 6:
                    tod_window = "00-06"
                elif 6 <= hour < 12:
                    tod_window = "06-12"
                elif 12 <= hour < 18:
                    tod_window = "12-18"
                else:
                    tod_window = "18-24"
                
                if tod_window not in self._slippage_tod_history:
                    self._slippage_tod_history[tod_window] = []
                self._slippage_tod_history[tod_window].append(slippage / max(notional, 1e-8))
                # Keep only last 50 samples per window
                if len(self._slippage_tod_history[tod_window]) > 50:
                    self._slippage_tod_history[tod_window] = self._slippage_tod_history[tod_window][-50:]
            
            self._cost_history.append({
                "trade_id": trade_id,
                "timestamp": timestamp.isoformat(),
                "side": side,
                "spread": spread,
                "slippage": slippage,
                "commission": commission,
                "financing": financing,
                "total_cost": effective_cost,
                "notional": notional,
                "expected_profit": avg_expected_profit,
                "cost_ratio": cost_ratio,
            })
            # Keep last 100 trades
            if len(self._cost_history) > 100:
                self._cost_history = self._cost_history[-100:]
            
            # Track recent cost ratios for stake power adjustment
            self._recent_cost_ratios.append(cost_ratio)
            if len(self._recent_cost_ratios) > 20:
                self._recent_cost_ratios = self._recent_cost_ratios[-20:]
            
            log_debug(
                f"[COST TRACKING] trade_id={trade_id} cost_ratio={cost_ratio:.3f} "
                f"slippage={slippage:.4f} spread={spread:.4f} commission={commission:.4f} "
                f"financing={financing:.4f} expected_profit={avg_expected_profit:.4f}"
            )

                # Circuit breaker: track daily PnL and consecutive losses
        self._daily_pnl += raw_pnl
        if raw_pnl < 0:
            self._consecutive_losses += 1
            log_debug(f"[CIRCUIT BREAKER] Consecutive losses: {self._consecutive_losses}")
        else:
            self._consecutive_losses = 0
            log_debug(f"[CIRCUIT BREAKER] Winning trade, consecutive losses reset to 0")

        # ── Rolling trade history for drift detection ─────────────────────
        self._rolling_trades.append({"pnl": raw_pnl, "reason": reason})
        if len(self._rolling_trades) > 100:
            self._rolling_trades = self._rolling_trades[-100:]

        log_info(f"LIVE EXIT {reason.upper()} @ {actual_fill:.2f}")

        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = None
        self.current_trade = None

        # Keep last_entry_time from entry for cooldown (not reset on exit)
        # Reset streaks/trail/scale
        self.trail_extreme = 0.0
        self.scale_count = 0
        self.same_dir_streak = 0
        self.reversal_streak = 0
        self._initial_qty = 0.0
        self._partial_exits_hit = 0
        self._next_partial_r_level = 1

        # Reset hybrid sync state
        self._last_synced_sl_price = None
        self._last_synced_tp_price = None
        self._last_sl_update_ts = 0.0


# ── Utility Functions ───────────────────────────────────────────────────
def get_default_meta() -> Dict[str, Any]:
    """Return default meta-parameters."""
    return DEFAULT_META.copy()


def validate_meta_params(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and sanitize meta-parameters."""
    validated = DEFAULT_META.copy()
    for key, default_val in DEFAULT_META.items():
        if key in meta:
            val = meta[key]
            # Type conversion and bounds checking
            if isinstance(default_val, float):
                validated[key] = float(val)
            elif isinstance(default_val, int):
                validated[key] = int(val)
            else:
                validated[key] = val

    # Bounds
    validated["stake_long_frac"] = np.clip(validated["stake_long_frac"], 0.01, 0.5)
    validated["stake_short_frac"] = np.clip(validated["stake_short_frac"], 0.01, 0.5)
    validated["stop_loss_frac"] = np.clip(validated["stop_loss_frac"], 0.005, 0.1)
    validated["take_profit_frac"] = np.clip(validated["take_profit_frac"], 0.01, 0.2)
    validated["max_hold_hours"] = np.clip(validated["max_hold_hours"], 0.5, 24.0)
    validated["recommended_leverage"] = np.clip(validated["recommended_leverage"], 1.0, 10.0)

    return validated