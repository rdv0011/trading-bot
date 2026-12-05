from basestrategy import BaseStrategy
import time as _time
import traceback
from dataclasses import replace
from typing import Optional
import numpy as np
from binancebasebroker import SIGNAL_HOLD, SIGNAL_LONG, SIGNAL_SHORT, MARKET_TYPE_SPOT
from mlio import MODEL_DIR
from mltrainingcore import make_features, make_labels, get_features
from timeframe_config import TIMEFRAMES
from tactical.tacticalml import TacticalML
from strategic.strategicml import StrategicML
from decision_model import DecisionModel, RefinedDecision
from positionmanager import PositionManager
from riskguard import RiskGuard

STRATEGIC_HISTORY_CANDLES = 300
TACTICAL_HISTORY_CANDLES_MULTIPLIER = 2


class MissingHistoricalDataError(Exception):
    pass


class DualMLStrategy(BaseStrategy):

    def initialize(self):
        self.asset = self.parameters.get("asset_symbol", "BTC")
        self.market_type = self.parameters.get("market_type", "futures")
        self._iteration_count = 0

        self.tf_cfg_tactical = TIMEFRAMES[self.parameters.get("tactical_timeframe", "5m")]
        self.tf_cfg_strategic = TIMEFRAMES[self.parameters.get("strategic_timeframe", "1h")]

        tactical_init_length = self.compute_required_history(self.tf_cfg_tactical)

        self.log_message(
            f"⏱ DualMLStrategy | tactical={self.tf_cfg_tactical.name} "
            f"strategic={self.tf_cfg_strategic.name}"
        )

        df_hist = self.get_historical_prices(
            self.asset, tactical_init_length, self.tf_cfg_tactical.name
        )
        if df_hist is None or len(df_hist) == 0:
            raise MissingHistoricalDataError(
                f"No historical data for {self.asset} @ {self.tf_cfg_tactical.name}"
            )

        df_hist = make_features(df_hist, self.tf_cfg_tactical)
        df_hist = make_labels(df_hist, self.tf_cfg_tactical)
        features = get_features(df_hist)

        model_params = self.parameters.get("model_params", {"iterations": 300, "verbose": False})

        self.tactical_ml = TacticalML(
            model_params=model_params,
            tf_cfg=self.tf_cfg_tactical,
            logger=self.log_message,
        )
        self.tactical_ml.warmup(df_hist, features)

        model_dir = self.parameters.get("model_dir", MODEL_DIR)
        self.strategic_ml = StrategicML(
            model_dir=model_dir,
            tf_cfg=self.tf_cfg_strategic,
            logger=self.log_message,
        )

        if not self.strategic_ml.is_ready:
            self.log_message(
                "⚠️ StrategicML has no trained model yet. "
                "Run: python strategic/strategictraining.py"
            )

        self.position_manager = PositionManager(
            broker=self._broker,
            asset=self.asset,
            quote_symbol=self.quote_asset_symbol,
            logger=self.log_message,
        )

        self.risk_guard = RiskGuard(
            max_daily_loss_frac=self.parameters.get("max_daily_loss_frac", 0.05),
            max_drawdown_frac=self.parameters.get("max_drawdown_frac", 0.15),
            max_leverage=self.parameters.get("max_leverage", 10.0),
        )

        # --- DecisionModel: model-centric parameter replacement ---
        self.decision_model: Optional[DecisionModel] = None
        if self.strategic_ml.metadata:
            self.decision_model = DecisionModel.from_strategic_model(
                self.strategic_ml, self.tf_cfg_tactical
            )
            if self.decision_model is not None:
                self.log_message(
                    "✅ DecisionModel initialized (model-centric parameters enabled)"
                )
            else:
                self.log_message(
                    "⚠️ DecisionModel creation failed — falling back to static params"
                )
        else:
            self.log_message(
                "⚠️ No strategic metadata available — DecisionModel disabled"
            )

        self.log_message("✅ DualMLStrategy initialized")

    def on_trading_iteration(self):
        self._iteration_count += 1
        self._iteration_start = _time.time()
        self.log_message(f"🔄 Iteration #{self._iteration_count} starting")
        current_equity = self.get_cash()
        if not self.risk_guard.update(current_equity):
            self.log_message(f"🛑 RiskGuard halted trading — equity={current_equity:.2f}")
            if self.position_manager.has_position:
                self.position_manager.emergency_close_live()
            return

        lev = self._broker.get_position_leverage(self._pair_asset_symbol(self.asset))
        lev_str = f" | leverage={lev}x" if lev is not None else ""
        if self.position_manager.has_position:
            pos = self.get_position(self.asset)
            if pos is not None and pos.amount is not None:
                direction = "LONG" if pos.amount > 0 else "SHORT"
                self.log_message(
                    f"Position | {direction} {abs(pos.amount)} {self.asset} @ {pos.entry_price:.2f}{lev_str}"
                )
            else:
                self.log_message(f"Position | FLAT{lev_str}")
        else:
            self.log_message(f"Position | FLAT{lev_str}")

        df_tactical = self.get_historical_prices(
            self.asset,
            self.tf_cfg_tactical.max_history_candles,
            self.tf_cfg_tactical.name,
        )
        if df_tactical is None or len(df_tactical) < self.tf_cfg_tactical.min_feature_candles:
            self.log_message("❌ Insufficient tactical data, skipping")
            return

        df_strategic = self.get_historical_prices(
            self.asset,
            STRATEGIC_HISTORY_CANDLES,
            self.tf_cfg_strategic.name,
        )
        if df_strategic is None or len(df_strategic) < 50:
            self.log_message("❌ Insufficient strategic data, skipping")
            return

        df_tactical_raw = df_tactical
        df_tactical = make_features(df_tactical, self.tf_cfg_tactical)
        df_tactical = make_labels(df_tactical, self.tf_cfg_tactical)
        features = get_features(df_tactical)

        df_pred = make_features(df_tactical_raw, self.tf_cfg_tactical).iloc[[-1]]

        tactical_signal = self.tactical_ml.fit_and_predict(df_tactical, df_pred, features)

        strategic_decision = self.strategic_ml.predict(df_strategic)
        strategic_decision = replace(
            strategic_decision,
            recommended_leverage=self.risk_guard.clamp_leverage(strategic_decision.recommended_leverage),
        )

        # --- DecisionModel refinement ---
        refined: Optional[RefinedDecision] = None
        if self.decision_model is not None:
            # Get a simple ATR proxy using price range (since we may not have OHLC)
            # In a full implementation, this would use true ATR calculation
            atr14 = float(np.std(df_tactical["close"])) if len(df_tactical) > 14 else 0.0
            entry_price = float(df_tactical["close"].iloc[-1])

            refined = self.decision_model.refine(
                tactical_signal=tactical_signal,
                strategic_decision=strategic_decision,
                atr14=atr14,
                entry_price=entry_price,
                pred_history=self.decision_model._pred_history,
            )
            self.log_message(
                f"🧠 DecisionModel refine: enter={refined.enter} side={refined.side} "
                f"TP={refined.tp_frac:.2%} SL={refined.sl_frac:.2%} "
                f"regime={refined.regime} conf={refined.confidence:.2f}"
            )

        if self.market_type.lower() == MARKET_TYPE_SPOT and tactical_signal.signal == SIGNAL_SHORT:
            tactical_signal = type(tactical_signal)(
                signal=SIGNAL_HOLD,
                prediction=tactical_signal.prediction,
                min_threshold=tactical_signal.min_threshold,
                max_threshold=tactical_signal.max_threshold,
            )

        self.log_message(
            f"Tactical | signal={tactical_signal.signal.upper()} "
            f"pred={tactical_signal.prediction:.6f} "
            f"min={tactical_signal.min_threshold:.6f} max={tactical_signal.max_threshold:.6f}"
        )
        self.log_message(
            f"Strategic | allow={strategic_decision.allow_trading} "
            f"regime={strategic_decision.market_regime} "
            f"vol={strategic_decision.volatility_state} "
            f"leverage={strategic_decision.recommended_leverage:.1f}x "
            f"exposure={strategic_decision.max_exposure_frac:.2f}"
        )

        current_price = self.get_last_price(self.asset)
        self.position_manager.on_signal(tactical_signal, strategic_decision, current_price, refined)
        elapsed = _time.time() - self._iteration_start
        self.log_message(f"✅ Iteration #{self._iteration_count} complete ({elapsed:.1f}s)")

    def on_abrupt_closing(self):
        try:
            self.log_message("⚠️ Abrupt closing — emergency position close")
            self.position_manager.emergency_close_live()
        except Exception as e:
            self.log_message(f"❌ Emergency close error: {e}")
            self.log_message(traceback.format_exc())
