# Starter Kit

A minimal, cleaned-up version of the trading-bot repository, containing the core
Binance broker infrastructure and fun‑control utilities (fan control, keep‑awake).

## Requirements

- Python 3.10+
- Binance API keys (set via `.env`)

## Install dependencies

```bash
pip install -r requirements.txt
```

## Run

The main entry point is `main.py`:

```bash
python main.py
```

Options (see `main.py --help` for full details):

- `--strategy` / `--mode` – choose between the built‑in strategies
  (e.g., `basestrategy`, `dualml`, `strategic`, `tactical`).
- `--broker` / `--market` – select Binance spot or futures mode.
- `--backtest` / `--simulate` – run a backtest/simulation without live orders.

Example (live futures bot):

```bash
python main.py --broker futures --strategy tactical
```

## Fun control

- **Fan control**: scripts in `fancontrol/` (e.g., `fan_pwm.py`) control the
  system fan speed. A systemd unit file `fan-pwm.service` is provided.
- **Keep‑awake**: scripts in `keepawake/` prevent the system from sleeping.

## Layout

- `binance*broker.py` – Binance broker implementations (spot/futures/base).
- `basestrategy.py`, `dualmlstrategy.py`, `mlstrategy.py`, `strategic/`,
  `tactical/` – strategy implementations.
- `positionmanager.py`, `riskguard.py` – position and risk utilities.
- `model/` – pre‑trained models (strategy meta models).

This starter kit strips out tests, plan documents, sample data, and caches
to keep the focus on the core trading infrastructure.