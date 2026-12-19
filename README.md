# AIxTech Crypto Trading System v210-Enhanced

> Enhanced paper-only automated cryptocurrency trading information system with advanced multi-factor adaptive strategies per asset class, refined indicators (Coppock Curve proxy, Balance of Power proxy, Elder Impulse System proxy, refined multi-horizon adaptive weighting), advanced anomaly detection, and strengthened zero-trust cyber/data security architecture. Research and educational purposes only. Builds on v209 and prior + modular patterns from zeekiankok92.

**Disclaimer:** No live order execution, no withdrawal permissions, no financial advice. Cryptocurrency trading involves substantial risk of loss. This is a paper-only information and signal system.

## Overview
Further enhancements over v209:

- Added Coppock Curve proxy for long-term momentum confluence
- Added Balance of Power (BOP) proxy for buying/selling pressure
- Added Elder Impulse System proxy for EMA + MACD alignment signals
- Refined multi-horizon trend confluence with further adaptive weighting and volume influence
- Improved anomaly detection incorporating new indicators (Coppock extremes, BOP extremes, Elder impulse)
- Strengthened zero-trust security: expanded secret redaction (RWA, AI-agent wallet, modular L2, Berachain/Monad patterns), tighter volume entropy and price continuity checks in OHLC validation, refined AuditLog key rotation
- Synthetic data mode by default for CI and safe development; added AI/modular/RWA asset class scales
- Modular structure for extensibility, inspired by zeekiankok92 AI harness patterns

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m crypto_trading demo
PYTHONPATH=src python -m crypto_trading demo --asset-class defi
PYTHONPATH=src python -m crypto_trading demo --asset-class perp
PYTHONPATH=src python -m crypto_trading demo --asset-class layer2
PYTHONPATH=src python -m crypto_trading demo --asset-class meme
PYTHONPATH=src python -m crypto_trading demo --asset-class high_vol
PYTHONPATH=src python -m crypto_trading demo --asset-class ai
```

## Architecture
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Strategies
See [docs/trading-strategies.md](docs/trading-strategies.md).

## Security
See [SECURITY.md](SECURITY.md).

## Licence
MIT
