"""Package and model versions. Bump a model version whenever its equations, defaults or estimation change, so that
exported results can always be traced to the code that produced them."""
__version__ = "1.0.0"

MODEL_VERSIONS = {
    "kalman_filter": "1.0",        # generic filter (Joseph form, missing data, prediction-error likelihood)
    "dynreg": "1.0",               # random-walk-coefficient regression (Kalman hedge ratio)
    "pci": "1.0",                  # partial-cointegration spread model (RW hedge + RW level + AR(1) spread)
    "static_ols": "1.0",
    "rolling_ols": "1.0",
    "engle_granger": "1.0",
    "ou": "1.0",
    "breaks": "1.0",
    "backtest": "1.0",
    "export_schema": "1.0",
    "signals": "1.1",              # 1.1: volatility-adjusted threshold uses daily changes of z (Amendment 1)
}
