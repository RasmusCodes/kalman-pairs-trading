"""kpt - Kalman Pairs Trading laboratory.

Subpackages
    kpt.ssm        state-space models: Kalman filter, RTS smoother, likelihood, MLE, EM, steady state (from scratch)
    kpt.stats      OLS / rolling OLS / RLS, unit roots and cointegration, Ornstein-Uhlenbeck, diagnostics,
                   structural breaks, inference (Sharpe tests, bootstrap, multiple testing)
    kpt.signals    hedge-ratio models, spread signals, thresholds, per-trade opportunity analytics
    kpt.backtest   event-driven backtester with delays, spreads, slippage, commission and borrow
    kpt.data       synthetic generators, Yahoo/CRSP adapters, provenance manifests
    kpt.research   walk-forward experiments and the pre-registered study
    kpt.export     standardised JSON/CSV exports for the wider research platform
    kpt.api        FastAPI service
"""
from .version import MODEL_VERSIONS, __version__

__all__ = ["__version__", "MODEL_VERSIONS"]
