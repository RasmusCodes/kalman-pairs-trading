"""Statistics implemented from scratch: least squares, unit roots / cointegration, OU, diagnostics, breaks, inference."""
from .breaks import (binary_segmentation, calibrate_page_h, cusum, cusum_squares, instability_alerts,
                     optimal_partition, page_cusum, page_cusum_arl0, pelt, rolling_engle_granger, sup_f)
from .diagnostics import acf, arch_lm, innovation_report, jarque_bera, ljung_box, pit_ks, variance_ratio
from .inference import (benjamini_hochberg, deflated_sharpe, diebold_mariano, holm, max_drawdown,
                        newey_west_tstat, sharpe, sharpe_diff_test, sharpe_se)
from .ols import newey_west_cov, ols, recursive_ls, rolling_ols, rolling_ols_naive, simple_ols
from .ou import (DailyExit, OUFit, daily_exit_probabilities, expected_exit_time_continuous, fit_ou,
                 half_life_from_phi, p_converge, simulate_daily_exit)
from .unitroot import adf, engle_granger, mackinnon_crit, mackinnon_p

__all__ = [n for n in dir() if not n.startswith("_")]
