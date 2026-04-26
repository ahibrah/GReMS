"""
reward.py – Reward function for the RL-based split-inference optimiser.

The reward signal converts a raw latency value into a scalar that the
PPO agent can maximise:

    reward = -ALPHA * log(latency_ms)

Log-scaling is chosen because the latency range spans several orders of
magnitude (≈100 ms up to 100 000 ms for hub-only assignment of all 21
VGG-16 layers on a single weak device).  Without log-compression, large
outlier latencies produce catastrophically negative returns that destabilise
the critic.  The negative sign makes lower latency → higher reward.

Actual latency estimation is performed by ``run_rl_live.measure_rl_plan_latency_ms``,
which applies the same LUT-based model as DiSNet and MODNN, keeping all
three methods directly comparable.
"""

import numpy as np

from config import ALPHA


# --------------------------------------------------
# Reward function
# --------------------------------------------------

def compute_reward(latency: float, alpha: float = ALPHA) -> float:
    """
    Convert a latency measurement into a scalar reward.

    reward = -alpha * log(latency_ms)

    Log-scale compresses the huge latency range (100 ms–100 000 ms) into
    a manageable reward signal (~-4 to -18), preventing catastrophic
    outliers from destabilising the critic.  The floor of 1 ms prevents
    log(0).

    Parameters
    ----------
    latency : float
        End-to-end inference latency in **milliseconds**.
    alpha : float
        Scaling factor (higher → stronger gradient between fast and slow plans).

    Returns
    -------
    float – reward value (always ≤ 0; higher = faster).
    """
    latency = max(latency, 1.0)   # floor only — no cap; reward_rms handles scale
    return -alpha * np.log(latency)
