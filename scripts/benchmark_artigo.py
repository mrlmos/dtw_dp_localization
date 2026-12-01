import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List

from pd_localization.test_signals import generate_pd
from pd_localization.preprocessing import curv_detection, min_max_norm
from pd_localization.gcc import gcc_ht, gcc_phat, sff_gcc, gcc_ps

ch_names = [f"CH{i + 1}" for i in range(4)]

# ---------------------------------------------------------
# Global Parameters & Test Configuration
# ---------------------------------------------------------
TAMOS = 0.4e-9
T_0 = 150 * TAMOS  # 60 ns reference shift
TAUS_SAMPLE = np.array([0, 10, 15, 30])
TAUS_TRUE = TAUS_SAMPLE * TAMOS + T_0

GAINS = np.array([1.0, 0.5, 0.6, 0.1])
HIGH_SNR_VAL = 15
HIGH_SNR = np.ones(4) * HIGH_SNR_VAL
VARYING_SNR = np.array([15, 10, 5, 2])

# Betas (pulse shape parameter)
BETA_LOW = np.ones(4) * 1e9 * 0.6  # beta = 0.6
BETA_HIGH = np.ones(4) * 1e9 * 2.7  # beta = 2.7
BETA_VARYING = np.array([0.6, 1.2, 1.2, 2.7]) * 1e-9

# Repetitions
N_RUNS = 1000


def cum_energy(signals: List[np.ndarray]) -> List[np.ndarray]:
    out = []
    for s in signals:
        sum = np.cumsum(s**2)
        out.append(sum / np.max(sum))
    return out


def norm_zero_mean(signals: List[np.ndarray]) -> List[np.ndarray]:
    voltages = []
    for s in signals:
        ch_max = np.max(s)
        ch_min = np.min(s)
        v = (s - ch_min) / (ch_max - ch_min) if (ch_max - ch_min) != 0 else s
        voltages.append(v - np.mean(v))
    return voltages


def energy_criterion(signals: List[np.ndarray]) -> List[np.ndarray]:
    energies = []
    for s in signals:
        v = s**2
        px = np.mean(v)
        ec = np.zeros_like(v)
        for k in range(len(v)):
            ec[k] = np.sum(v[:k]) - k * px
        energies.append(min_max_norm(ec))
    return energies


def akaike_info(signals: List[np.ndarray]) -> List[np.ndarray]:
    """
    Vectorized Akaike Information Criterion (AIC) using cumulative sum variance updates.
    ~50x speedup over iterative np.std calculation.
    """
    energies = []
    for s in signals:
        n = len(s)
        k = np.arange(1, n)
        cum1 = np.cumsum(s)
        cum2 = np.cumsum(s**2)

        mean1 = cum1[: n - 1] / k
        var1 = (cum2[: n - 1] / k) - mean1**2
        var1 = np.maximum(var1, 1e-9)

        cnt2 = n - k
        mean2 = (cum1[-1] - cum1[: n - 1]) / cnt2
        var2 = ((cum2[-1] - cum2[: n - 1]) / cnt2) - mean2**2
        var2 = np.maximum(var2, 1e-9)

        eic = np.zeros(n)
        eic[1:-1] = k[:-1] * np.log(var1[:-1]) + cnt2[:-1] * np.log(var2[:-1])
        eic[0] = eic[1]
        eic[-1] = eic[-2]
        energies.append(min_max_norm(eic))
    return energies


signals = [generate_pd(t_0) for t_0 in taus]
results = estimate_taus(signals, function)  # dict

# Monte Carlo
results = []
for k in range(1000):
    signals = [generate_pd(t_0) for t_0 in taus]
    taus = estimate_taus(signals, function)  # dict
    results.append(taus)
