import numpy as np
from icecream import ic
from scipy.signal import filtfilt, butter, envelope
from .experiment_loader import Experiment


# ------------------------------------------
# Normalization
# -----------------------------------------


def norm_zero_mean(exp: Experiment) -> list[np.ndarray]:
    """
    Normaliza todos os canais para [0,1] e subtrai a média.
    """
    chs = exp.ch_names
    voltages = []
    for ch in chs:
        ch_max = np.max(exp.voltage(ch))
        ch_min = np.min(exp.voltage(ch))
        v = (exp.voltage(ch) - ch_min) / (ch_max - ch_min)
        voltages.append(v - np.mean(v))
    return voltages


def normz_exp(exp: Experiment) -> list[np.ndarray]:
    """
    Normalização Z de cada canal independentemente.
    """
    chs = exp.ch_names
    voltages = []
    for ch in chs:
        ch_mean = np.mean(exp.voltage(ch))
        ch_std = np.std(exp.voltage(ch))
        voltages.append((exp.voltage(ch) - ch_mean) / ch_std)
    return voltages


def min_max_norm(x: np.ndarray) -> np.ndarray:
    return (x - np.min(x)) / (np.max(x) - np.min(x))


# ------------------------------------------
# Filtragem
# ------------------------------------------


def uhf_filter(x: np.ndarray, fs: float, fc: float = 300e6) -> np.ndarray:
    b, a = butter(4, fc, fs=fs, btype="high")
    x_filt = filtfilt(b, a, x)
    return x_filt


def exp_filter(
    exp: Experiment, kind: str = "high", fc: float = 300e6
) -> list[np.ndarray]:
    fs = exp.sample_rate
    voltages = norm_zero_mean(exp)
    voltages_filt = []
    for v in voltages:
        v_filt = uhf_filter(v, fs)
        voltages_filt.append(v_filt)
    return voltages_filt


def envelope_exp(exp: Experiment):
    voltages = norm_zero_mean(exp)
    bp = (None, 90)
    vf = []
    for v in voltages:
        env, res = envelope(v, bp)
        cum_energy = np.cumsum((env + res) ** 2)
        cum_energy /= cum_energy.max()
        vf.append(cum_energy)
    return vf


def double_cum(exp: Experiment):
    chs = ["CH1", "CH2", "CH3", "CH4"]
    voltages = np.array([exp.voltage(c) for c in chs])
    dc = np.zeros_like(voltages)
    for i, v in enumerate(voltages):
        cum_sum = np.cumsum(np.abs(v))
        cum_sum /= cum_sum.max()
        dc[i, :] = cum_sum
    return dc


# ------------------------------------------
# Limiarização
# ------------------------------------------


def relu(x, b):
    return np.maximum(x + b, 0.0)


# ------------------------------------------
# Energias/Densidades
# ------------------------------------------


def cum_energy_exp(exp: Experiment):
    chs = exp.ch_names
    energies = []
    for ch in chs:
        cum_energy = np.cumsum(exp.voltage(ch) ** 2)
        energies.append(cum_energy / cum_energy.max())
    return energies


def relu_energy(exp: Experiment, bias=-0.1):
    normalized_voltages = norm_zero_mean(exp)
    energies = []
    for v in normalized_voltages:
        v = relu(np.abs(v), bias)
        cum_energy = np.cumsum(v**2)
        energies.append(cum_energy / cum_energy.max())
    return energies


def energy_criterion(exp: Experiment):
    chs = exp.ch_names
    energies = []
    for ch in chs:
        v = exp.voltage(ch) ** 2
        px = np.mean(v)
        ec = np.zeros_like(v)
        for k in range(len(v)):
            ec[k] = np.sum(v[:k]) - k * px
        energies.append(min_max_norm(ec))
    return energies


def akaike_info(exp: Experiment):
    """
    Vectorized Akaike Information Criterion (AIC)
    using cumulative sum variance updates.

    ~50x speedup over iterative np.std calculation.
    """
    chs = exp.ch_names
    energies = []
    for ch in chs:
        s = exp.voltage(ch)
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


# ------------------------------------------
# Reference sample estimation
# ------------------------------------------


def filtro_derivada(x: np.ndarray):
    y = np.zeros_like(x)
    for n in range(1, len(x)):
        y[n] = x[n] - x[n - 1]
    return y


def derivative_threshold(x: np.ndarray) -> np.float64:
    x_cum = np.cumsum(x**2)
    x_cum /= np.max(x_cum)

    half_power_index = np.argmax(x_cum > 0.5)
    split_index = len(x) - half_power_index
    if split_index <= 0:
        raise ValueError("Erro no calculo do index")

    x_noise = x[:split_index]
    max_deriv = np.max(filtro_derivada(x_noise))
    return max_deriv * 50


def deriv_estimation(x: np.ndarray) -> int:
    x_deriv = filtro_derivada(x)
    threshold = derivative_threshold(x)
    idx = np.argmax(x_deriv > threshold)
    # idx = np.argmax(x_deriv > 0.04)  # TODO: Mudar
    return idx


def tarso_method(x: np.ndarray) -> int:
    line = np.linspace(0, 1, len(x))
    idx = np.argmax(line - x)
    return idx


def curv_detection(x: np.ndarray) -> int:
    dv = np.convolve(x, [1, -1], mode="same")
    ddv = np.convolve(x, [1, -2, 1], mode="same")
    ddv[-1] = 0.0

    kf = ddv / ((1 + dv**2) ** (3 / 2))
    kf /= np.max(kf)
    return np.argmax(kf >= 0.3)
    # return np.argmax(kf)


def zero_virtual(v: np.ndarray) -> int:
    x = np.arange(len(v))
    y1 = 0.3
    y2 = 0.6
    A = np.argmax(v >= y1)
    B = np.argmax(v >= y2)
    m = (y2 - y1) / (B - A)
    b = y1 - m * A
    line = x * m + b
    return np.argmax(line >= 0)


def pole_finding(x: np.ndarray) -> int:
    x_cum = np.cumsum(x**2)
    x_cum /= np.max(x_cum)
    min_index = 10
    max_index = np.argmax(x_cum > 0.8)
    x_axis = np.arange(len(x))
    x = x_cum.copy()

    mean_sqrd_error = []
    for k in range(min_index, max_index):
        # Left model
        y1 = x[:k, np.newaxis]
        x1 = x_axis[:k, np.newaxis]
        A1 = np.concatenate((x1, np.ones_like(x1)), axis=1)
        th1 = np.linalg.pinv(A1) @ y1
        y1m = A1 @ th1

        # Right model
        y2 = x[k:, np.newaxis]
        x2 = x_axis[k:, np.newaxis]
        A2 = np.concatenate((x2, np.ones_like(x2)), axis=1)
        th2 = np.linalg.pinv(A2) @ y2
        y2m = A2 @ th2

        # Full model
        y_m = np.concatenate((y1m, y2m), axis=None)
        y_true = np.concatenate((y1, y2), axis=None)

        msq = np.mean((y_true - y_m) ** 2)
        mean_sqrd_error.append(msq)

    return np.argmin(mean_sqrd_error) + min_index
