
import os
import pandas as pd
import numpy as np
import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline
import nolds


# Paths
INPUT_FILE_FOLDER = os.path.join("hrv", "data")
OUTPUT_FILE_FOLDER = os.path.join("output")
os.makedirs(OUTPUT_FILE_FOLDER, exist_ok=True)

# RR cleaning
RR_MIN_MS = 300
RR_MAX_MS = 2000
MAX_REL_RR_CHANGE = 0.2

# Histogram parameters
RANGE_MIN_MS = 400
RANGE_MAX_MS = 1300
HISTOGRAM_BIN_WIDTH = 50
STRESS_INDEX_SCALE = 1000000

# Autocorrelation, Poincare diagram, rhythmogram, pulsogram
ACF_N_LAGS = 129
POINCARE_N_BEATS = 300
RESAMPLE_STEP_S = 3

# Frequency bands: (lower, upper)
ULF_BAND = (0, 0.015)
VLF_BAND = (0.015, 0.04)
LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.4)

# State classification
STD_RR_LOW_MS = 70
STD_RR_HIGH_MS = 100
STRESS_INDEX_HIGH = 35
STRESS_INDEX_LOW = 30

files = [
    "./hrv/data/subject_01.csv",
    "./hrv/data/subject_02.csv",
    "./hrv/data/subject_03.csv",
    "./hrv/data/subject_04.csv",
]
# M, SDNN, CV and RMSSD
subject_names = []
mean_rr_values = []
sdnn_values = []
rmssds_values = []
stress_indices = []
lf_hf_values = []
hurst_exponents = []
state_labels = []

for f in files:
    print("=====", f, "=====")
    try:
        raw = pd.read_csv(f, header=None)[0]
    except:
        print("Не удалось прочитать файл", f)
        continue
    print("Прочитано интервалов: ", raw.size)

    clean = []
    for v in raw:
        if v >= RR_MIN_MS and v <= RR_MAX_MS:
            clean.append(v)
    print("Удалено выбросов: ", raw.size - len(clean))

    filtered = [clean[0]]
    for i in range(1, len(clean)):
        if abs(clean[i] - filtered[-1]) / filtered[-1] < MAX_REL_RR_CHANGE:
            filtered.append(clean[i])
    print("Удалено экстрасистол: ", len(clean) - len(filtered))

    raw_data = pd.DataFrame(filtered)

    mean_rr = raw_data[0].mean()
    print("Среднее значение: ", np.round(mean_rr, 2))

    sum_sq_dev = 0
    for i in raw_data[0]:
        sum_sq_dev += math.pow(i - mean_rr, 2)

    std_rr = math.sqrt(sum_sq_dev / (raw_data[0].size - 1))
    print("Среднеквадратическое отклонение SDNN: ", np.round(std_rr, 2))

    coef_var_rr = std_rr / mean_rr * 100
    print("Коэффициент вариации: ", np.round(coef_var_rr, 2), "%")

    sum_sq_diff = 0
    for i in range(raw_data[0].size - 1):
        sum_sq_diff += math.pow(raw_data[0][i] - raw_data[0][i + 1], 2)

    rmssd = math.sqrt(sum_sq_diff / (raw_data[0].size - 1))
    print("среднеквадратическая разностная характеристика RMSSD: ", np.round(rmssd, 2))

    plt.figure(figsize=(20, 8))
    hist_results = plt.hist(raw_data[0], bins=range(RANGE_MIN_MS, RANGE_MAX_MS, HISTOGRAM_BIN_WIDTH))
    plt.savefig("output/hrv_hist_" + f[-14:-4] + ".png")
    plt.close()

    mode_ampl_pct = max(hist_results[0]) / raw_data[0].size * 100
    print("Амплитуда моды: ", np.round(mode_ampl_pct, 4))

    mode_ms = (950 + 1000) / 2.0
    print("Мода: ", mode_ms)

    var_range_pct = 0

    for interval in hist_results[0]:
        if interval != 0:
            var_range_pct += 50

    print("Вариационный размах: ", np.round(var_range_pct, 2))

    stress_index = mode_ampl_pct / (2 * mode_ms * var_range_pct) * STRESS_INDEX_SCALE
    print("Индекс напряжения регуляторных систем: ", np.round(stress_index, 2))

# Autocorrelation diagramm
    fig, ax = plt.subplots(1, figsize=(60, 30))
    x = raw_data[0] - raw_data[0].mean()
    acf = np.correlate(x, x, mode="full")[x.size - 1 :] / np.sum(x**2)
    ax.stem(range(ACF_N_LAGS), acf[:ACF_N_LAGS])
    plt.savefig("output/hrv_acf_" + f[-14:-4] + ".png")
    plt.close()
    print("Автокорреляция, сдвиг 1: ", np.round(acf[1], 2))

# Точечная диаграмма Пуанкаре + эллипс
    x_data = raw_data.iloc[:POINCARE_N_BEATS-1]
    y_data = raw_data.iloc[1:POINCARE_N_BEATS]

    plt.figure(figsize=(20, 8))
    plt.xlim(RANGE_MIN_MS, RANGE_MAX_MS)
    plt.ylim(RANGE_MIN_MS, RANGE_MAX_MS)
    plt.scatter(x_data, y_data)

    x1 = range(RANGE_MIN_MS, RANGE_MAX_MS, 1)
    y1 = range(RANGE_MIN_MS, RANGE_MAX_MS, 1)
    plt.plot(x1, y1)

    ax = plt.gca()

    center = np.array([975, 975])

    ellipse = Ellipse(
        xy=center, width=300, height=110, edgecolor="r", fc="None", ls="solid", lw=3, angle=45
    )

    ax.add_patch(ellipse)
    plt.savefig("output/hrv_scatter_" + f[-14:-4] + ".png")
    plt.close()

# Ритмограмма
    rr_series = raw_data[0]

    time_s = []
    current_time_ms = 0

    for rr_value in rr_series:
        time_s.append(current_time_ms / 1000)
        current_time_ms += rr_value

    plt.figure(figsize=(20, 8))
    plt.scatter(time_s, rr_series)
    plt.plot(time_s, rr_series)
    plt.title("Ритмограмма")
    plt.savefig("output/hrv_rhythmogram_" + f[-14:-4] + ".png")
    plt.close()

# Пульсограмма
    xnew = np.arange(0, time_s[len(time_s) - 1], RESAMPLE_STEP_S)

    rr_spline = CubicSpline(time_s, rr_series)
    ynew = rr_spline(xnew)

    plt.figure(figsize=(20, 8))
    plt.plot(xnew, ynew)
    plt.scatter(xnew, ynew)
    plt.title("Пульсограмма")
    plt.savefig("output/hrv_pulsogram_" + f[-14:-4] + ".png")
    plt.close()

# Спектральная диаграмма
    fft_values = np.fft.fft((rr_series - rr_series.mean()) / rr_series.max())
    freqs = np.fft.fftfreq(rr_series.shape[-1])

    positive_freqs = freqs[0 : len(freqs) // 2]
    fft_positives = fft_values[0 : len(fft_values) // 2]

    power_positive = 2 * np.abs(np.power(fft_positives, 2))

    plt.figure(figsize=(20, 8))
    plt.plot(positive_freqs, power_positive)
    plt.savefig("output/hrv_spectrum_" + f[-14:-4] + ".png")
    plt.close()



    power_spectrum = np.abs(np.power(fft_values, 2))

    hf_power = 0
    for i in range(0, len(freqs)):
        if freqs[i] >= HF_BAND[0] and freqs[i] < HF_BAND[1]:
            hf_power += power_spectrum[i]

    lf_power = 0
    for i in range(0, len(freqs)):
        if freqs[i] >= LF_BAND[0] and freqs[i] < LF_BAND[1]:
            lf_power += power_spectrum[i]

    vlf_power = 0
    for i in range(0, len(freqs)):
        if freqs[i] >= VLF_BAND[0] and freqs[i] < VLF_BAND[1]:
            vlf_power += power_spectrum[i]

    ulf_power = 0
    for i in range(0, len(freqs)):
        if freqs[i] >= ULF_BAND[0] and freqs[i] <= ULF_BAND[1]:
            ulf_power += power_spectrum[i]

    total_power = hf_power + lf_power + vlf_power + ulf_power
    print(np.round(total_power, 2))

    print("Высокочастотный диапазон: ", np.round(hf_power / total_power, 2))
    print("Низкочастотный диапазон: ", np.round(lf_power / total_power, 2))
    print("Очень низкочастотный диапазон: ", np.round(vlf_power / total_power, 2))
    print("Ультра низкочастотный компонент: ", np.round(ulf_power / total_power, 2))

    print("Индекс централизации: ", np.round((vlf_power + lf_power) / hf_power, 2))
    print("Индекс вагосимпатического взаимодействия: ", np.round(lf_power / hf_power, 2))
    print("Индекс активации подкорковых нервных центров: ", np.round(lf_power / vlf_power, 2))

    hurst_exponent = nolds.hurst_rs(raw_data[0])
    print("Индекс Херста: ", np.round(hurst_exponent, 2))

    fluctuation = nolds.dfa(raw_data[0])

    print("Показатель флуктуации a", np.round(fluctuation, 2))

    if std_rr < STD_RR_LOW_MS:
        state = "сниженная вариабельность"
    elif std_rr < STD_RR_HIGH_MS:
        state = "нормальная вариабельность"
    else:
        state = "повышенная вариабельность"

    if stress_index > STRESS_INDEX_HIGH:
        state = state + ", напряжение"
    elif stress_index < STRESS_INDEX_LOW:
        state = state + ", расслабление"
    print("Состояние: ", state)

    subject_names.append(f[-14:-4])
    mean_rr_values.append(np.round(mean_rr, 2))
    sdnn_values.append(np.round(std_rr, 2))
    rmssds_values.append(np.round(rmssd, 2))
    stress_indices.append(np.round(stress_index, 2))
    lf_hf_values.append(np.round(lf_power / hf_power, 2))
    hurst_exponents.append(np.round(hurst_exponent, 2))
    state_labels.append(state)

summary = pd.DataFrame(
    {
        "subject": subject_names,
        "mean": mean_rr_values,
        "sdnn": sdnn_values,
        "rmssd": rmssds_values,
        "stress_index": stress_indices,
        "lf_hf": lf_hf_values,
        "hurst": hurst_exponents,
        "state": state_labels,
    }
)
summary.to_csv("output/hrv_summary.csv", index=False)
print("=====  Сводка  =====")
print(summary.to_string())
