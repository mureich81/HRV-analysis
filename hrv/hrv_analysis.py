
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
# os.makedirs(OUTPUT_FILE_FOLDER, exist_ok=True)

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

FILES = [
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

def read_rr_intervals(file_path: str) -> pd.Series:
    """Экстрагирует первый столбец с интервалами из CSV-файла."""
    try:
        raw = pd.read_csv(file_path, header=None)[0]
    except Exception:
        # print("Не удалось прочитать файл", file_path)
        return None
    # print("Прочитано интервалов: ", raw.size)
    return raw

# for f in files:
#     print("=====", f, "=====")
#     try:
#         raw = pd.read_csv(f, header=None)[0]
#     except:
#         print("Не удалось прочитать файл", f)
#         continue
#     print("Прочитано интервалов: ", raw.size)

def remove_out_of_range(raw: pd.Series) -> list:
    """Сохранить только интервалы RR, находящиеся в пределах допустимого диапазона."""
    clean = []
    for rr in raw:
        if rr >= RR_MIN_MS and rr <= RR_MAX_MS:
            clean.append(rr)
    removed_out_of_range = len(raw) - len(clean)
    return clean, removed_out_of_range
    # print("Удалено выбросов: ", raw.size - len(clean))

def remove_ectopic_beats(clean: list) -> list:
    """Удалить экстрасистолы, используя пороговое значение изменения RR."""
    filtered = [clean[0]]
    for i in range(1, len(clean)):
        if abs(clean[i] - filtered[-1]) / filtered[-1] < MAX_REL_RR_CHANGE:
            filtered.append(clean[i])
    removed_ectopic = len(clean) - len(filtered)
    return filtered, removed_ectopic
    # print("Удалено экстрасистол: ", len(clean) - len(filtered))

    raw_data = pd.DataFrame(filtered)


def compute_hrv_metrics(rr_series: pd.Series) -> tuple:
    """Вычислить метрики вариабельности сердечного ритма: M, SDNN, CV, RMSSD"""
# statistics - start:
    mean_rr = rr_series.mean()
    # print("Среднее значение: ", np.round(mean_rr, 2))
    sum_sq_dev = 0
    for rr in rr_series:
        sum_sq_dev += math.pow(rr - mean_rr, 2)
    std_rr = math.sqrt(sum_sq_dev / (rr_series.size - 1))
    # print("Среднеквадратическое отклонение SDNN: ", np.round(std_rr, 2))

    coef_var_rr = std_rr / mean_rr * 100
    # print("Коэффициент вариации: ", np.round(coef_var_rr, 2), "%")

    sum_sq_diff = 0
    for i in range(rr_series.size - 1):
        sum_sq_diff += math.pow(rr_series.iloc[i] - rr_series.iloc[i + 1], 2)

    rmssd = math.sqrt(sum_sq_diff / (rr_series.size - 1))
    return mean_rr, std_rr, coef_var_rr, rmssd
    # print("среднеквадратическая разностная характеристика RMSSD: ", np.round(rmssd, 2))

def compute_histogram_counts(rr_series: pd.Series) -> tuple:
    """Вычислить гистограмму распределения интервалов RR """
    counts, bin_borders = np.histogram(
        rr_series, bins=range(RANGE_MIN_MS, RANGE_MAX_MS, HISTOGRAM_BIN_WIDTH)
        )
    return counts, bin_borders

    # plt.figure(figsize=(20, 8))
    # plt.hist(rr_series, bins=range(RANGE_MIN_MS, RANGE_MAX_MS, HISTOGRAM_BIN_WIDTH))
    # plt.savefig("output/hrv_hist_" + f[-14:-4] + ".png")
    # plt.close()

def plot_path(plot_name: str, subject_id: str) -> str:
    """Return the output file path, e.g. output/hrv_hist_subject_01.png."""
    return os.path.join(OUTPUT_FILE_FOLDER, "hrv_" + plot_name + "_" + subject_id + ".png")

def plot_histogram(rr_series: pd.Series, subject_id: str) -> None:
    plt.figure(figsize=(20, 8))
    plt.hist(rr_series, bins=range(RANGE_MIN_MS, RANGE_MAX_MS, HISTOGRAM_BIN_WIDTH))
    plt.savefig(plot_path("hist", subject_id))
    plt.close()

    # plt.figure(figsize=(20, 8))
    # hist_results = plt.hist(raw_data[0], bins=range(RANGE_MIN_MS, RANGE_MAX_MS, HISTOGRAM_BIN_WIDTH))
    # plt.savefig("output/hrv_hist_" + f[-14:-4] + ".png")
    # plt.close()

def compute_stress_index(rr_series: pd.Series, hist_counts: tuple) -> float:
    """Вычислить индекс напряжения регуляторных систем."""
    mode_ampl_pct = max(hist_counts) / rr_series.size * 100
    # print("Амплитуда моды: ", np.round(mode_ampl_pct, 4))
    mode_ms = (950 + 1000) / 2.0
    # print("Мода: ", mode_ms)
    var_range_pct = 0
    for interval in hist_counts:
        if interval != 0:
            var_range_pct += 50
    # print("Вариационный размах: ", np.round(var_range_pct, 2))
    stress_index = mode_ampl_pct / (2 * mode_ms * var_range_pct) * STRESS_INDEX_SCALE
    return mode_ampl_pct, mode_ms, var_range_pct, stress_index
    # print("Индекс напряжения регуляторных систем: ", np.round(stress_index, 2))
#statistics end

def compute_acf(rr_series: pd.Series) -> np.ndarray:
    """Вычислить автокорреляцию интервалов RR."""
    centered = rr_series - rr_series.mean()
    acf = np.correlate(centered, centered, mode="full")[centered.size - 1 :] / np.sum(centered**2)
    return acf

def plot_acf(acf: np.ndarray, subject_id: str) -> None:
    fig, ax = plt.subplots(1, figsize=(60, 30))
    ax.stem(range(ACF_N_LAGS), acf[:ACF_N_LAGS])
    plt.savefig(plot_path("acf", subject_id))
    plt.close()

# # Autocorrelation diagramm
#     fig, ax = plt.subplots(1, figsize=(60, 30))
#     centered = raw_data[0] - raw_data[0].mean()
#     acf = np.correlate(centered, centered, mode="full")[centered.size - 1 :] / np.sum(centered**2)
#     ax.stem(range(ACF_N_LAGS), acf[:ACF_N_LAGS])
#     plt.savefig("output/hrv_acf_" + f[-14:-4] + ".png")
#     plt.close()
#     print("Автокорреляция, сдвиг 1: ", np.round(acf[1], 2))

# Точечная диаграмма Пуанкаре + эллипс
def plot_poincare(rr_series: pd.Series, subject_id: str) -> None:
    """Построить точечную диаграмму Пуанкаре с наложенным эллипсом."""
    rr_current = rr_series.iloc[:POINCARE_N_BEATS-1]
    rr_next = rr_series.iloc[1:POINCARE_N_BEATS]

    plt.figure(figsize=(20, 8))
    plt.xlim(RANGE_MIN_MS, RANGE_MAX_MS)
    plt.ylim(RANGE_MIN_MS, RANGE_MAX_MS)
    plt.scatter(rr_current, rr_next)

    diagonal_ms = range(RANGE_MIN_MS, RANGE_MAX_MS, 1)
    # y1 = range(RANGE_MIN_MS, RANGE_MAX_MS, 1)
    plt.plot(diagonal_ms, diagonal_ms)

    ax = plt.gca()
    center = np.array([975, 975])
    ellipse = Ellipse(
        xy=center, width=300, height=110, edgecolor="r", fc="None", ls="solid", lw=3, angle=45
    )

    ax.add_patch(ellipse)
    plt.savefig(plot_path("acf", subject_id))
    plt.close()

def compute_beat_times(rr_series: pd.Series) -> np.ndarray:
    """Вычислить времена сердечных сокращений в секундах."""
    time_s = []
    current_time_ms = 0
    for rr_value in rr_series:
        time_s.append(current_time_ms / 1000)
        current_time_ms += rr_value
    return time_s

# Ритмограмма
def plot_rhythmogram(time_s: list, rr_series: pd.Series, subject_id: str) -> None:
    """Построить ритмограмму."""
    plt.figure(figsize=(20, 8))
    plt.scatter(time_s, rr_series)
    plt.plot(time_s, rr_series)
    plt.title("Ритмограмма")
    plt.savefig(plot_path("rhythmogram", subject_id))
    plt.close()


    # rr_series = raw_data[0]

    # time_s = []
    # current_time_ms = 0
    # for rr_value in rr_series:
    #     time_s.append(current_time_ms / 1000)
    #     current_time_ms += rr_value

    # plt.figure(figsize=(20, 8))
    # plt.scatter(time_s, rr_series)
    # plt.plot(time_s, rr_series)
    # plt.title("Ритмограмма")
    # plt.savefig("output/hrv_rhythmogram_" + f[-14:-4] + ".png")
    # plt.close()

# Пульсограмма
def resample_rr_series(time_s: list, rr_series: pd.Series) -> tuple:
    """Интерполировать интервалы RR с помощью кубического сплайна и вернуть новые значения."""
    resampled_time_s = np.arange(0, time_s[len(time_s) - 1], RESAMPLE_STEP_S)
    rr_spline = CubicSpline(time_s, rr_series)
    resampled_rr = rr_spline(resampled_time_s)
    return resampled_time_s, resampled_rr

def plot_pulsogram(resampled_time_s: np.ndarray, resampled_rr: np.ndarray, subject_id: str) -> None:
    """Построить пульсограмму."""
    plt.figure(figsize=(20, 8))
    plt.plot(resampled_time_s, resampled_rr)
    plt.scatter(resampled_time_s, resampled_rr)
    plt.title("Пульсограмма")
    plt.savefig(plot_path("pulsogram", subject_id))
    plt.close()

def compute_spectrum(rr_series: pd.Series) -> tuple:
    """Вычислить показатели вариабельности сердечного ритма в частотной области."""
# Спектральная диаграмма
    fft_values = np.fft.fft((rr_series - rr_series.mean()) / rr_series.max())
    freqs = np.fft.fftfreq(rr_series.shape[-1])

    positive_freqs = freqs[0 : len(freqs) // 2]
    fft_positives = fft_values[0 : len(fft_values) // 2]
    power_positive = 2 * np.abs(np.power(fft_positives, 2))

    power_spectrum = np.abs(np.power(fft_values, 2))

    return freqs, power_spectrum, positive_freqs, power_positive

def plot_spectrum(positive_freqs: np.ndarray, power_positive: np.ndarray, subject_id: str) -> None:
    """Построить спектральную диаграмму."""
    plt.figure(figsize=(20, 8))
    plt.plot(positive_freqs, power_positive)
    plt.savefig(plot_path("spectrum", subject_id))
    plt.close()

def sum_band_power(freqs: np.ndarray, power_spectrum: np.ndarray, band: tuple, include_upper=False) -> float:
    """Суммировать мощность в каждом частотном диапазоне."""
    band_power = 0
    for i in range(0, len(freqs)):
        if include_upper:
            in_band = freqs[i] >= band[0] and freqs[i] <= band[1]
        else:
            in_band = freqs[i] >= band[0] and freqs[i] < band[1]
        if in_band:
            band_power += power_spectrum[i]
    return band_power

def compute_band_powers(freqs: np.ndarray, power_spectrum: np.ndarray) -> tuple:
    """Вычислить мощность в каждом частотном диапазоне."""
    hf_power = sum_band_power(freqs, power_spectrum, HF_BAND)
    lf_power = sum_band_power(freqs, power_spectrum, LF_BAND)
    vlf_power = sum_band_power(freqs, power_spectrum, VLF_BAND)
    ulf_power = sum_band_power(freqs, power_spectrum, ULF_BAND, include_upper=True)
    total_power = hf_power + lf_power + vlf_power + ulf_power
    return hf_power, lf_power, vlf_power, ulf_power, total_power


    # hf_power = 0
    # for i in range(0, len(freqs)):
    #     if freqs[i] >= HF_BAND[0] and freqs[i] < HF_BAND[1]:
    #         hf_power += power_spectrum[i]

    # lf_power = 0
    # for i in range(0, len(freqs)):
    #     if freqs[i] >= LF_BAND[0] and freqs[i] < LF_BAND[1]:
    #         lf_power += power_spectrum[i]

    # vlf_power = 0
    # for i in range(0, len(freqs)):
    #     if freqs[i] >= VLF_BAND[0] and freqs[i] < VLF_BAND[1]:
    #         vlf_power += power_spectrum[i]

    # ulf_power = 0
    # for i in range(0, len(freqs)):
    #     if freqs[i] >= ULF_BAND[0] and freqs[i] <= ULF_BAND[1]:
    #         ulf_power += power_spectrum[i]

    # total_power = hf_power + lf_power + vlf_power + ulf_power
    # print(np.round(total_power, 2))

    # print("Высокочастотный диапазон: ", np.round(hf_power / total_power, 2))
    # print("Низкочастотный диапазон: ", np.round(lf_power / total_power, 2))
    # print("Очень низкочастотный диапазон: ", np.round(vlf_power / total_power, 2))
    # print("Ультра низкочастотный компонент: ", np.round(ulf_power / total_power, 2))

    # print("Индекс централизации: ", np.round((vlf_power + lf_power) / hf_power, 2))
    # print("Индекс вагосимпатического взаимодействия: ", np.round(lf_power / hf_power, 2))
    # print("Индекс активации подкорковых нервных центров: ", np.round(lf_power / vlf_power, 2))

def compute_nonlinear(rr_series: pd.Series) -> tuple:
    """Вычислить нелинейные показатели вариабельности сердечного ритма."""
    hurst_exponent = nolds.hurst_rs(rr_series)
    # print("Индекс Херста: ", np.round(hurst_exponent, 2))
    fluctuation = nolds.dfa(rr_series)
    return hurst_exponent, fluctuation

def classify_state(std_rr: float, stress_index: float) -> str:
    """Классифицировать состояние вариабельности сердечного ритма."""   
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
    return state

    # print("Показатель флуктуации a", np.round(fluctuation, 2))

    # if std_rr < STD_RR_LOW_MS:
    #     state = "сниженная вариабельность"
    # elif std_rr < STD_RR_HIGH_MS:
    #     state = "нормальная вариабельность"
    # else:
    #     state = "повышенная вариабельность"

    # if stress_index > STRESS_INDEX_HIGH:
    #     state = state + ", напряжение"
    # elif stress_index < STRESS_INDEX_LOW:
    #     state = state + ", расслабление"
    # print("Состояние: ", state)

    # subject_names.append(f[-14:-4])
    # mean_rr_values.append(np.round(mean_rr, 2))
    # sdnn_values.append(np.round(std_rr, 2))
    # rmssds_values.append(np.round(rmssd, 2))
    # stress_indices.append(np.round(stress_index, 2))
    # lf_hf_values.append(np.round(lf_power / hf_power, 2))
    # hurst_exponents.append(np.round(hurst_exponent, 2))
    # state_labels.append(state)

# Оркестрирующая функция

def process_subject(file_path):
    """Обработать данные (интервалы RR) одного испытуемого, вычислить все метрики, построить графики и сохранить результаты в CSV-файл."""
    print("=====", file_path, "=====")
    raw = read_rr_intervals(file_path)
    if raw is None:
        print("Не удалось прочитать файл", file_path)
        return None
    print("Прочитано интервалов: ", raw.size)

    subject_id = file_path[-14:-4]

    # Очистка данных
    clean, removed_out_of_range = remove_out_of_range(raw)
    print("Удалено выбросов: ", removed_out_of_range)

    filtered, removed_ectopic = remove_ectopic_beats(clean)
    print("Удалено экстрасистол: ", removed_ectopic)

    # переформатируем список в серию интервалов RR для дальнейших вычислений 
    rr_series = pd.Series(filtered)

    # вычисляем основные HRV метрики: M, SDNN, CV, RMSSD
    mean_rr, std_rr, coef_var_rr, rmssd = compute_hrv_metrics(rr_series)
    print("Среднее значение: ", np.round(mean_rr, 2))
    print("Среднеквадратическое отклонение SDNN: ", np.round(std_rr, 2))
    print("Коэффициент вариации: ", np.round(coef_var_rr, 2), "%")
    print("среднеквадратическая разностная характеристика RMSSD: ", np.round(rmssd, 2))

    # Гистограмма частот интервалов, вычисление индекса напряжения регуляторных систем
    plot_histogram(rr_series, subject_id)
    hist_counts, bin_borders = compute_histogram_counts(rr_series)
    mode_ampl_pct, mode_ms, var_range_pct, stress_index = compute_stress_index(rr_series, hist_counts)
    print("Амплитуда моды: ", np.round(mode_ampl_pct, 4))
    print("Мода: ", mode_ms)
    print("Вариационный размах: ", np.round(var_range_pct, 2))
    print("Индекс напряжения регуляторных систем: ", np.round(stress_index, 2)) 

    # Автокорреляция интервалов RR
    acf = compute_acf(rr_series)
    plot_acf(acf, subject_id)
    print("Автокорреляция, сдвиг 1: ", np.round(acf[1], 2))

    # Точечная диаграмма Пуанкаре, ритмограмма, пульсограмма
    plot_poincare(rr_series, subject_id)
    time_s = compute_beat_times(rr_series)
    plot_rhythmogram(time_s, rr_series, subject_id)
    resampled_time_s, resampled_rr = resample_rr_series(time_s, rr_series)
    plot_pulsogram(resampled_time_s, resampled_rr, subject_id)

    # Спектральная диаграмма, вычисление мощности в каждом частотном диапазоне
    freqs, power_spectrum, positive_freqs, power_positive = compute_spectrum(rr_series)
    plot_spectrum(positive_freqs, power_positive, subject_id)
    hf_power, lf_power, vlf_power, ulf_power, total_power = compute_band_powers(freqs, power_spectrum)
    print("Общая мощность: ", np.round(total_power, 2))
    print("Высокочастотный диапазон: ", np.round(hf_power / total_power, 2))
    print("Низкочастотный диапазон: ", np.round(lf_power / total_power, 2))
    print("Очень низкочастотный диапазон: ", np.round(vlf_power / total_power, 2))
    print("Ультра низкочастотный компонент: ", np.round(ulf_power / total_power, 2))
    print("Индекс централизации: ", np.round((vlf_power + lf_power) / hf_power, 2))
    print("Индекс вагосимпатического взаимодействия: ", np.round(lf_power / hf_power, 2))
    print("Индекс активации подкорковых нервных центров: ", np.round(lf_power / vlf_power, 2))

    # Нелинейные показатели вариабельности сердечного ритма
    hurst_exponent, fluctuation = compute_nonlinear(rr_series)
    print("Индекс Херста: ", np.round(hurst_exponent, 2))
    print("Показатель флуктуации a", np.round(fluctuation, 2))  

    # Классификация состояния вариабельности сердечного ритма
    state = classify_state(std_rr, stress_index)
    print("Состояние: ", state)

    return {
        "subject": subject_id,
        "mean": np.round(mean_rr, 2),
        "sdnn": np.round(std_rr, 2),
        "rmssd": np.round(rmssd, 2),
        "stress_index": np.round(stress_index, 2),
        "lf_hf": np.round(lf_power / hf_power if hf_power != 0 else np.nan, 2),
        "hurst": np.round(hurst_exponent, 2),
        "state": state,
    } 

def run(files):
    """Обработать данные (интервалы RR) всех испытуемых, вычислить все метрики, построить графики и сохранить результаты в CSV-файл."""
    os.makedirs(OUTPUT_FILE_FOLDER, exist_ok=True)

    rows = []
    for file_path in FILES:
        row = process_subject(file_path)
        if row is not None:
            rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUTPUT_FILE_FOLDER, "hrv_summary.csv"), index=False)
    print("=====  Сводка  =====")
    print(summary.to_string())

#     if raw is None:
#         return

#     clean, removed_out_of_range = remove_out_of_range(raw)
#     print("Удалено выбросов: ", removed_out_of_range)

#     filtered, removed_ectopic = remove_ectopic_beats(clean)
#     print("Удалено экстрасистол: ", removed_ectopic)

#     rr_series = pd.Series(filtered)

#     mean_rr, std_rr, coef_var_rr, rmssd = compute_hrv_metrics(rr_series)
#     counts, bin_borders = compute_histogram_counts(rr_series)
#     mode_ampl_pct, mode_ms, var_range_pct, stress_index = compute_stress_index(rr_series, counts)
#     acf = compute_acf(rr_series)
#     hurst_exponent, fluctuation = compute_nonlinear(rr_series)
#     freqs, power_spectrum, positive_freqs, power_positive = compute_spectrum(rr_series)
#     hf_power, lf_power, vlf_power, ulf_power, total_power = compute_band_powers(freqs, power_spectrum)

#     state = classify_state(std_rr, stress_index)

#     subject_names.append(subject_id)
#     mean_rr_values.append(np.round(mean_rr, 2))
#     sdnn_values.append(np.round(std_rr, 2))
#     rmssds_values.append(np.round(rmssd, 2))
#     stress_indices.append(np.round(stress_index, 2))
#     lf_hf_values.append(np.round(lf_power / hf_power if hf_power != 0 else np.nan, 2))
#     hurst_exponents.append(np.round(hurst_exponent, 2))
#     state_labels.append(state)

# summary = pd.DataFrame(
#     {
#         "subject": subject_names,
#         "mean": mean_rr_values,
#         "sdnn": sdnn_values,
#         "rmssd": rmssds_values,
#         "stress_index": stress_indices,
#         "lf_hf": lf_hf_values,
#         "hurst": hurst_exponents,
#         "state": state_labels,
#     }
# )
# summary.to_csv("output/hrv_summary.csv", index=False)
# print("=====  Сводка  =====")
# print(summary.to_string())


if __name__ == "__main__":
    run(FILES)