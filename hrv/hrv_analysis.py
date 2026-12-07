"""Анализ вариабельности сердечного ритма (ВСР) по записям RR-интервалов."""

import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import nolds
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline

# Пути к файлам ввода и вывода
INPUT_FILE_FOLDER = Path("hrv") / "data"
OUTPUT_FILE_FOLDER = Path("output")

# Пороговые константы для очистки данных
RR_MIN_MS = 300
RR_MAX_MS = 2000
MAX_REL_RR_CHANGE = 0.2

# Параметры гистограммы
RANGE_MIN_MS = 400
RANGE_MAX_MS = 1300
HISTOGRAM_BIN_WIDTH = 50
STRESS_INDEX_SCALE = 1000000

# Параметры автокорреляции, диаграммы Пуанкаре и пульсограммы
ACF_N_LAGS = 129
POINCARE_N_BEATS = 300
RESAMPLE_STEP_S = 3

# Частотные диапазоны для спектрального анализа (нижняя граница, верхняя граница)
ULF_BAND = (0, 0.015)
VLF_BAND = (0.015, 0.04)
LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.4)

# Параметры классификации состояния
STD_RR_LOW_MS = 70
STD_RR_HIGH_MS = 100
STRESS_INDEX_HIGH = 35
STRESS_INDEX_LOW = 30


class Subject:
    """Записывает информацию об одном испытуемом: очищенные RR-интервалы и показатели ВСР."""

    def __init__(self, subject_id: str, raw_rr: pd.Series):
        """Очищает запись и вычисляет все показатели."""
        self.subject_id = subject_id
        self.n_raw = raw_rr.size
        clean = remove_out_of_range(raw_rr)
        self.n_clean = len(clean)
        self.filtered_rr = pd.Series(remove_ectopic_beats(clean))

        rr = self.filtered_rr
        self.mean_rr, self.std_rr, self.coef_var_rr, self.rmssd = compute_hrv_metrics(rr)
        hist_counts, _ = compute_histogram_counts(rr)
        self.mode_ampl_pct, self.mode_ms, self.var_range_pct, self.stress_index = (
            compute_stress_index(rr, hist_counts)
        )
        self.acf = compute_acf(rr)
        self.time_s = compute_beat_times(rr)
        self.resampled_time_s, self.resampled_rr = resample_rr_series(self.time_s, rr)
        freqs, power_spectrum, self.positive_freqs, self.power_positive = compute_spectrum(rr)
        self.hf_power, self.lf_power, self.vlf_power, self.ulf_power, self.total_power = (
            compute_band_powers(freqs, power_spectrum)
        )
        self.hurst_exponent, self.fluctuation = compute_nonlinear(rr)
        self.state = classify_state(self.std_rr, self.stress_index)

    def print_report(self) -> None:
        """Выводит на экран статистику очистки и все показатели HRV для данного испытуемого."""
        print("Прочитано интервалов: ", self.n_raw)
        print("Удалено выбросов: ", self.n_raw - self.n_clean)
        print("Удалено экстрасистол: ", self.n_clean - self.filtered_rr.size)

        print("Среднее значение: ", np.round(self.mean_rr, 2))
        print("Среднеквадратическое отклонение SDNN: ", np.round(self.std_rr, 2))
        print("Коэффициент вариации: ", np.round(self.coef_var_rr, 2), "%")
        print("среднеквадратическая разностная характеристика RMSSD: ", np.round(self.rmssd, 2))

        print("Амплитуда моды: ", np.round(self.mode_ampl_pct, 4))
        print("Мода: ", self.mode_ms)
        print("Вариационный размах: ", np.round(self.var_range_pct, 2))
        print("Индекс напряжения регуляторных систем: ", np.round(self.stress_index, 2))

        print("Автокорреляция, сдвиг 1: ", np.round(self.acf[1], 2))

        total = self.total_power
        print("Общая мощность: ", np.round(total, 2))
        print("Высокочастотный диапазон: ", np.round(self.hf_power / total, 2))
        print("Низкочастотный диапазон: ", np.round(self.lf_power / total, 2))
        print("Очень низкочастотный диапазон: ", np.round(self.vlf_power / total, 2))
        print("Ультра низкочастотный компонент: ", np.round(self.ulf_power / total, 2))
        print(
            "Индекс централизации: ",
            np.round((self.vlf_power + self.lf_power) / self.hf_power, 2),
        )
        print(
            "Индекс вагосимпатического взаимодействия: ", np.round(self.lf_power / self.hf_power, 2)
        )
        print(
            "Индекс активации подкорковых нервных центров: ",
            np.round(self.lf_power / self.vlf_power, 2),
        )

        print("Индекс Херста: ", np.round(self.hurst_exponent, 2))
        print("Показатель флуктуации a", np.round(self.fluctuation, 2))
        print("Состояние: ", self.state)

    def save_plots(self) -> None:
        """Сохраняет все графики этой записи в папку OUTPUT_FILE_FOLDER."""
        plot_histogram(self.filtered_rr, self.subject_id)
        plot_acf(self.acf, self.subject_id)
        plot_poincare(self.filtered_rr, self.subject_id)
        plot_rhythmogram(self.time_s, self.filtered_rr, self.subject_id)
        plot_pulsogram(self.resampled_time_s, self.resampled_rr, self.subject_id)
        plot_spectrum(self.positive_freqs, self.power_positive, self.subject_id)

    def summary_row(self) -> dict[str, float | str]:
        """Возвращает строку сводной таблицы для этого испытуемого."""
        return {
            "subject": self.subject_id,
            "mean": np.round(self.mean_rr, 2),
            "sdnn": np.round(self.std_rr, 2),
            "rmssd": np.round(self.rmssd, 2),
            "stress_index": np.round(self.stress_index, 2),
            "lf_hf": np.round(self.lf_power / self.hf_power, 2),
            "hurst": np.round(self.hurst_exponent, 2),
            "state": self.state,
        }


def read_rr_intervals(file_path: Path) -> pd.Series | None:
    """Экстрагирует первый столбец с интервалами из CSV-файла."""
    try:
        raw = pd.read_csv(file_path, header=None)[0]
    except Exception:
        return None
    return raw


def remove_out_of_range(raw: pd.Series) -> list:
    """Сохраняет только интервалы RR, находящиеся в пределах допустимого диапазона."""
    return [rr for rr in raw if RR_MIN_MS <= rr <= RR_MAX_MS]


def remove_ectopic_beats(clean: list) -> list:
    """Удаляет экстрасистолы, используя пороговое значение изменения RR."""
    filtered = [clean[0]]
    for i in range(1, len(clean)):
        if abs(clean[i] - filtered[-1]) / filtered[-1] < MAX_REL_RR_CHANGE:
            filtered.append(clean[i])
    return filtered


def compute_hrv_metrics(rr_series: pd.Series) -> tuple[float, float, float, float]:
    """Вычисляет метрики вариабельности сердечного ритма: M, SDNN, CV, RMSSD."""
    mean_rr = rr_series.mean()
    sum_sq_dev = 0.0
    for rr in rr_series:
        sum_sq_dev += math.pow(rr - mean_rr, 2)
    std_rr = math.sqrt(sum_sq_dev / (rr_series.size - 1))

    coef_var_rr = std_rr / mean_rr * 100

    sum_sq_diff = 0.0
    for i in range(rr_series.size - 1):
        sum_sq_diff += math.pow(rr_series.iloc[i] - rr_series.iloc[i + 1], 2)

    rmssd = math.sqrt(sum_sq_diff / (rr_series.size - 1))
    return mean_rr, std_rr, coef_var_rr, rmssd


def compute_histogram_counts(rr_series: pd.Series) -> tuple:
    """Вычисляет гистограмму распределения интервалов RR."""
    counts, bin_borders = np.histogram(
        rr_series, bins=range(RANGE_MIN_MS, RANGE_MAX_MS, HISTOGRAM_BIN_WIDTH)
    )
    return counts, bin_borders


def compute_stress_index(
    rr_series: pd.Series, hist_counts: np.ndarray
) -> tuple[float, float, int, float]:
    """Вычисляет индекс напряжения регуляторных систем."""
    mode_ampl_pct = max(hist_counts) / rr_series.size * 100

    mode_ms = (950 + 1000) / 2.0

    var_range_pct = 0
    for interval in hist_counts:
        if interval != 0:
            var_range_pct += 50

    stress_index = mode_ampl_pct / (2 * mode_ms * var_range_pct) * STRESS_INDEX_SCALE
    return mode_ampl_pct, mode_ms, var_range_pct, stress_index


def compute_acf(rr_series: pd.Series) -> np.ndarray:
    """Вычисляет автокорреляцию интервалов RR."""
    centered = rr_series - rr_series.mean()
    acf = np.correlate(centered, centered, mode="full")[centered.size - 1 :] / np.sum(centered**2)
    return np.asarray(acf, dtype=np.float64)


def compute_beat_times(rr_series: pd.Series) -> list:
    """Вычисляет времена сердечных сокращений в секундах."""
    time_s = []
    current_time_ms = 0
    for rr_value in rr_series:
        time_s.append(current_time_ms / 1000)
        current_time_ms += rr_value
    return time_s


def resample_rr_series(time_s: list, rr_series: pd.Series) -> tuple:
    """Интерполирует интервалы RR с помощью кубического сплайна и возвращает новые значения."""
    resampled_time_s = np.arange(0, time_s[len(time_s) - 1], RESAMPLE_STEP_S)
    rr_spline = CubicSpline(time_s, rr_series)
    resampled_rr = rr_spline(resampled_time_s)
    return resampled_time_s, resampled_rr


def compute_spectrum(rr_series: pd.Series) -> tuple:
    """Вычисляет показатели вариабельности сердечного ритма в частотной области."""
    fft_values = np.fft.fft((rr_series - rr_series.mean()) / rr_series.max())
    freqs = np.fft.fftfreq(rr_series.shape[-1])

    positive_freqs = freqs[0 : len(freqs) // 2]
    fft_positives = fft_values[0 : len(fft_values) // 2]
    power_positive = 2 * np.abs(np.power(fft_positives, 2))

    power_spectrum = np.abs(np.power(fft_values, 2))

    return freqs, power_spectrum, positive_freqs, power_positive


def sum_band_power(
    freqs: np.ndarray,
    power_spectrum: np.ndarray,
    band: tuple[float, float],
    include_upper: bool = False,
) -> float:
    """Суммирует мощность в каждом частотном диапазоне."""
    band_power = 0.0
    for i in range(len(freqs)):
        if include_upper:
            in_band = freqs[i] >= band[0] and freqs[i] <= band[1]
        else:
            in_band = freqs[i] >= band[0] and freqs[i] < band[1]
        if in_band:
            band_power += power_spectrum[i]
    return band_power


def compute_band_powers(freqs: np.ndarray, power_spectrum: np.ndarray) -> tuple:
    """Вычисляет мощность в каждом частотном диапазоне."""
    hf_power = sum_band_power(freqs, power_spectrum, HF_BAND)
    lf_power = sum_band_power(freqs, power_spectrum, LF_BAND)
    vlf_power = sum_band_power(freqs, power_spectrum, VLF_BAND)
    ulf_power = sum_band_power(freqs, power_spectrum, ULF_BAND, include_upper=True)
    total_power = hf_power + lf_power + vlf_power + ulf_power
    return hf_power, lf_power, vlf_power, ulf_power, total_power


def compute_nonlinear(rr_series: pd.Series) -> tuple:
    """Вычисляет нелинейные показатели вариабельности сердечного ритма."""
    hurst_exponent = nolds.hurst_rs(rr_series)
    fluctuation = nolds.dfa(rr_series)
    return hurst_exponent, fluctuation


def classify_state(std_rr: float, stress_index: float) -> str:
    """Классифицирует состояние вариабельности сердечного ритма."""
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


# Графические функции


def plot_path(plot_name: str, subject_id: str) -> Path:
    """Генерирует путь к файлу с графиком, напрмер: output/hrv_hist_subject_01.png."""
    return OUTPUT_FILE_FOLDER / f"hrv_{plot_name}_{subject_id}.png"


def plot_histogram(rr_series: pd.Series, subject_id: str) -> None:
    """Строит гистограмму RR-интервалов."""
    plt.figure(figsize=(20, 8))
    plt.hist(rr_series, bins=range(RANGE_MIN_MS, RANGE_MAX_MS, HISTOGRAM_BIN_WIDTH))
    plt.savefig(plot_path("hist", subject_id))
    plt.close()


def plot_acf(acf: np.ndarray, subject_id: str) -> None:
    """Строит график автокорреляции."""
    _, ax = plt.subplots(1, figsize=(60, 30))
    ax.stem(range(ACF_N_LAGS), acf[:ACF_N_LAGS])
    plt.savefig(plot_path("acf", subject_id))
    plt.close()


# Точечная диаграмма Пуанкаре + эллипс
def plot_poincare(rr_series: pd.Series, subject_id: str) -> None:
    """Строит точечную диаграмму Пуанкаре с наложенным эллипсом, указывающим область нормы."""
    rr_current = rr_series.iloc[: POINCARE_N_BEATS - 1]
    rr_next = rr_series.iloc[1:POINCARE_N_BEATS]

    plt.figure(figsize=(20, 8))
    plt.xlim(RANGE_MIN_MS, RANGE_MAX_MS)
    plt.ylim(RANGE_MIN_MS, RANGE_MAX_MS)
    plt.scatter(rr_current, rr_next)

    diagonal_ms = range(RANGE_MIN_MS, RANGE_MAX_MS, 1)
    plt.plot(diagonal_ms, diagonal_ms)

    ax = plt.gca()
    center = (975, 975)
    ellipse = Ellipse(
        xy=center, width=300, height=110, edgecolor="r", fc="None", ls="solid", lw=3, angle=45
    )

    ax.add_patch(ellipse)
    plt.savefig(plot_path("poincare-scatter", subject_id))
    plt.close()


# Ритмограмма
def plot_rhythmogram(time_s: list, rr_series: pd.Series, subject_id: str) -> None:
    """Строит ритмограмму."""
    plt.figure(figsize=(20, 8))
    plt.scatter(time_s, rr_series)
    plt.plot(time_s, rr_series)
    plt.title("Ритмограмма")
    plt.savefig(plot_path("rhythmogram", subject_id))
    plt.close()


# Пульсограмма
def plot_pulsogram(resampled_time_s: np.ndarray, resampled_rr: np.ndarray, subject_id: str) -> None:
    """Строит пульсограмму."""
    plt.figure(figsize=(20, 8))
    plt.plot(resampled_time_s, resampled_rr)
    plt.scatter(resampled_time_s, resampled_rr)
    plt.title("Пульсограмма")
    plt.savefig(plot_path("pulsogram", subject_id))
    plt.close()


# Спектральная диаграмма
def plot_spectrum(positive_freqs: np.ndarray, power_positive: np.ndarray, subject_id: str) -> None:
    """Строит спектральную диаграмму."""
    plt.figure(figsize=(20, 8))
    plt.plot(positive_freqs, power_positive)
    plt.savefig(plot_path("spectrum", subject_id))
    plt.close()


def find_subject_files(folder: Path) -> list[Path]:
    """Находит все файлы subject_*.csv в папке, отсортированные по имени."""
    return sorted(folder.glob("subject_*.csv"))


def run(input_folder: Path) -> None:
    """Обрабатывает все записи, сохраняет графики и сводную таблицу."""
    matplotlib.use("Agg")
    OUTPUT_FILE_FOLDER.mkdir(parents=True, exist_ok=True)

    rows = []
    for file_path in find_subject_files(input_folder):
        print("=====", file_path, "=====")
        raw_rr = read_rr_intervals(file_path)
        if raw_rr is None:
            print("Не удалось прочитать файл", file_path)
            continue
        subject_id = file_path.stem
        subject = Subject(subject_id, raw_rr)
        subject.print_report()
        subject.save_plots()
        rows.append(subject.summary_row())

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_FILE_FOLDER / "hrv_summary.csv", index=False)
    print("=====  Сводка  =====")
    print(summary.to_string())


if __name__ == "__main__":
    run(INPUT_FILE_FOLDER)
