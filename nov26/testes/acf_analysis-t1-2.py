import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

path = Path(
    r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic"
)
file_input = path / "preprocessed_allch_data.npz"

with np.load(file_input, allow_pickle=True) as loaded:
    data = loaded["data"]
    fs = float(loaded["fs"])
    channel_labels = loaded["channel_labels"]

if data.shape[0] > data.shape[1]:
    data = data.T

n_channels, n_samples = data.shape

out_dir = path / "analise_acf" / "03_metricas_ritmo_e_memoria"
out_dir.mkdir(parents=True, exist_ok=True)


def save_fig_safe(fig, filepath: Path, dpi: int = 300):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    abs_path = os.path.abspath(filepath)
    win_long_path = "\\\\?\\" + abs_path if (os.name == "nt" and not abs_path.startswith("\\\\?\\")) else abs_path
    fig.savefig(win_long_path, dpi=dpi)


def compute_moving_var(signal: np.ndarray, window_size: int) -> np.ndarray:
    window = np.ones(window_size) / window_size
    moving_mean = np.convolve(signal, window, mode="same")
    return np.convolve((signal - moving_mean) ** 2, window, mode="same")


def compute_acf(segment: np.ndarray, max_lag_samples: int) -> np.ndarray:
    x = np.asarray(segment, dtype=np.float64)
    n = len(x)
    if n < 20:
        return np.array([])
    x_c = x - np.mean(x)
    denom = np.dot(x_c, x_c)
    if denom <= 1e-15:
        return np.array([])
    max_lag = min(max_lag_samples, n - 1)
    full_corr = np.correlate(x_c, x_c, mode="full")
    return full_corr[n - 1 : n - 1 + max_lag + 1] / denom


def summarize_acf_metrics(acf_curve: np.ndarray, fs_hz: float, decay_thresh: float = 0.20) -> dict:
    """Extrai métricas de periodicidade (1º pico após lag > 0) e persistência (|ACF|)."""
    lags_s = np.arange(len(acf_curve)) / fs_hz
    abs_acf = np.abs(acf_curve)

    # Área normalizada sob |ACF| (persistência média na janela de lags)
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    auc_abs = float(trapz_fn(abs_acf, lags_s) / lags_s[-1]) if len(lags_s) > 1 and lags_s[-1] > 0 else np.nan

    # Tempo até |ACF| cair abaixo de decay_thresh pela primeira vez (após lag 0)
    below = np.where(abs_acf[1:] < decay_thresh)[0]
    if len(below) > 0:
        decay_time_s = float(lags_s[1 + below[0]])
    else:
        decay_time_s = float(lags_s[-1])

    # Primeiro pico positivo relevante após lag mínimo de 10 ms (evita borda de lag=0)
    min_peak_lag = max(1, int(0.01 * fs_hz))
    peaks, _ = find_peaks(acf_curve[min_peak_lag:], prominence=0.05)
    if len(peaks) > 0:
        pk_idx = min_peak_lag + int(peaks[0])
        period_s = float(lags_s[pk_idx])
        freq_hz = float(1.0 / period_s) if period_s > 0 else np.nan
        peak_val = float(acf_curve[pk_idx])
    else:
        period_s, freq_hz, peak_val = np.nan, np.nan, np.nan

    return {
        "auc_abs": auc_abs,
        "decay_time_s": decay_time_s,
        "period_s": period_s,
        "freq_hz": freq_hz,
        "peak_val": peak_val,
    }


window_samples = int(2.0 * fs)
min_gap_samples = int(5.0 * fs)
min_seizure_samples = int(1.0 * fs)
seizure_margin_samples = int(1.0 * fs)
max_lag_seconds = 2.0
max_lag_samples = int(max_lag_seconds * fs)

artifact_start, artifact_end = 725.0, 740.0
art_s0, art_s1 = int(artifact_start * fs), int(artifact_end * fs)
valid_mask = np.ones(n_samples, dtype=bool)
valid_mask[art_s0 : art_s1 + 1] = False

rows = []
channel_curves = {}

for i, label in enumerate(channel_labels):
    sig = data[i]
    r_var = compute_moving_var(sig, window_samples)
    clean_var = r_var[valid_mask]
    var_med = np.median(clean_var)
    mad_std = 1.4826 * np.median(np.abs(clean_var - var_med))
    ref_std = mad_std if mad_std > 1e-6 else np.std(clean_var)
    threshold = var_med + 5.0 * ref_std

    seiz_idx = np.where((r_var > threshold) & valid_mask)[0]
    events = []
    if len(seiz_idx) > 0:
        splits = np.where(np.diff(seiz_idx) > min_gap_samples)[0] + 1
        for ev in np.split(seiz_idx, splits):
            if (ev[-1] - ev[0]) >= min_seizure_samples:
                events.append((int(ev[0]), int(ev[-1])))

    clean_non_ictal = valid_mask.copy()
    for ev0, ev1 in events:
        clean_non_ictal[max(0, ev0 - seizure_margin_samples) : min(n_samples, ev1 + 1 + seizure_margin_samples)] = False

    b_list, i_list = [], []
    for c_num, (s0, s1) in enumerate(events, start=1):
        i0, i1 = s0, min(n_samples, s1 + 1)
        clen = i1 - i0
        prev_end = events[c_num - 2][1] + 1 if c_num > 1 else 0
        p0 = max(0, prev_end, i0 - clen)
        seg_pre = sig[p0:i0]
        seg_ict = sig[i0:i1]

        cand = np.where(clean_non_ictal[:i0])[0]
        tlen = max(len(seg_pre), 50)
        seg_bas = sig[cand[-tlen:]] if len(cand) >= 50 else seg_pre

        ab = compute_acf(seg_bas, max_lag_samples)
        ai = compute_acf(seg_ict, max_lag_samples)
        if len(ab) == max_lag_samples + 1:
            b_list.append(ab)
        if len(ai) == max_lag_samples + 1:
            i_list.append(ai)

    if len(b_list) > 0 and len(i_list) > 0:
        med_b = np.median(np.vstack(b_list), axis=0)
        med_i = np.median(np.vstack(i_list), axis=0)
        channel_curves[str(label)] = (med_b, med_i)

        mb = summarize_acf_metrics(med_b, fs, decay_thresh=0.20)
        mi = summarize_acf_metrics(med_i, fs, decay_thresh=0.20)

        rows.append({
            "Canal": str(label),
            "N_Crises": len(i_list),
            "AUC_abs_Basal": mb["auc_abs"],
            "AUC_abs_Ictal": mi["auc_abs"],
            "Delta_AUC_abs": mi["auc_abs"] - mb["auc_abs"],
            "Tau02_Basal_s": mb["decay_time_s"],
            "Tau02_Ictal_s": mi["decay_time_s"],
            "Freq_1oPico_Basal_Hz": mb["freq_hz"],
            "Freq_1oPico_Ictal_Hz": mi["freq_hz"],
            "Pico_ACF_Ictal": mi["peak_val"],
        })

df_metrics = pd.DataFrame(rows)
df_metrics.to_csv(out_dir / "metricas_acf_por_canal.csv", index=False, encoding="utf-8-sig")

# Gráfico comparativo entre canais: Persistência (AUC |ACF|) Basal vs. Ictal
if not df_metrics.empty:
    x = np.arange(len(df_metrics))
    w = 0.38
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.bar(x - w / 2, df_metrics["AUC_abs_Basal"], width=w, color="tab:blue", alpha=0.8, label="Basal")
    ax.bar(x + w / 2, df_metrics["AUC_abs_Ictal"], width=w, color="tab:red", alpha=0.8, label="Ictal")
    ax.set_xticks(x)
    ax.set_xticklabels(df_metrics["Canal"], rotation=30, ha="right")
    ax.set_ylabel("Persistência Média (Área de |ACF|)")
    ax.set_xlabel("Canal")
    ax.set_title("Comparação de Persistência / Memória Temporal por Canal (Basal vs. Ictal)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    save_fig_safe(fig, out_dir / "persistencia_acf_por_canal.png", dpi=300)
    plt.close(fig)

print(f"[SUCESSO] Métricas e gráfico salvos em: {out_dir.resolve()}")