import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.tsa.stattools import adfuller, kpss

# Opcional: evita poluir o terminal com InterpolationWarning do statsmodels
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="statsmodels")


# 1. Carregar os dados pré-processados
path = Path(
    r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic"
)
file_input = path / "preprocessed_allch_data.npz"
print("[INFO] Carregando dados pré-processados de:", file_input)

with np.load(file_input, allow_pickle=True) as loaded:
    data = loaded["data"]
    timestamps = loaded["timestamps"]
    fs = float(loaded["fs"])
    channel_labels = loaded["channel_labels"]
    channel_indices = loaded["channel_indices"]

if data.shape[0] > data.shape[1]:
    data = data.T

n_channels, n_samples = data.shape

# Pasta específica para os relatórios comparativos por canal
output_dir = path / "relatorios_comparativos_crises"
output_dir.mkdir(parents=True, exist_ok=True)
print(f"[INFO] Relatórios comparativos serão salvos em: {output_dir.resolve()}")


def compute_moving_stats(signal, window_size):
    """Calcula média e variância móvel usando convolução com janela uniforme."""
    window = np.ones(window_size) / window_size
    moving_mean = np.convolve(signal, window, mode="same")
    moving_var = np.convolve((signal - moving_mean) ** 2, window, mode="same")
    return moving_mean, moving_var


def run_stationarity_tests(segment):
    """Aplica ADF e KPSS em um trecho do sinal e retorna métricas e status."""
    # Evita falhas caso o segmento seja muito curto ou constante
    if segment is None or len(segment) < 20 or np.allclose(segment, segment[0]):
        return {
            "n_samples": len(segment) if segment is not None else 0,
            "adf_stat": np.nan,
            "adf_p": np.nan,
            "adf_stat_ok": False,
            "kpss_stat": np.nan,
            "kpss_p": np.nan,
            "kpss_stat_ok": False,
            "wss_ok": False,
        }

    try:
        adf_stat, adf_p, *_ = adfuller(segment, autolag="AIC")
    except Exception:
        adf_stat, adf_p = np.nan, np.nan

    try:
        kpss_stat, kpss_p, *_ = kpss(segment, regression="c", nlags="auto")
    except Exception:
        kpss_stat, kpss_p = np.nan, np.nan

    adf_stat_ok = bool(np.isfinite(adf_p) and (adf_p < 0.05))
    kpss_stat_ok = bool(np.isfinite(kpss_p) and (kpss_p > 0.05))
    wss_ok = bool(adf_stat_ok and kpss_stat_ok)

    return {
        "n_samples": len(segment),
        "adf_stat": adf_stat,
        "adf_p": adf_p,
        "adf_stat_ok": adf_stat_ok,
        "kpss_stat": kpss_stat,
        "kpss_p": kpss_p,
        "kpss_stat_ok": kpss_stat_ok,
        "wss_ok": wss_ok,
    }


# Parâmetros de análise e janelamento
window_samples = int(2.0 * fs)
baseline_window_sec = 30.0
baseline_samples = int(baseline_window_sec * fs)
min_gap_samples = int(2.0 * fs)

# Janela de artefato global a ser ignorada (em segundos)
artifact_start = 725.0
artifact_end = 740.0
artifact_start_sample = int(artifact_start * fs)
artifact_end_sample = int(artifact_end * fs)

# 2. Execução comparativa por canal e por crise
for i, label in enumerate(channel_labels):
    sig = data[i]
    print(f"\n[PROCESSANDO] Canal {label} ({i+1}/{n_channels})")

    _, r_var = compute_moving_stats(sig, window_samples)

    var_median = np.median(r_var)
    var_std = np.std(r_var)
    threshold = var_median + 5.0 * var_std

    raw_seizure_indices = np.where(r_var > threshold)[0]
    seizure_indices = np.array([
        idx
        for idx in raw_seizure_indices
        if not (artifact_start_sample <= idx <= artifact_end_sample)
    ])

    detected_events = []
    if len(seizure_indices) > 0:
        splits = np.where(np.diff(seizure_indices) > min_gap_samples)[0] + 1
        for event in np.split(seizure_indices, splits):
            start_idx = int(event[0])
            end_idx = int(event[-1])
            detected_events.append((start_idx, end_idx))

    print(f" -> {len(detected_events)} evento(s) detectado(s) fora do artefato.")

    channel_rows = []

    for crisis_num, (s_start_idx, s_end_idx) in enumerate(detected_events, start=1):
        # Definição dos índices: Pré-Ictal (30s antes), Ictal, Pós-Ictal (30s depois)
        pre_start_idx = max(0, s_start_idx - baseline_samples)
        pre_end_idx = s_start_idx

        ictal_start_idx = s_start_idx
        ictal_end_idx = min(n_samples, s_end_idx + 1)

        post_start_idx = min(n_samples, s_end_idx + 1)
        post_end_idx = min(n_samples, (s_end_idx + 1) + baseline_samples)

        periods = {
            "Pre-Ictal": (
                sig[pre_start_idx:pre_end_idx],
                pre_start_idx / fs,
                pre_end_idx / fs,
            ),
            "Ictal": (
                sig[ictal_start_idx:ictal_end_idx],
                ictal_start_idx / fs,
                ictal_end_idx / fs,
            ),
            "Pos-Ictal": (
                sig[post_start_idx:post_end_idx],
                post_start_idx / fs,
                post_end_idx / fs,
            ),
        }

        for period_name, (seg, t0, t1) in periods.items():
            res = run_stationarity_tests(seg)
            channel_rows.append({
                "Crise": f"Crise_{crisis_num:02d}",
                "Periodo": period_name,
                "Inicio_s": round(t0, 2),
                "Fim_s": round(t1, 2),
                "Duracao_s": round(max(0.0, t1 - t0), 2),
                "ADF_Stat": res["adf_stat"],
                "ADF_p": res["adf_p"],
                "ADF_Stat_OK": res["adf_stat_ok"],
                "KPSS_Stat": res["kpss_stat"],
                "KPSS_p": res["kpss_p"],
                "KPSS_Stat_OK": res["kpss_stat_ok"],
                "WSS_Estacionario": res["wss_ok"],
            })

    # Salvar relatório individual do canal em .txt
    txt_file = output_dir / f"comparativo_crises_{label}.txt"
    with open(txt_file, "w", encoding="utf-8") as f:
        f.write(f"RELATORIO COMPARATIVO DE ESTACIONARIEDADE (PRE-ICTAL / ICTAL / POS-ICTAL)\n")
        f.write(f"Canal: {label} | fs: {fs} Hz | Janela basal: {baseline_window_sec:.1f}s\n")
        f.write(f"Filtro de artefato aplicado: [{artifact_start:.1f}s - {artifact_end:.1f}s]\n")
        f.write(f"Total de crises analisadas: {len(detected_events)}\n")
        f.write("=" * 105 + "\n\n")

        if len(channel_rows) > 0:
            df_ch = pd.DataFrame(channel_rows)
            f.write(df_ch.to_string(index=False))
        else:
            f.write("Nenhuma crise detectada neste canal fora do intervalo de artefato.\n")

        f.write("\n\n" + "=" * 105 + "\n")
        f.write("Legenda:\n")
        f.write("- ADF_Stat_OK: True se p < 0.05 (rejeita raiz unitaria)\n")
        f.write("- KPSS_Stat_OK: True se p > 0.05 (nao rejeita estacionariedade)\n")
        f.write("- WSS_Estacionario: True apenas quando ambos (ADF e KPSS) indicam estacionariedade\n")

print(f"\n[SUCESSO] Relatórios salvos em: {output_dir.resolve()}")