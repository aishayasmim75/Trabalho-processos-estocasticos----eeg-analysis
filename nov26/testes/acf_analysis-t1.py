import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss

# ==============================================================================
# 1. CARREGAMENTO DOS DADOS E CONFIGURAÇÃO DE CAMINHOS
# ==============================================================================
path = Path(
    r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic"
)
file_input = path / "preprocessed_allch_data.npz"
print("[INFO] Carregando dados pré-processados de:", file_input)

with np.load(file_input, allow_pickle=True) as loaded:
    data = loaded["data"]
    timestamps = loaded["timestamps"] if "timestamps" in loaded else None
    fs = float(loaded["fs"])
    channel_labels = loaded["channel_labels"]
    channel_indices = loaded["channel_indices"] if "channel_indices" in loaded else None

if data.shape[0] > data.shape[1]:
    data = data.T

n_channels, n_samples = data.shape

out_base = path / "analise_acf"
out_stat = out_base / "01_acf_trechos_estacionarios"
out_comp = out_base / "02_comparacao_basal_vs_ictal"
out_stat.mkdir(parents=True, exist_ok=True)
out_comp.mkdir(parents=True, exist_ok=True)


def save_fig_safe(fig, filepath: Path, dpi: int = 300):
    """Salva a figura garantindo existência da pasta e suporte a caminhos longos no Windows."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    abs_path = os.path.abspath(filepath)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        win_long_path = "\\\\?\\" + abs_path
    else:
        win_long_path = abs_path
    fig.savefig(win_long_path, dpi=dpi)


def compute_moving_var(signal: np.ndarray, window_size: int) -> np.ndarray: ## MOVING VARIANCE
    """Calcula variância móvel com janela uniforme."""
    window = np.ones(window_size) / window_size
    moving_mean = np.convolve(signal, window, mode="same")
    return np.convolve((signal - moving_mean) ** 2, window, mode="same")


def compute_acf(segment: np.ndarray, max_lag_samples: int) -> tuple[np.ndarray, float]:
    """
    Calcula a função de autocorrelação normalizada (ACF(0) = 1) até max_lag_samples.
    Retorna (acf_values, bound_95) onde bound_95 = 1.96 / sqrt(N) é referência aproximada
    de ruído branco gaussiano.
    """
    x = np.asarray(segment, dtype=np.float64)
    n = len(x)
    if n < 20: # exgiência mínima de amostras para que a estimativa de defasagens tenha sentido
        return np.array([]), np.nan

    x_centered = x - np.mean(x)
    denom = np.dot(x_centered, x_centered) # soma dos quadrados das diferenças em relação à média
                                        # corresponde a ACF(0) e é usada para normalizar a ACF
    if denom <= 1e-15:
        return np.array([]), np.nan

    max_lag = min(max_lag_samples, n - 1)
    # Autocorrelação não-circular via correlação completa
    full_corr = np.correlate(x_centered, x_centered, mode="full")
    non_neg_corr = full_corr[n - 1 : n - 1 + max_lag + 1] #seleciona apeas os lags não-negativos
                                                #(autocorrelação é simétrica em relação ao lag k=0)
    acf_vals = non_neg_corr / denom

    # referencia de 'ausencia de correlação de ruído branco':
    ## (funciona como uma régua visual rápida para ver se os valores de $\hat{\rho}[k]$ para $k > 0$ são maiores 
    ## do que as flutuações esperadas para um ruído branco de tamanho N)
    bound_95 = 1.96 / np.sqrt(n) 
        #1.96/sqrt(N) é o limite de confiança de 95% para a autocorrelação de um ruído branco gaussiano
        #  (se o sinal fosse ruído branco, a probabilidade de que a autocorrelação estimada para k>0 
        #       esteja fora do intervalo [-bound_95, bound_95] é de 5%)
                                

    return acf_vals, bound_95

## Testes ADF + KPSS para estacionariedade na média:
def is_mean_stationary(segment: np.ndarray, alpha: float = 0.05) -> tuple[bool, float, float]:
    """Avalia estacionariedade na média via combinação ADF (p < alpha) e KPSS (p > alpha)."""
    if segment is None or len(segment) < 50 or np.allclose(segment, segment[0]):
        return False, np.nan, np.nan
    try:
        _, adf_p, *_ = adfuller(segment, autolag="AIC")
        _, kpss_p, *_ = kpss(segment, regression="c", nlags="auto")
    except Exception:
        return False, np.nan, np.nan

    stationary = bool(np.isfinite(adf_p) and np.isfinite(kpss_p) and (adf_p < alpha) and (kpss_p > alpha))
    return stationary, float(adf_p), float(kpss_p)


def find_stationary_baseline_segments(
    sig: np.ndarray,
    clean_mask: np.ndarray,
    seg_len_samples: int,
    n_target: int = 3,
) -> list[np.ndarray]:
    """
    Extrai até n_target trechos contínuos livres de artefato/crises que passem
    no critério conjunto de estacionariedade na média (ADF + KPSS).
    """
    found = []
    # Varre blocos candidatos ao longo do sinal onde clean_mask é True
    idx = 0
    step = max(seg_len_samples // 2, 1)
    while idx + seg_len_samples <= len(sig) and len(found) < n_target:
        block_mask = clean_mask[idx : idx + seg_len_samples]
        if np.all(block_mask):
            seg = sig[idx : idx + seg_len_samples]
            ok, _, _ = is_mean_stationary(seg)
            if ok:
                found.append(seg)
                idx += seg_len_samples  # evita sobreposição excessiva entre trechos
                continue
        idx += step
    return found


# ==============================================================================
# 2. PARÂMETROS DE DETECÇÃO E ACF
# ==============================================================================
window_samples = int(2.0 * fs)
min_gap_samples = int(5.0 * fs)
min_seizure_samples = int(1.0 * fs)
seizure_margin_samples = int(1.0 * fs)

artifact_start = 725.0
artifact_end = 740.0
artifact_start_sample = int(artifact_start * fs)
artifact_end_sample = int(artifact_end * fs)

valid_mask = np.ones(n_samples, dtype=bool)
valid_mask[artifact_start_sample : artifact_end_sample + 1] = False

# Defasagem máxima da ACF em segundos (ajuste conforme a escala temporal de interesse)
max_lag_seconds = 2.0
max_lag_samples = int(max_lag_seconds * fs)
stationary_seg_samples = int(5.0 * fs)

# ==============================================================================
# 3. LOOP POR CANAL: ACF EM TRECHOS ESTACIONÁRIOS E COMPARAÇÃO BASAL vs. ICTAL
# ==============================================================================
for i, label in enumerate(channel_labels):
    sig = data[i]
    print(f"[PROCESSANDO ACF] Canal {label} ({i + 1}/{n_channels})")

    r_var = compute_moving_var(sig, window_samples)
    clean_var = r_var[valid_mask]
    var_median = np.median(clean_var)
    mad_std = 1.4826 * np.median(np.abs(clean_var - var_median))
    ref_std = mad_std if mad_std > 1e-6 else np.std(clean_var)
    threshold = var_median + 5.0 * ref_std

    seizure_indices = np.where((r_var > threshold) & valid_mask)[0]
    detected_events = []
    if len(seizure_indices) > 0:
        splits = np.where(np.diff(seizure_indices) > min_gap_samples)[0] + 1
        for event in np.split(seizure_indices, splits):
            s0, s1 = int(event[0]), int(event[-1])
            if (s1 - s0) >= min_seizure_samples:
                detected_events.append((s0, s1))

    # Máscara global livre de artefato e livre de crises (com margem)
    clean_non_ictal_mask = valid_mask.copy()
    for ev_start, ev_end in detected_events:
        lo = max(0, ev_start - seizure_margin_samples)
        hi = min(n_samples, ev_end + 1 + seizure_margin_samples)
        clean_non_ictal_mask[lo:hi] = False

    # --------------------------------------------------------------------------
    # OBJETIVO 1: Calcular e plotar a ACF dos trechos estacionários do canal
    # --------------------------------------------------------------------------
    stat_segments = find_stationary_baseline_segments(
        sig=sig,
        clean_mask=clean_non_ictal_mask,
        seg_len_samples=stationary_seg_samples,
        n_target=3,
    )

    if len(stat_segments) > 0:
        fig, ax = plt.subplots(figsize=(9.5, 5.0))
        acf_curves = []
        bound_ref = np.nan

        for idx_s, seg_s in enumerate(stat_segments, start=1):
            acf_vals, b95 = compute_acf(seg_s, max_lag_samples)
            if len(acf_vals) == 0:
                continue
            lags_s = np.arange(len(acf_vals)) / fs
            acf_curves.append(acf_vals)
            if np.isfinite(b95):
                bound_ref = b95
            ax.plot(lags_s, acf_vals, alpha=0.65, linewidth=1.4, label=f"Trecho Estacionário #{idx_s}")

        if len(acf_curves) > 0:
            mean_acf = np.mean(np.vstack(acf_curves), axis=0)
            lags_s = np.arange(len(mean_acf)) / fs
            ax.plot(lags_s, mean_acf, color="black", linewidth=2.4, label="ACF Média (Estacionário)")

            if np.isfinite(bound_ref):
                ax.axhline(bound_ref, color="tab:red", linestyle="--", linewidth=1.0, label="±1.96/√N (ref. ruído branco)")
                ax.axhline(-bound_ref, color="tab:red", linestyle="--", linewidth=1.0)

        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax.set_title(f"ACF em Trechos Estacionários (Livres de Crise/Artefato) — {label}")
        ax.set_xlabel("Defasagem / Lag (s)")
        ax.set_ylabel("Autocorrelação Normalizada")
        ax.set_xlim(0, max_lag_seconds)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)
        plt.tight_layout()
        safe_ch = str(label).replace(" ", "_").replace("/", "_")
        save_fig_safe(fig, out_stat / f"acf_estacionario_{safe_ch}.png", dpi=300)
        plt.close(fig)

    # --------------------------------------------------------------------------
    # OBJETIVO 2: Comparar persistência / "memória" entre Basal e Crise (Ictal)
    # --------------------------------------------------------------------------
    if len(detected_events) > 0:
        basal_acfs = []
        ictal_acfs = []

        for crisis_num, (s_start_idx, s_end_idx) in enumerate(detected_events, start=1):
            ictal_start_idx = s_start_idx
            ictal_end_idx = min(n_samples, s_end_idx + 1)
            crisis_len = ictal_end_idx - ictal_start_idx

            prev_end_idx = detected_events[crisis_num - 2][1] + 1 if crisis_num > 1 else 0
            pre_start_idx = max(0, prev_end_idx, ictal_start_idx - crisis_len)
            pre_end_idx = ictal_start_idx

            seg_pre = sig[pre_start_idx:pre_end_idx]
            seg_ict = sig[ictal_start_idx:ictal_end_idx]

            # Usa basal limpo quando disponível; se não houver, usa o pré-ictal truncado
            cand_idx = np.where(clean_non_ictal_mask[:ictal_start_idx])[0]
            target_len = max(len(seg_pre), 50)
            seg_basal = sig[cand_idx[-target_len:]] if len(cand_idx) >= 50 else seg_pre

            acf_b, _ = compute_acf(seg_basal, max_lag_samples)
            acf_i, _ = compute_acf(seg_ict, max_lag_samples)

            if len(acf_b) == max_lag_samples + 1:
                basal_acfs.append(acf_b)
            if len(acf_i) == max_lag_samples + 1:
                ictal_acfs.append(acf_i)

        if len(basal_acfs) > 0 and len(ictal_acfs) > 0:
            mat_b = np.vstack(basal_acfs)
            mat_i = np.vstack(ictal_acfs)
            lags_s = np.arange(max_lag_samples + 1) / fs

            med_b = np.median(mat_b, axis=0)
            q25_b, q75_b = np.percentile(mat_b, [25, 75], axis=0)

            med_i = np.median(mat_i, axis=0)
            q25_i, q75_i = np.percentile(mat_i, [25, 75], axis=0)

            # Envelopes de autocorrelação (|ACF|) para comparar persistência/memória global
            env_b = np.median(np.abs(mat_b), axis=0)
            env_i = np.median(np.abs(mat_i), axis=0)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True)

            # Painel 1: ACF mediana + intervalo interquartil (IQR)
            ax1.plot(lags_s, med_b, color="tab:blue", linewidth=2.2, label="Basal (mediana)")
            ax1.fill_between(lags_s, q25_b, q75_b, color="tab:blue", alpha=0.20, label="Basal (IQR 25–75%)")

            ax1.plot(lags_s, med_i, color="tab:red", linewidth=2.2, label="Ictal / Crise (mediana)")
            ax1.fill_between(lags_s, q25_i, q75_i, color="tab:red", alpha=0.20, label="Ictal / Crise (IQR 25–75%)")

            ax1.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
            ax1.set_title("ACF Mediana e Dispersão (Basal vs. Crise)")
            ax1.set_xlabel("Defasagem / Lag (s)")
            ax1.set_ylabel("Autocorrelação")
            ax1.set_xlim(0, max_lag_seconds)
            ax1.grid(True, linestyle=":", alpha=0.5)
            ax1.legend(loc="upper right", fontsize=8.5)

            # Painel 2: Magnitude |ACF| (persistência / memória sem cancelar oscilações)
            ax2.plot(lags_s, env_b, color="tab:blue", linewidth=2.2, label="|ACF| Basal (mediana)")
            ax2.plot(lags_s, env_i, color="tab:red", linewidth=2.2, label="|ACF| Ictal (mediana)")
            ax2.set_title("Persistência Temporal (|ACF| Mediana): Basal vs. Crise")
            ax2.set_xlabel("Defasagem / Lag (s)")
            ax2.set_ylabel("|Autocorrelação|")
            ax2.grid(True, linestyle=":", alpha=0.5)
            ax2.legend(loc="upper right", fontsize=8.5)

            fig.suptitle(f"Mudança na Persistência Temporal / Memória — {label} (n={len(ictal_acfs)} crises)", fontsize=12)
            plt.tight_layout()
            safe_ch = str(label).replace(" ", "_").replace("/", "_")
            save_fig_safe(fig, out_comp / f"acf_basal_vs_ictal_{safe_ch}.png", dpi=300)
            plt.close(fig)

print(f"\n[SUCESSO] Análises de ACF salvas em:\n -> {out_base.resolve()}")