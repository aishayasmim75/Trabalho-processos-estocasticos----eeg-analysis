import io
import os
from pathlib import Path
import re
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks


# ==============================================================================
# 1. CAMINHOS BASE (INTEGRADOS AOS SCRIPTS ANTERIORES)
# ==============================================================================
data_dir = Path(
    r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic"
)
npz_path = data_dir / "preprocessed_allch_data.npz"

wss_dir = data_dir / "relatorios_comparativos_crises"
csv_wss_path = wss_dir / "tabela_consolidada_wss.csv"

out_base = wss_dir / "analise_acf"
out_stat = out_base / "01_stat"
out_comp = out_base / "02_basal_vs_ictal"
out_metrics = out_base / "03_ritmo_memoria"
for folder in (out_stat, out_comp, out_metrics):
    folder.mkdir(parents=True, exist_ok=True)


def sanitize_filename_part(name: str) -> str:
    """Remove caracteres inválidos em caminhos do Windows e normaliza separadores."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name).strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned.strip(".") or "canal"


def save_fig_safe(fig, filepath, dpi: int = 300):
    """
    Salva figura usando fig.savefig() direto (compatível com paths Unicode e longos
    no Windows). Evita [Errno 22] do open() puro em paths com 'ã' sob OneDrive.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    abs_path = os.path.abspath(str(filepath))

    # Tentativa 1: prefixo \\?\ (matplotlib lida bem com isso; seu path não precisa,
    # mas não atrapalha e já funciona nos seus outros scripts)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        target = "\\\\?\\" + abs_path
    else:
        target = abs_path

    try:
        fig.savefig(target, dpi=dpi)
        return
    except (OSError, IOError, ValueError) as e:
        print(f"[WARN] savefig com \\\\?\\ falhou: {e}. Fallback 2...")

    # Tentativa 2: path absoluto sem prefixo
    try:
        fig.savefig(abs_path, dpi=dpi)
        return
    except (OSError, IOError, ValueError) as e:
        print(f"[WARN] savefig sem prefixo falhou: {e}. Fallback 3 (%TEMP%)...")

    # Tentativa 3: salvar em %TEMP% (curto, ASCII) e mover via os.replace
    import tempfile
    import shutil
    tmp_file = Path(tempfile.gettempdir()) / "acf_plot_temp.png"
    fig.savefig(str(tmp_file), dpi=dpi, format="png")
    try:
        os.replace(str(tmp_file), abs_path)
    except OSError:
        shutil.move(str(tmp_file), abs_path)

def compute_acf(segment: np.ndarray, max_lag_samples: int) -> tuple[np.ndarray, float]:
    """
    Calcula a ACF normalizada (autocovariância centrada dividida por ACF[0] = 1)
    até max_lag_samples para lags não-negativos.
    Retorna (acf_values, bound_95).
    """
    x = np.asarray(segment, dtype=np.float64)
    n = len(x)
    if n < 20:  # exigência mínima de amostras para que a estimativa de defasagens tenha sentido
        return np.array([]), np.nan

    x_centered = x - np.mean(x)
    denom = np.dot(x_centered, x_centered)  # soma dos quadrados das diferenças em relação à média
                                            # corresponde a ACF(0) e é usada para normalizar a ACF
    if denom <= 1e-15:
        return np.array([]), np.nan

    max_lag = min(max_lag_samples, n - 1)
    full_corr = np.correlate(x_centered, x_centered, mode="full")
    non_neg_corr = full_corr[n - 1 : n - 1 + max_lag + 1]  # seleciona apenas os lags não-negativos
                                                           # (autocorrelação é simétrica em relação ao lag k=0)
    acf_vals = non_neg_corr / denom

    # referencia de 'ausencia de correlação de ruído branco':
    ## (funciona como uma régua visual rápida para ver se os valores de rho_hat[k] para k > 0 são maiores
    ## do que as flutuações esperadas para um ruído branco de tamanho N)
    bound_95 = 1.96 / np.sqrt(n)
        # 1.96/sqrt(N) é o limite de confiança de 95% para a autocorrelação de um ruído branco gaussiano
        #  (se o sinal fosse ruído branco, a probabilidade de que a autocorrelação estimada para k>0
        #       esteja fora do intervalo [-bound_95, bound_95] é de 5%)
    return acf_vals, bound_95


def summarize_acf_metrics(acf_curve: np.ndarray, fs_hz: float, decay_thresh: float = 0.20) -> dict:
    """Extrai métricas de periodicidade (1º pico após lag > 0) e persistência (|ACF|)."""
    if acf_curve is None or len(acf_curve) < 2 or not np.isfinite(fs_hz) or fs_hz <= 0:
        return {
            "auc_abs": np.nan,
            "decay_time_s": np.nan,
            "period_s": np.nan,
            "freq_hz": np.nan,
            "peak_val": np.nan,
        }

    lags_s = np.arange(len(acf_curve)) / fs_hz
    abs_acf = np.abs(acf_curve)

    # Área normalizada sob |ACF| (persistência média na janela de lags)
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    auc_abs = float(trapz_fn(abs_acf, lags_s) / lags_s[-1]) if lags_s[-1] > 0 else np.nan

    # Tempo até |ACF| cair abaixo de decay_thresh pela primeira vez (após lag 0)
    below = np.where(abs_acf[1:] < decay_thresh)[0]
    if len(below) > 0:
        decay_time_s = float(lags_s[1 + below[0]])
    else:
        decay_time_s = float(lags_s[-1])

    # Primeiro pico positivo relevante após lag mínimo de 10 ms (evita borda de lag=0)
    min_peak_lag = max(1, int(0.01 * fs_hz))
    if len(acf_curve) > min_peak_lag:
        peaks, _ = find_peaks(acf_curve[min_peak_lag:], prominence=0.05)
    else:
        peaks = np.array([])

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


# ==============================================================================
# 2. CARREGAMENTO DO SINAL (.npz) E DA TABELA WSS CONSOLIDADA (.csv)
# ==============================================================================
with np.load(npz_path, allow_pickle=True) as loaded:
    data = loaded["data"]
    fs = float(loaded["fs"])
    channel_labels = [str(lbl) for lbl in loaded["channel_labels"]]

if data.shape[0] > data.shape[1]:
    data = data.T

ch_to_idx = {lbl: idx for idx, lbl in enumerate(channel_labels)}

df_wss = pd.read_csv(csv_wss_path)
for col in ["Inicio_s", "Fim_s", "Duracao_s", "Variancia"]:
    df_wss[col] = pd.to_numeric(df_wss[col], errors="coerce")

max_lag_seconds = 2.0
max_lag_samples = int(max_lag_seconds * fs)

metrics_rows = []

# ==============================================================================
# 3. ANÁLISE DE ACF POR CANAL USANDO OS INTERVALOS E RÓTULOS WSS
# ==============================================================================
for canal, df_ch in df_wss.groupby("Canal", sort=False):
    canal_str = str(canal)
    if canal_str not in ch_to_idx:
        print(f"[AVISO] Canal '{canal_str}' não encontrado em channel_labels. Pulando.")
        continue

    sig = data[ch_to_idx[canal_str]]
    n_samples = len(sig)
    safe_ch = sanitize_filename_part(canal_str)

    # --------------------------------------------------------------------------
    # 3.1) ACF nos trechos basais/estacionários já validados (WSS Estacionario)
    # --------------------------------------------------------------------------
    # pegando apenas os trechos classificados como "Pre-Ictal" e com conclusão "WSS Estacionario"
    # e dropando as linhas com valores NaN em Inicio_s ou Fim_s (que não podem ser usados para fatiar o sinal)
    df_ref_stat = df_ch[
        (df_ch["Periodo"] == "Pre-Ictal")
        & (df_ch["Conclusao_WSS"].astype(str).str.contains("WSS Estacionario", na=False))
    ].dropna(subset=["Inicio_s", "Fim_s"])

    stat_acfs = []
    bound_ref = np.nan
    if not df_ref_stat.empty:
        n_ref = len(df_ref_stat)

        # ===== SOLUÇÃO B: layout expandido + colormap + legenda compacta abaixo =====
        fig, ax = plt.subplots(figsize=(13.0, 6.5))

        # Colormap para evitar reciclagem de cores (30+ curvas > 10 cores do ciclo padrão)
        colors = cm.viridis(np.linspace(0.05, 0.95, max(n_ref, 1)))

        for color, (_, row) in zip(colors, df_ref_stat.iterrows()):
            i0 = max(0, int(round(row["Inicio_s"] * fs)))  # Converte os instantes Inicio_s e Fim_s (em segundos)
                                                           # para índices de amostra multiplicando por fs e arredondando para inteiro.
            i1 = min(n_samples, int(round(row["Fim_s"] * fs)))
                # max -> impede índices negativos (caso Inicio_s seja < 0),
                # min -> impede índices maiores que n_samples (caso Fim_s seja > duração do sinal)

            acf_vals, b95 = compute_acf(sig[i0:i1], max_lag_samples)  # ACF normalizada para o trecho selecionado

            if len(acf_vals) == 0:
                continue
            lags_s = np.arange(len(acf_vals)) / fs  # converte os índices de defasagem de amostras para segundos
            stat_acfs.append(acf_vals)
            if np.isfinite(b95):
                bound_ref = b95
            ax.plot(
                lags_s,
                acf_vals,
                color=color,
                alpha=0.55,
                linewidth=1.0,
                label=f"{row['Crise']} ({row['Inicio_s']:.1f}–{row['Fim_s']:.1f}s)",
            )
                # plota a curva individual daquele trecho com transparência e rótulo indicando a crise e o intervalo em segundos

        if stat_acfs:
            # Alinha pelo menor comprimento disponível caso algum trecho seja mais curto que max_lag_samples
            min_len = min(len(a) for a in stat_acfs)
            mat_stat = np.vstack([a[:min_len] for a in stat_acfs])
            med_stat = np.median(mat_stat, axis=0)
            lags_med = np.arange(min_len) / fs
            ax.plot(
                lags_med,
                med_stat,
                color="black",
                linewidth=2.4,
                label="ACF Mediana (Trechos WSS Estacionários)",
                zorder=5,
            )

            if np.isfinite(bound_ref):
                ax.axhline(
                    bound_ref,
                    color="tab:red",
                    linestyle="--",
                    linewidth=1.0,
                    label="±1.96/√N (ref. ruído branco)",
                )
                ax.axhline(-bound_ref, color="tab:red", linestyle="--", linewidth=1.0)

        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax.set_title(
            f"ACF em Trechos Estacionários Validados (WSS Estacionario Ref) — {canal_str} (n={n_ref})"
        )
        ax.set_xlabel("Defasagem / Lag (s)")
        ax.set_ylabel("Autocorrelação Normalizada")
        ax.set_xlim(0, max_lag_seconds)
        ax.set_ylim(-0.4, 1.05)
        ax.grid(True, linestyle=":", alpha=0.5)

        # Legenda compacta abaixo do eixo (4 colunas, fonte 7pt, sem moldura)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=4,
            fontsize=7,
            frameon=False,
            handlelength=1.2,
            columnspacing=1.0,
            labelspacing=0.4,
        )

        plt.subplots_adjust(bottom=0.30)
        save_fig_safe(fig, out_stat / f"acf_estacionario_{safe_ch}.png", dpi=300)
        plt.close(fig)

    # --------------------------------------------------------------------------
    # 3.2) Comparação de persistência / "memória" entre Pre-Ictal e Ictal + Métricas
    # --------------------------------------------------------------------------
    # Para cada crise, pega o trecho Pre-Ictal e o trecho Ictal correspondente,
    # calcula a ACF de cada um e armazena para comparação.
    basal_acfs = []
    ictal_acfs = []

    for crise, df_cr in df_ch.groupby("Crise", sort=False):
        by_p = df_cr.set_index("Periodo")
        if "Pre-Ictal" not in by_p.index or "Ictal" not in by_p.index:
            continue

        pre_row = by_p.loc["Pre-Ictal"]
        ict_row = by_p.loc["Ictal"]
        if not (np.isfinite(pre_row["Inicio_s"]) and np.isfinite(pre_row["Fim_s"]) and np.isfinite(ict_row["Inicio_s"]) and np.isfinite(ict_row["Fim_s"])):
            continue

        # traduzindo os instantes de tempo em segundos (da planilha .csv)
        # para posições inteiras de amostras no vetor de sinal (sig):
        p0 = max(0, int(round(pre_row["Inicio_s"] * fs)))
        p1 = min(n_samples, int(round(pre_row["Fim_s"] * fs)))
        i0 = max(0, int(round(ict_row["Inicio_s"] * fs)))
        i1 = min(n_samples, int(round(ict_row["Fim_s"] * fs)))

        # ACFs
        acf_b, _ = compute_acf(sig[p0:p1], max_lag_samples)
        acf_i, _ = compute_acf(sig[i0:i1], max_lag_samples)

        if len(acf_b) > 1 and len(acf_i) > 1:
            basal_acfs.append(acf_b)
            ictal_acfs.append(acf_i)

    if basal_acfs and ictal_acfs:
        # Encontrando o menor comprimento comum (min_len) entre todas as curvas basais e
        # ictais coletadas no canal, garantindo que mat_b e mat_i tenham exatamente o
        # mesmo número de colunas (mesmas defasagens em segundos)
        min_len_b = min(len(a) for a in basal_acfs)
        min_len_i = min(len(a) for a in ictal_acfs)
        min_len = min(min_len_b, min_len_i)

        mat_b = np.vstack([a[:min_len] for a in basal_acfs])  # matriz basal (n_crises x n_lags)
        mat_i = np.vstack([a[:min_len] for a in ictal_acfs])  # matriz ictal
        lags_s = np.arange(min_len) / fs

        # mediana e quartis (25% e 75%) para cada defasagem (coluna) da matriz
        med_b = np.median(mat_b, axis=0)
        q25_b, q75_b = np.percentile(mat_b, [25, 75], axis=0)
        med_i = np.median(mat_i, axis=0)
        q25_i, q75_i = np.percentile(mat_i, [25, 75], axis=0)

        # medianas dos valores absolutos da ACF para cada defasagem (coluna) da matriz (|ACF|)
        env_b = np.median(np.abs(mat_b), axis=0)
        env_i = np.median(np.abs(mat_i), axis=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True)

        ax1.plot(lags_s, med_b, color="tab:blue", linewidth=2.2, label="Pre-Ictal (mediana)")
        ax1.fill_between(lags_s, q25_b, q75_b, color="tab:blue", alpha=0.20, label="Pre-Ictal (IQR 25–75%)")

        ax1.plot(lags_s, med_i, color="tab:red", linewidth=2.2, label="Ictal (mediana)")
        ax1.fill_between(lags_s, q25_i, q75_i, color="tab:red", alpha=0.20, label="Ictal (IQR 25–75%)")

        ax1.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax1.set_title("ACF Mediana e Dispersão (Pre-Ictal vs. Ictal)")
        ax1.set_xlabel("Defasagem / Lag (s)")
        ax1.set_ylabel("Autocorrelação")
        ax1.set_xlim(0, lags_s[-1])
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="upper right", fontsize=8.5)

        ax2.plot(lags_s, env_b, color="tab:blue", linewidth=2.2, label="|ACF| Pre-Ictal (mediana)")
        ax2.plot(lags_s, env_i, color="tab:red", linewidth=2.2, label="|ACF| Ictal (mediana)")
        ax2.set_title("Persistência Temporal (|ACF| Mediana): Pre-Ictal vs. Ictal")
        ax2.set_xlabel("Defasagem / Lag (s)")
        ax2.set_ylabel("|Autocorrelação|")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(loc="upper right", fontsize=8.5)

        fig.suptitle(f"Persistência Temporal / Memória (Base WSS) — {canal_str} (n={len(mat_i)} crises)", fontsize=12)
        plt.tight_layout()
        save_fig_safe(fig, out_comp / f"acf_basal_vs_ictal_{safe_ch}.png", dpi=300)
        plt.close(fig)

        mb = summarize_acf_metrics(med_b, fs, decay_thresh=0.20)
        mi = summarize_acf_metrics(med_i, fs, decay_thresh=0.20)

        metrics_rows.append({
            "Canal": canal_str,
            "N_Crises": len(mat_i),
            "Janela_Lag_Max_s": float(lags_s[-1]),
            "AUC_abs_Basal": mb["auc_abs"],
            "AUC_abs_Ictal": mi["auc_abs"],
            "Delta_AUC_abs": mi["auc_abs"] - mb["auc_abs"] if (np.isfinite(mi["auc_abs"]) and np.isfinite(mb["auc_abs"])) else np.nan,
            "Tau02_Basal_s": mb["decay_time_s"],
            "Tau02_Ictal_s": mi["decay_time_s"],
            "Freq_1oPico_Basal_Hz": mb["freq_hz"],
            "Freq_1oPico_Ictal_Hz": mi["freq_hz"],
            "Pico_ACF_Ictal": mi["peak_val"],
        })

# ==============================================================================
# 4. TABELA DE MÉTRICAS E COMPARAÇÃO ENTRE CANAIS: PERSISTÊNCIA (AUC |ACF|)
# ==============================================================================
df_metrics = pd.DataFrame(metrics_rows)
df_metrics.to_csv(out_metrics / "metricas_acf_por_canal.csv", index=False, encoding="utf-8-sig")

if not df_metrics.empty:
    x = np.arange(len(df_metrics))
    w = 0.38
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.bar(x - w / 2, df_metrics["AUC_abs_Basal"], width=w, color="tab:blue", alpha=0.8, label="Pre-Ictal (Basal)")
    ax.bar(x + w / 2, df_metrics["AUC_abs_Ictal"], width=w, color="tab:red", alpha=0.8, label="Ictal")
    ax.set_xticks(x)
    ax.set_xticklabels(df_metrics["Canal"], rotation=30, ha="right")
    ax.set_ylabel("Persistência Média (Área de |ACF|)")
    ax.set_xlabel("Canal")
    ax.set_title("Comparação de Persistência / Memória Temporal por Canal (Basal vs. Ictal)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    save_fig_safe(fig, out_metrics / "persistencia_acf_por_canal.png", dpi=300)
    plt.close(fig)

print(f"\n[SUCESSO] ACF integrada, métricas e gráficos salvos em:\n -> {out_base.resolve()}")