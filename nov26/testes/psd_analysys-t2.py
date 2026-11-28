import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

# ==============================================================================
# 1. CARREGAMENTO DOS DADOS E CONFIGURAÇÃO DE CAMINHOS
# ==============================================================================
path = Path(
    r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic"
)
file_input = path / "preprocessed_allch_data.npz"
print("[INFO] Carregando dados pré-processados de:", file_input)

with np.load(file_input, allow_pickle=True) as loaded: #allow_pickle=True para evitar erro de carregamento de objetos (contem strings)
    data = loaded["data"]
    fs = float(loaded["fs"])
    channel_labels = loaded["channel_labels"]

if data.shape[0] > data.shape[1]:
    data = data.T

n_channels, n_samples = data.shape

out_base = path / "analise_espectral_psd"
out_psd_curves = out_base / "01_psd_basal_vs_ictal"
out_band_shift = out_base / "02_deslocamento_bandas"
out_psd_curves.mkdir(parents=True, exist_ok=True)
out_band_shift.mkdir(parents=True, exist_ok=True)

FREQ_BANDS = {
    "Delta (1-4 Hz)": (1.0, 4.0),
    "Theta (4-8 Hz)": (4.0, 8.0),
    "Alpha (8-13 Hz)": (8.0, 13.0),
    "Beta (13-30 Hz)": (13.0, 30.0),
    "Gamma (30-80 Hz)": (30.0, 80.0),
}


def save_fig_safe(fig, filepath, dpi: int = 300):
    """FIX #3: fig.savefig direto (compatível com Unicode/OneDrive) + fallbacks."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    abs_path = os.path.abspath(str(filepath))
    target = abs_path if abs_path.startswith("\\\\?\\") else "\\\\?\\" + abs_path if os.name == "nt" else abs_path

    try:
        fig.savefig(target, dpi=dpi)
        return
    except (OSError, IOError, ValueError) as e:
        print(f"[WARN] savefig com \\\\?\\ falhou ({e}). Fallback 2...")

    try:
        fig.savefig(abs_path, dpi=dpi)
        return
    except (OSError, IOError, ValueError) as e:
        print(f"[WARN] savefig sem prefixo falhou ({e}). Fallback 3 (%TEMP%)...")

    import tempfile
    import shutil
    tmp = Path(tempfile.gettempdir()) / "psd_temp.png"
    fig.savefig(str(tmp), dpi=dpi, format="png")
    try:
        os.replace(str(tmp), abs_path)
    except OSError:
        shutil.move(str(tmp), abs_path)


def compute_moving_var(signal: np.ndarray, window_size: int) -> np.ndarray:
    """FIX #1: variância móvel REAL (pandas.rolling, sem viés de zero-padding).

    A implementação anterior com np.convolve(mode='same') calculava a média
    móvel do desvio quadrático em relação à média móvel — não a variância
    DENTRO da janela — e criava artefatos de borda nas primeiras/últimas
    window_size amostras. Isso afetava o limiar MAD e, portanto, a detecção
    de crises nas extremidades do registro.
    """
    s = pd.Series(signal)
    return s.rolling(window_size, center=True, min_periods=1).var(ddof=0).to_numpy()


def estimate_welch_psd(segment: np.ndarray, fs_hz: float, max_nperseg: int = 2048):
    """Estima a PSD via Welch ajustando nperseg ao tamanho do segmento.

    NOTA: para segmentos curtos (<3 s), a resolução de frequência cai e
    o número de segmentos Welch é pequeno → variância alta da estimativa.
    Isso é limitação física, não bug. Documentado para o slide de limitações.
    """
    x = np.asarray(segment, dtype=np.float64)
    if len(x) < 32:
        return np.array([]), np.array([])
    x_centered = x - np.mean(x)
    nperseg = min(max_nperseg, len(x_centered))
    noverlap = nperseg // 2 # 50% de overlap → mais segmentos → menos variância
    freqs, psd = welch(
        x_centered,
        fs=fs_hz,
        window="hann", #suaviza bordas do segmento, reduzindo vazamento espectral
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",   # FIX #7: explícito (era default silencioso)
        scaling="density", # integrar sobre Hz dá variância em V² → potência por banda via Parseval
    )
    return freqs, psd


def compute_band_powers(freqs: np.ndarray, psd: np.ndarray, bands: dict) -> dict:
    """Integra potência absoluta e relativa em cada banda de frequência."""
    if len(freqs) < 2 or len(psd) < 2:
        return {}
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    total_mask = (freqs >= 1.0) & (freqs <= 80.0)
    total_power = float(trapz_fn(psd[total_mask], freqs[total_mask])) if np.any(total_mask) else float(trapz_fn(psd, freqs))

    # FIX #4: só zera se for REALMENTE ~zero (segmento silencioso); registra warning.
    if not np.isfinite(total_power) or total_power <= 1e-18:
        print(f"[WARN] total_power ~ 0 em segmento — potências relativas serão NaN.")
        total_power = np.nan


    # para cada banda, integra potência absoluta e calcula potência relativa (fração do total)
    # p_abs = área sob a PSD naquela banda
    # p_rel = p_abs / total_power (ou NaN se total_power ~ 0)
    # potencia relativa é a métrica mais interpretavel biologicamente:
        # ex: "subiu de 30% para 55% em Theta" → a crise redistribuiu a energia temporal, não só amplificou tudo.
        
    abs_powers = {}
    rel_powers = {}
    for b_name, (f_low, f_high) in bands.items():
        mask = (freqs >= f_low) & (freqs <= f_high)
        if np.any(mask) and np.sum(mask) >= 2:
            p_abs = float(trapz_fn(psd[mask], freqs[mask]))
        else:
            p_abs = np.nan
        abs_powers[b_name] = p_abs
        rel_powers[b_name] = (p_abs / total_power) if (np.isfinite(p_abs) and np.isfinite(total_power)) else np.nan

    return {"total_power": total_power, "abs": abs_powers, "rel": rel_powers}


# ==============================================================================
# 2. PARÂMETROS DE DETECÇÃO E FILTRAGEM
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

common_freqs = np.linspace(1.0, 80.0, 400)
summary_rows = []
channel_band_shift = {}

# ==============================================================================
# 3. LOOP POR CANAL: PSD E DESLOCAMENTO DE ENERGIA POR BANDA
# ==============================================================================
for i, label in enumerate(channel_labels):
    # FIX #6: try/except por canal — um canal problemático não derruba a análise
    try:
        sig = data[i]
        print(f"[PROCESSANDO PSD] Canal {label} ({i + 1}/{n_channels})")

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

        if not detected_events:
            print(f"[INFO] Canal {label}: nenhuma crise detectada. Pulando.")
            continue

        clean_non_ictal_mask = valid_mask.copy()
        for ev_start, ev_end in detected_events:
            lo = max(0, ev_start - seizure_margin_samples)
            hi = min(n_samples, ev_end + 1 + seizure_margin_samples)
            clean_non_ictal_mask[lo:hi] = False

        psd_basal_interp = []
        psd_ictal_interp = []
        psd_pos_interp = []

        rel_basal_list = {b: [] for b in FREQ_BANDS}
        rel_ictal_list = {b: [] for b in FREQ_BANDS}
        rel_pos_list = {b: [] for b in FREQ_BANDS}
        abs_basal_list = {b: [] for b in FREQ_BANDS}
        abs_ictal_list = {b: [] for b in FREQ_BANDS}

        for crisis_num, (s_start_idx, s_end_idx) in enumerate(detected_events, start=1):
            ictal_start_idx = s_start_idx
            ictal_end_idx = min(n_samples, s_end_idx + 1)
            crisis_len = ictal_end_idx - ictal_start_idx

            prev_end_idx = detected_events[crisis_num - 2][1] + 1 if crisis_num > 1 else 0
            next_start_idx = detected_events[crisis_num][0] if crisis_num < len(detected_events) else n_samples

            pre_start_idx = max(0, prev_end_idx, ictal_start_idx - crisis_len)
            pre_end_idx = ictal_start_idx
            post_start_idx = ictal_end_idx
            post_end_idx = min(n_samples, next_start_idx, ictal_end_idx + crisis_len)

            seg_pre = sig[pre_start_idx:pre_end_idx]
            seg_ict = sig[ictal_start_idx:ictal_end_idx]
            seg_pos = sig[post_start_idx:post_end_idx]

            cand_indices = np.where(clean_non_ictal_mask[:ictal_start_idx])[0]
            target_len = max(len(seg_pre), 256)
            seg_basal = sig[cand_indices[-target_len:]] if len(cand_indices) >= 64 else seg_pre

            f_b, p_b = estimate_welch_psd(seg_basal, fs)
            f_i, p_i = estimate_welch_psd(seg_ict, fs)
            f_p, p_p = estimate_welch_psd(seg_pos, fs)

            if len(f_b) > 1 and len(f_i) > 1:
                psd_basal_interp.append(np.interp(common_freqs, f_b, p_b))
                psd_ictal_interp.append(np.interp(common_freqs, f_i, p_i))

                bp_b = compute_band_powers(f_b, p_b, FREQ_BANDS)
                bp_i = compute_band_powers(f_i, p_i, FREQ_BANDS)

                for b in FREQ_BANDS:
                    rel_basal_list[b].append(bp_b["rel"][b])
                    rel_ictal_list[b].append(bp_i["rel"][b])
                    abs_basal_list[b].append(bp_b["abs"][b])
                    abs_ictal_list[b].append(bp_i["abs"][b])

            if len(f_p) > 1:
                psd_pos_interp.append(np.interp(common_freqs, f_p, p_p))
                bp_p = compute_band_powers(f_p, p_p, FREQ_BANDS)
                for b in FREQ_BANDS:
                    rel_pos_list[b].append(bp_p["rel"][b])

        if not psd_basal_interp or not psd_ictal_interp:
            print(f"[INFO] Canal {label}: sem segmentos válidos para PSD. Pulando.")
            continue

        mat_b = np.vstack(psd_basal_interp)
        mat_i = np.vstack(psd_ictal_interp)
        med_psd_b = np.median(mat_b, axis=0)
        med_psd_i = np.median(mat_i, axis=0)
        med_psd_p = np.median(np.vstack(psd_pos_interp), axis=0) if psd_pos_interp else None

        # ----------------------------------------------------------------------
        # FIGURA 1: PSD Mediana (Basal vs. Ictal vs. Pós-Ictal)
        # ----------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10.5, 5.4))
        band_colors = ["#e3f2fd", "#ede7f6", "#e8f5e9", "#fff8e1", "#fce4ec"]
        for (b_name, (f0, f1)), b_col in zip(FREQ_BANDS.items(), band_colors):
            ax.axvspan(f0, f1, color=b_col, alpha=0.55, label=b_name)

        ax.semilogy(common_freqs, np.maximum(med_psd_b, 1e-15), color="tab:blue", linewidth=2.2, label="PSD Basal (mediana)")
        ax.semilogy(common_freqs, np.maximum(med_psd_i, 1e-15), color="tab:red", linewidth=2.4, label="PSD Ictal (mediana)")
        if med_psd_p is not None:
            ax.semilogy(common_freqs, np.maximum(med_psd_p, 1e-15), color="tab:green",
                        linewidth=1.8, linestyle="--", label=f"PSD Pós-Ictal (mediana, n={len(psd_pos_interp)})")

        ax.set_xlim(1.0, 80.0)
        ax.set_xlabel("Frequência (Hz)")
        ax.set_ylabel("PSD (potência/Hz, escala log)")
        ax.set_title(f"Densidade Espectral de Potência (PSD) — {label} (n={len(mat_i)} crises)")
        ax.grid(True, which="both", linestyle=":", alpha=0.45)

        handles, labels_leg = ax.get_legend_handles_labels()
        n_bands = len(FREQ_BANDS)
        ax.legend(handles[n_bands:], labels_leg[n_bands:], loc="upper right", fontsize=8.5)

        plt.tight_layout()
        safe_ch = str(label).replace(" ", "_").replace("/", "_")
        save_fig_safe(fig, out_psd_curves / f"psd_{safe_ch}.png", dpi=300)
        plt.close(fig)

        # ----------------------------------------------------------------------
        # FIGURA 2: Deslocamento de Energia por Banda
        # ----------------------------------------------------------------------
        band_names = list(FREQ_BANDS.keys())
        med_rel_b = [np.nanmedian(rel_basal_list[b]) * 100.0 for b in band_names]
        med_rel_i = [np.nanmedian(rel_ictal_list[b]) * 100.0 for b in band_names]
        med_rel_p = [np.nanmedian(rel_pos_list[b]) * 100.0 if rel_pos_list[b] else np.nan for b in band_names]

        gain_bands = []
        for b in band_names:
            vb = np.nanmedian(abs_basal_list[b])
            vi = np.nanmedian(abs_ictal_list[b])
            gain_bands.append((vi / vb) if (np.isfinite(vb) and vb > 0 and np.isfinite(vi)) else np.nan)

        # FIX #2: channel_band_shift AGORA É SALVO no CSV consolidado no final
        channel_band_shift[str(label)] = {
            "rel_basal": med_rel_b,
            "rel_ictal": med_rel_i,
            "rel_pos": med_rel_p,
            "gain_ict_basal": gain_bands,
            "band_names": band_names,
        }

        for b_idx, b_name in enumerate(band_names):
            summary_rows.append({
                "Canal": str(label),
                "Banda": b_name,
                "N_Crises": len(mat_i),
                "Pot_Rel_Basal_pct": med_rel_b[b_idx],
                "Pot_Rel_Ictal_pct": med_rel_i[b_idx],
                "Delta_Rel_pp": med_rel_i[b_idx] - med_rel_b[b_idx],
                "Ganho_Abs_Ictal_vs_Basal": gain_bands[b_idx],
            })

        x = np.arange(len(band_names))
        w = 0.26
        fig, (ax_rel, ax_gain) = plt.subplots(1, 2, figsize=(14.5, 5.2))

        ax_rel.bar(x - w, med_rel_b, width=w, color="tab:blue", alpha=0.82, label="Basal (%)")
        ax_rel.bar(x, med_rel_i, width=w, color="tab:red", alpha=0.85, label="Ictal (%)")
        ax_rel.bar(x + w, med_rel_p, width=w, color="tab:green", alpha=0.75, label="Pós-Ictal (%)")
        ax_rel.set_xticks(x)
        ax_rel.set_xticklabels(band_names, rotation=22, ha="right", fontsize=8.5)
        ax_rel.set_ylabel("Potência Relativa na Banda (% do total)")
        ax_rel.set_title("Distribuição Relativa de Energia por Banda")
        ax_rel.grid(True, axis="y", linestyle=":", alpha=0.55)
        ax_rel.legend(loc="best", fontsize=8.5)

        ax_gain.bar(x, gain_bands, width=0.52, color="tab:purple", alpha=0.82, label="Ganho Absoluto (Ictal / Basal)")
        ax_gain.axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="Sem mudança (1.0x)")
        ax_gain.set_yscale("log")
        ax_gain.set_xticks(x)
        ax_gain.set_xticklabels(band_names, rotation=22, ha="right", fontsize=8.5)
        ax_gain.set_ylabel("Ganho de Potência na Banda (Ictal / Basal) [log]")
        ax_gain.set_title("Amplificação de Energia por Banda na Transição Ictal")
        ax_gain.grid(True, which="both", linestyle=":", alpha=0.5)
        ax_gain.legend(loc="best", fontsize=8.5)

        fig.suptitle(f"Deslocamento Espectral de Energia na Crise — {label}", fontsize=12)
        plt.tight_layout()
        save_fig_safe(fig, out_band_shift / f"deslocamento_bandas_{safe_ch}.png", dpi=300)
        plt.close(fig)

    except Exception as e:
        # FIX #6: log e continua para o próximo canal
        print(f"[ERRO] Canal {label} falhou: {type(e).__name__}: {e}. Pulando para o próximo.")
        continue

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv(out_base / "resumo_potencia_bandas_psd.csv", index=False, encoding="utf-8-sig")

# FIX #2: SALVAR channel_band_shift (antes era computado e descartado)
if channel_band_shift:
    rows_shift = []
    for ch, payload in channel_band_shift.items():
        for b, rb, ri, rp, g in zip(
            payload["band_names"],
            payload["rel_basal"],
            payload["rel_ictal"],
            payload["rel_pos"],
            payload["gain_ict_basal"],
        ):
            rows_shift.append({
                "Canal": ch,
                "Banda": b,
                "Rel_Basal_pct": rb,
                "Rel_Ictal_pct": ri,
                "Rel_Pos_pct": rp,
                "Ganho_Ictal_Basal": g,
            })
    pd.DataFrame(rows_shift).to_csv(
        out_base / "deslocamento_bandas_por_canal.csv", index=False, encoding="utf-8-sig"
    )

# ==============================================================================
# 4. MAPA GERAL DE VARIAÇÃO RELATIVA DE ENERGIA
# ==============================================================================
if not df_summary.empty:
    piv_delta = df_summary.pivot(index="Canal", columns="Banda", values="Delta_Rel_pp")
    piv_delta = piv_delta[[b for b in FREQ_BANDS.keys() if b in piv_delta.columns]]

    max_abs = max(float(np.nanmax(np.abs(piv_delta.values))), 1.0)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.45 * len(piv_delta))))
    im = ax.imshow(piv_delta.values, cmap="RdBu_r", aspect="auto", vmin=-max_abs, vmax=max_abs)

    ax.set_xticks(range(len(piv_delta.columns)))
    ax.set_xticklabels(piv_delta.columns, rotation=22, ha="right", fontsize=9)
    ax.set_yticks(range(len(piv_delta.index)))
    ax.set_yticklabels(piv_delta.index, fontsize=9)

    for r in range(piv_delta.shape[0]):
        for c in range(piv_delta.shape[1]):
            val = piv_delta.values[r, c]
            if np.isfinite(val):
                ax.text(c, r, f"{val:+.1f} pp", ha="center", va="center", fontsize=8, color="black")

    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Variação de Potência Relativa (Ictal − Basal, pontos percentuais)")
    ax.set_title("Deslocamento de Potência Relativa por Banda entre Canais (Ictal vs. Basal)")
    plt.tight_layout()
    save_fig_safe(fig, out_base / "mapa_deslocamento_bandas_todos_canais.png", dpi=300)
    plt.close(fig)

print(f"\n[SUCESSO] Análise espectral (PSD) concluída! Resultados salvos em:\n -> {out_base.resolve()}")