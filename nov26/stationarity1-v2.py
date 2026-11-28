import warnings
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.stats import levene
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

warnings.filterwarnings("ignore", category=InterpolationWarning)
warnings.filterwarnings("ignore", message=".*InterpolationWarning.*")

# 1. Carregar os dados pré-processados
path = Path(r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic")
file_input = path / "preprocessed_allch_data.npz"
print("[INFO] Carregando dados pré-processados de:", file_input)

with np.load(file_input, allow_pickle=True) as loaded:
    data = loaded['data']                      
    timestamps = loaded['timestamps']
    fs = float(loaded['fs'])
    channel_labels = loaded['channel_labels']
    channel_indices = loaded['channel_indices']

if data.shape[0] > data.shape[1]:
    data = data.T  # Transpõe se o eixo de canais for o segundo

n_channels, n_samples = data.shape  #(1 linha por canal e uma coluna por ponto temporal)
time_axis = (np.arange(n_samples) / fs)

# Criar pasta dedicada para salvar os resultados desta análise
output_dir = path / "resultados_analise_estacionariedade-1"
output_dir.mkdir(parents=True, exist_ok=True)
print(f"[INFO] Resultados serão salvos em: {output_dir.resolve()}")

""" # Função de Estatísticas Móveis
def compute_moving_stats(signal, window_size):
    window = np.ones(window_size) / window_size
    moving_mean = np.convolve(signal, window, mode='same')
    moving_var = np.convolve((signal - moving_mean)**2, window, mode='same') # CORRIGIR -> PODE CRIAR VIÉS DE BORDA COM ESSE MODE
    return moving_mean, moving_var """

## CORRIGIDO:
# Função de Estatísticas Móveis (corrigida — janela deslizante real, sem viés de borda)
def compute_moving_stats(signal, window_size):
    s = pd.Series(signal)
    moving_mean = s.rolling(window_size, center=True, min_periods=1).mean().to_numpy()
    moving_var = s.rolling(window_size, center=True, min_periods=1).var(ddof=0).to_numpy()
    return moving_mean, moving_var

# Matriz de decisão conjunta para estacionariedade na MÉDIA (ADF + KPSS)
def classify_joint_mean_stationarity(adf_p, kpss_p, alpha=0.05):
    if not (np.isfinite(adf_p) and np.isfinite(kpss_p)):
        return "Amostra insuficiente (NaN)"
    adf_rejects_h0 = adf_p < alpha
    kpss_rejects_h0 = kpss_p <= alpha
    if adf_rejects_h0 and (not kpss_rejects_h0):
        return "Estacionario na media"
    if (not adf_rejects_h0) and kpss_rejects_h0:
        return "Nao-estacionario na media"
    if adf_rejects_h0 and kpss_rejects_h0:
        return "Caso limitrofe / memoria longa"
    return "Amostra insuficiente"

# Avaliação conjunta de estacionariedade (ADF + KPSS na média e Levene na variância)
def run_stationarity_tests(segment, baseline_segment=None, is_reference=False):
    if segment is None or len(segment) < 50 or np.allclose(segment, segment[0]):
        return {
            "var_seg": np.nan,
            "adf_stat": np.nan,
            "adf_p": np.nan,
            "kpss_stat": np.nan,
            "kpss_p": np.nan,
            "levene_p": np.nan,
            "conclusao_media": "Amostra insuficiente",
            "conclusao_wss": "Indeterminado",
        }

    var_seg = float(np.var(segment))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            adf_stat, adf_p, *_ = adfuller(segment, autolag='AIC')
        except Exception:
            adf_stat, adf_p = np.nan, np.nan
        try:
            kpss_stat, kpss_p, *_ = kpss(segment, regression='c', nlags='auto')
        except Exception:
            kpss_stat, kpss_p = np.nan, np.nan

    conclusao_media = classify_joint_mean_stationarity(adf_p, kpss_p, alpha=0.05)

    # Teste de Levene (2º momento / variância) contra referência limpa
    if is_reference:
        levene_p = np.nan
        var_estavel = True
    elif baseline_segment is not None and len(baseline_segment) >= 50:
        try:
            _, levene_p = levene(baseline_segment, segment, center="median")
            var_estavel = bool(np.isfinite(levene_p) and (levene_p > 0.05))
        except Exception:
            levene_p = np.nan
            var_estavel = False
    else:
        levene_p = np.nan
        var_estavel = False

    if is_reference:
        conclusao_wss = "WSS Estacionario (Ref)" if conclusao_media == "Estacionario na media" else f"{conclusao_media} (Ref)"
    elif conclusao_media == "Estacionario na media" and var_estavel:
        conclusao_wss = "WSS Estacionario"
    elif conclusao_media == "Estacionario na media" and not var_estavel:
        conclusao_wss = "Quebra WSS (Variancia)"
    else:
        conclusao_wss = "Nao-Estacionario WSS"

    return {
        "var_seg": var_seg,
        "adf_stat": adf_stat,
        "adf_p": adf_p,
        "kpss_stat": kpss_stat,
        "kpss_p": kpss_p,
        "levene_p": levene_p,
        "conclusao_media": conclusao_media,
        "conclusao_wss": conclusao_wss,
    }

window_samples = int(2.0 * fs) # Janela de 2 segundos
min_gap_samples = int(5.0 * fs)
min_seizure_samples = int(1.0 * fs)
seizure_margin_samples = int(1.0 * fs)
consolidated_summary = []

# Definir a janela de tempo do artefato global a ser ignorada (em segundos)
artifact_start = 725.0
artifact_end = 740.0
artifact_start_sample = int(artifact_start * fs)
artifact_end_sample = int(artifact_end * fs)

# Máscara global válida criada ANTES do cálculo das métricas de cada canal
valid_mask = np.ones(n_samples, dtype=bool)
valid_mask[artifact_start_sample : artifact_end_sample + 1] = False

#  Loop de salvamento automatizado por canal + TESTES FORMAIS (ADF, KPSS & LEVENE)
for i, label in enumerate(channel_labels):
    sig = data[i]
    print(f"\n[PROCESSANDO] Canal: {label} ({i+1}/{n_channels})")

    # A) Calcular estatísticas móveis para o sinal inteiro
    r_mean, r_var = compute_moving_stats(sig, window_samples)

    # B) Detecção de crise usando variância móvel filtrada por artefato e limiar robusto (MAD)
    clean_var = r_var[valid_mask]
    var_median = np.median(clean_var)
    mad_std = 1.4826 * np.median(np.abs(clean_var - var_median))
    ref_std = mad_std if mad_std > 1e-6 else np.std(clean_var)
    threshold = var_median + 5.0 * ref_std

    # Encontrar índices válidos onde a variância ultrapassa o limiar robusto
    seizure_indices = np.where((r_var > threshold) & valid_mask)[0]

    detected_events = []
    detected_seizures = []
    if len(seizure_indices) > 0:
        # Agrupar pontos contínuos em eventos de crise distintos
        split_indices = np.split(seizure_indices, np.where(np.diff(seizure_indices) > min_gap_samples)[0] + 1)
        for event in split_indices:
            start_idx = int(event[0])
            end_idx = int(event[-1])
            if (end_idx - start_idx) >= min_seizure_samples:
                detected_events.append((start_idx, end_idx))
                detected_seizures.append((start_idx / fs, end_idx / fs))
        print(f" -> [ALERTA] {len(detected_seizures)} período(s) de crise real detectado(s).")
    else:
        print(f" -> [INFO] Nenhuma crise real detectada (após filtrar artefato).")

    # Máscara livre de crises (e livre do artefato global) para compor o basal de referência
    clean_non_ictal_mask = valid_mask.copy()
    for ev_start, ev_end in detected_events:
        lo = max(0, ev_start - seizure_margin_samples)
        hi = min(n_samples, ev_end + 1 + seizure_margin_samples)
        clean_non_ictal_mask[lo:hi] = False

    # C) Testes Formais (ADF & KPSS) em um trecho BASAL de 30s
    max_test_samples = int(30 * fs)
    sig_test = sig[:max_test_samples] if len(sig) > max_test_samples else sig

## TESTES FORMAIS -----------------------------------------------------------------------------
    # relembrando => p_valor = prob de se observar resultados tão extremos quanto os 
    #                   observados, assumindo que a hipótese nula é verdadeira
    ## p_valr <= alpha (0.05) → rejeitar H0 

##### ADF : h_0 = A série temporal possui raiz unitária (não estacionária)
    # adf_stat = adfuller(sig_test, autolag='AIC')[0]
        #  Quanto mais negativo for esse valor (ex:-20), mais forte é a 
        #  evidência contra a hipótese de que o sinal possui raiz unitária (não-estacionário)
    
    #adf_p = adfuller(sig_test, autolag='AIC')[1] = P-VALOR


#### KPSS: H0 = A série temporal é estacionária

##---------------------------------------------------------------------------------------------
    try:
        adf_res = adfuller(sig_test, autolag='AIC')
        adf_stat, adf_p = adf_res[0], adf_res[1]
    except Exception:
        adf_stat, adf_p = np.nan, np.nan

    try:
        kpss_res = kpss(sig_test, regression='c', nlags='auto')
        kpss_stat, kpss_p = kpss_res[0], kpss_res[1]
    except Exception:
        kpss_stat, kpss_p = np.nan, np.nan

    is_stat_adf = bool(np.isfinite(adf_p) and (adf_p < 0.05))
    is_stat_kpss = bool(np.isfinite(kpss_p) and (kpss_p > 0.05))

    # Análise por crise com truncamento por crises vizinhas e referência livre de crises (Levene)
    crisis_records = []
    for crisis_num, (s_start_idx, s_end_idx) in enumerate(detected_events, start=1):
        ictal_start_idx = s_start_idx
        ictal_end_idx = min(n_samples, s_end_idx + 1)
        crisis_len_samples = ictal_end_idx - ictal_start_idx

        prev_end_idx = detected_events[crisis_num - 2][1] + 1 if crisis_num > 1 else 0
        next_start_idx = detected_events[crisis_num][0] if crisis_num < len(detected_events) else n_samples

        pre_start_idx = max(0, prev_end_idx, ictal_start_idx - crisis_len_samples)
        pre_end_idx = ictal_start_idx

        post_start_idx = ictal_end_idx
        post_end_idx = min(n_samples, next_start_idx, ictal_end_idx + crisis_len_samples)

        seg_pre = sig[pre_start_idx:pre_end_idx]
        seg_ictal = sig[ictal_start_idx:ictal_end_idx]
        seg_post = sig[post_start_idx:post_end_idx]
        seg_trans = sig[pre_start_idx:ictal_end_idx]

        target_len = max(len(seg_pre), 50)
        cand_indices = np.where(clean_non_ictal_mask[:ictal_start_idx])[0]
        clean_baseline_seg = sig[cand_indices[-target_len:]] if len(cand_indices) >= 50 else seg_pre

        for period_name, seg, t0, t1, ref_base, is_ref in [
            ("Pre-Ictal", seg_pre, pre_start_idx / fs, pre_end_idx / fs, None, True),
            ("Ictal", seg_ictal, ictal_start_idx / fs, ictal_end_idx / fs, clean_baseline_seg, False),
            ("Pos-Ictal", seg_post, post_start_idx / fs, post_end_idx / fs, clean_baseline_seg, False),
            ("Transicao(Pre+Ictal)", seg_trans, pre_start_idx / fs, ictal_end_idx / fs, clean_baseline_seg, False),
        ]:
            res = run_stationarity_tests(seg, baseline_segment=ref_base, is_reference=is_ref)
            crisis_records.append({
                "Crise": f"Crise_{crisis_num:02d}",
                "Periodo": period_name,
                "Inicio_s": f"{t0:.2f}",
                "Fim_s": f"{t1:.2f}",
                "Var": f"{res['var_seg']:.3f}" if np.isfinite(res["var_seg"]) else "NaN",
                "ADF_p": f"{res['adf_p']:.3f}" if np.isfinite(res["adf_p"]) else "NaN",
                "KPSS_p": f"{res['kpss_p']:.3f}" if np.isfinite(res["kpss_p"]) else "NaN",
                "Levene_p": "Ref" if is_ref else (f"{res['levene_p']:.3f}" if np.isfinite(res["levene_p"]) else "NaN"),
                "WSS": res["conclusao_wss"],
            })

    # Guardar dados para o relatório consolidado final
    seizure_str = ", ".join([f"{s[0]:.1f}s-{s[1]:.1f}s" for s in detected_seizures]) if detected_seizures else "Nenhuma detectada"
    consolidated_summary.append({
        'Channel': label,
        'N_Seizures': len(detected_seizures),
        'ADF_Stationary_30s': is_stat_adf,
        'KPSS_Stationary_30s': is_stat_kpss,
        'Seizure_Times': seizure_str
    })

    # D) Salvar relatório individual em .txt para o canal
    txt_file = output_dir / f"relatorio_{label}.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write(f"RELATORIO DE ESTACIONARIEDADE E DETECCAO - CANAL {label}\n")
        f.write("=" * 50 + "\n")
        f.write(f"Taxa de Amostragem (fs): {fs} Hz\n")
        f.write(f"Filtro de Artefato Aplicado: Ignorado o intervalo [{artifact_start}s - {artifact_end}s]\n")
        f.write(f"Limiar Robusto (MAD): {threshold:.4f}\n")
        f.write(f"Periodos de Crise Detectados: {seizure_str}\n\n")
        f.write("Resultados dos Testes Formais (Trecho Basal 30s):\n")
        f.write(f" - ADF Stat: {adf_stat:.4f} | p-value: {adf_p:.4e} -> Estacionario? {is_stat_adf}\n")
        f.write(f" - KPSS Stat: {kpss_stat:.4f} | p-value: {kpss_p:.4f} -> Estacionario? {is_stat_kpss}\n\n")
        if crisis_records:
            f.write("Analise por Crise (Janelas truncadas + Levene vs basal limpo):\n")
            f.write(pd.DataFrame(crisis_records).to_string(index=False) + "\n")

    # E) Geração e Salvamento dos Gráficos (focados no sinal e no limiar fora do artefato)
    clean_sig = sig[valid_mask]
    clean_mean = r_mean[valid_mask]
    sig_low, sig_high = np.percentile(clean_sig, [0.5, 99.5])
    sig_pad = 0.15 * max(sig_high - sig_low, 1e-6)

    mean_low, mean_high = np.percentile(clean_mean, [0.5, 99.5])
    mean_pad = 0.20 * max(mean_high - mean_low, 1e-6)

    var_high = max(float(np.percentile(clean_var, 99.0)), float(threshold) * 1.4)
    var_low = min(0.0, float(np.min(clean_var)))

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(time_axis, sig, color='tab:blue', alpha=0.7)
    axes[0].set_ylim(sig_low - sig_pad, sig_high + sig_pad)
    axes[0].set_ylabel(f"Z-score ({label})")
    axes[0].set_title(f"Analise de Estacionariedade e Dinâmica (Filtrado) - Canal {label}")
    axes[0].grid(True)
    
    for idx, (s_start, s_end) in enumerate(detected_seizures):
        axes[0].axvline(s_start, color='red', linestyle='--', label='Início da Crise' if idx == 0 else "")
        axes[0].axvline(s_end, color='orange', linestyle='--', label='Fim da Crise' if idx == 0 else "")
    if detected_seizures:
        axes[0].legend(loc='upper right')

    axes[1].plot(time_axis, r_mean, color='tab:orange')
    axes[1].set_ylim(mean_low - mean_pad, mean_high + mean_pad)
    axes[1].set_ylabel("Media Movel (2s)")
    axes[1].grid(True)
    for s_start, s_end in detected_seizures:
        axes[1].axvline(s_start, color='red', linestyle='--')
        axes[1].axvline(s_end, color='orange', linestyle='--')

    axes[2].plot(time_axis, r_var, color='tab:green')
    axes[2].axhline(threshold, color='purple', linestyle=':', label='Limiar MAD (5x)')
    axes[2].set_ylim(var_low, var_high)
    axes[2].set_ylabel("Variancia Movel (2s)")
    axes[2].set_xlabel("Tempo (s)")
    axes[2].grid(True)
    # Marcar visualmente a faixa do artefato em cinza no gráfico para ficar claro que foi isolada
    axes[2].axvspan(artifact_start, artifact_end, color='gray', alpha=0.3, label='Artefato Global (Excluído)')
    axes[2].legend(loc='upper right')
    
    for s_start, s_end in detected_seizures:
        axes[2].axvline(s_start, color='red', linestyle='--')
        axes[2].axvline(s_end, color='orange', linestyle='--')

    plt.tight_layout()
    fig_file = output_dir / f"grafico_estacionariedade_{label}.png"
    plt.savefig(fig_file, dpi=300)
    plt.close(fig)

# 3. Salvar o Relatório Consolidado Final com todos os canais
df_consolidated = pd.DataFrame(consolidated_summary)
final_txt_file = output_dir / "relatorio_geral_consolidado.txt"
with open(final_txt_file, 'w', encoding='utf-8') as f:
    f.write("RELATORIO CONSOLIDADO DE ESTACIONARIEDADE E CRISE - TODOS OS CANAIS\n")
    f.write("=" * 70 + "\n\n")
    f.write(df_consolidated.to_string(index=False))
    f.write("\n\n" + "=" * 70 + "\n")

print(f"\n[SUCESSO] Processamento concluído! Relatório geral e arquivos salvos em:\n -> {output_dir.resolve()}")