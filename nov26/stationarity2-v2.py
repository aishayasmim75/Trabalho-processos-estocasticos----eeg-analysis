import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import levene
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

warnings.filterwarnings("ignore", category=InterpolationWarning)
warnings.filterwarnings("ignore", message=".*InterpolationWarning.*")

# Carregando os dados pré-processados
path = Path(
    r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic")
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

output_dir = path / "relatorios_comparativos_crises"
output_dir.mkdir(parents=True, exist_ok=True)
print(f"[INFO] Relatório único será salvo em: {output_dir.resolve()}")


""" def compute_moving_stats(signal, window_size):
    ""Calcula média e variância móvel usando convolução com janela uniforme.""
    window = np.ones(window_size) / window_size
        # 'janela de ponderação' → array de 1s do tamanho da janela dividido pelo tamanho da janela para normalização
        # vetor de pesos uniformes para a média móvel, com soma total igual a 1
    moving_mean = np.convolve(signal, window, mode="same")
        # Média móvel: convolução do sinal com a janela de ponderação, mantendo o mesmo tamanho do sinal original
        # mode='same' garante que a saída tenha o mesmo tamanho do sinal de entrada, centralizando a janela
    moving_var = np.convolve((signal - moving_mean) ** 2, window, mode="same")
        # Variância móvel: calcula a média dos quadrados das diferenças entre o sinal e a média móvel, usando a mesma janela de ponderação
    return moving_mean, moving_var """
## VERSÃO CORRIGIDA: 
def compute_moving_stats(signal, window_size):
    """Calcula média e variância móvel com janela deslizante real (sem viés de borda).

    Usa pandas.rolling com center=True e min_periods=1 para evitar o artefato
    de zero-padding do np.convolve(mode='same'). A variância é calculada como
    a variância dentro da janela (ddof=0, consistente com a convenção original).
    """
    s = pd.Series(signal)
    moving_mean = s.rolling(window_size, center=True, min_periods=1).mean().to_numpy()
    moving_var = s.rolling(window_size, center=True, min_periods=1).var(ddof=0).to_numpy()
    return moving_mean, moving_var



def classify_joint_mean_stationarity(adf_p, kpss_p, alpha=0.05):
    """Matriz de decisão conjunta para estacionariedade na MÉDIA (ADF + KPSS)."""
    if not (np.isfinite(adf_p) and np.isfinite(kpss_p)):
        return "Amostra insuficiente (NaN)"

    adf_rejects_h0 = adf_p < alpha     # Rejeita raiz unitária (não-estacionariedade)
    kpss_rejects_h0 = kpss_p <= alpha  # Rejeita estacionariedade

    if adf_rejects_h0 and (not kpss_rejects_h0):
        return "Estacionario na media"
    if (not adf_rejects_h0) and kpss_rejects_h0:
        return "Nao-estacionario na media"
    if adf_rejects_h0 and kpss_rejects_h0:
        return "Caso limitrofe / memoria longa"
    return "Amostra insuficiente"


def run_stationarity_tests(segment, baseline_segment=None, is_reference=False):
    """
    Aplica ADF e KPSS (1º momento / média) e Teste de Levene contra o basal
    (2º momento / variância) para avaliar estacionariedade em sentido amplo (WSS).
    """

    # para evitar erros caso o segmento seja muito curto ou constante
    if segment is None or len(segment) < 50 or np.allclose(segment, segment[0]):
        return {
            "var_seg": np.nan,
            "adf_stat": np.nan,
            "adf_p": np.nan,
            "adf_reject_h0": False,
            "kpss_stat": np.nan,
            "kpss_p": np.nan,
            "kpss_reject_h0": False,
            "levene_p": np.nan,
            "var_estavel": False,
            "conclusao_media": "Amostra insuficiente",
            "conclusao_wss": "Indeterminado",
        }

    var_seg = float(np.var(segment))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)

        try:
            adf_stat, adf_p, *_ = adfuller(segment, autolag="AIC")
        except Exception:
            adf_stat, adf_p = np.nan, np.nan

        try:
            kpss_stat, kpss_p, *_ = kpss(segment, regression="c", nlags="auto")
        except Exception:
            kpss_stat, kpss_p = np.nan, np.nan

    adf_reject_h0 = bool(np.isfinite(adf_p) and (adf_p < 0.05))
    kpss_reject_h0 = bool(np.isfinite(kpss_p) and (kpss_p <= 0.05))
    conclusao_media = classify_joint_mean_stationarity(adf_p, kpss_p, alpha=0.05)

    ## Análise da Variância (2º momento) usando Teste de Levene contra o segmento basal (Pre-Ictal)
    # TESTE DE LEVENE (H0: variâncias iguais ao basal Pre-Ictal)

        # Caso seja o segmento de referência (Pre-Ictal), não há segundo grupo para Levene
    if is_reference:
        #se o segmento atual for o primeiro (Pre-Ictal), não há baseline para comparar
        # (pois inicialmente o Pre-Ictal é o baseline), então não podemos avaliar a variância relativa
        levene_p = np.nan
        var_estavel = True
    elif baseline_segment is not None and len(baseline_segment) >= 50:
        try:
            # passa a função levene do scipy.stats para comparar a dispersão do baseline_segment 
            # com o segmento atual, usando a mediana como centro (Teste de Brown-Forsythe)
            _, levene_p = levene(baseline_segment, segment, center="median")
            # _ = estatística L, descartada
            # levene_p = p-valor do teste de Levene 
            ## se p > 0.05, não rejeitamos H0 → variâncias iguais → estacionário na variância
            var_estavel = bool(np.isfinite(levene_p) and (levene_p > 0.05))
        except Exception:
            levene_p = np.nan
            var_estavel = False # o segmento não é considerado estacionário na variância 
                                #se o teste falhar
    else:
        levene_p = np.nan
        var_estavel = False

# Conclusão integrada WSS (Média estável + Variância estável)
    if is_reference:
        if conclusao_media == "Estacionario na media":
            conclusao_wss = "WSS Estacionario (Ref)"
        else:
            conclusao_wss = f"{conclusao_media} (Ref)"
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
        "adf_reject_h0": adf_reject_h0,
        "kpss_stat": kpss_stat,
        "kpss_p": kpss_p,
        "kpss_reject_h0": kpss_reject_h0,
        "levene_p": levene_p,
        "var_estavel": var_estavel,
        "conclusao_media": conclusao_media,
        "conclusao_wss": conclusao_wss,
    }


def fmt_num(val, decimals, ref_label=None):
    if ref_label is not None:
        return ref_label
    if not np.isfinite(val):
        return "NaN"
    return f"{val:.{decimals}f}"

# Parâmetros de análise e janelamento
window_samples = int(2.0 * fs)
min_gap_samples = int(5.0 * fs)       # Une oscilações próximas da mesma crise (< 5s)
min_seizure_samples = int(1.0 * fs)   # Ignora micro-eventos < 1.0s
seizure_margin_samples = int(1.0 * fs)  # Margem de segurança ao redor das crises para a máscara limpa

# Janela de artefato global a ser excluída ANTES do cálculo de estatísticas
artifact_start = 725.0
artifact_end = 740.0
artifact_start_sample = int(artifact_start * fs)
artifact_end_sample = int(artifact_end * fs)

valid_mask = np.ones(n_samples, dtype=bool)
valid_mask[artifact_start_sample : artifact_end_sample + 1] = False

all_channels_blocks = []

# Execução comparativa por canal e por crise
for i, label in enumerate(channel_labels):
    sig = data[i]
    print(f"[PROCESSANDO] Canal {label} ({i+1}/{n_channels})")

    # cálculo das métricas de cada canal:
        # variância móvel
        # estima um limiar robusto baseado na mediana e 
        # no desvio absoluto mediano (MAD) para detectar eventos de alta variância
    _, r_var = compute_moving_stats(sig, window_samples)

    # Cálculo robusto do limiar EXCLUINDO o artefato de 725s-740s
    clean_var = r_var[valid_mask] #seleciona apenas os valores de variância móvel 
                                  #fora da janela do artefato global
    var_median = np.median(clean_var)

    # Estimador robusto de desvio padrão baseado no MAD (1.4826 * MAD)
    # MAD = Median Absolute Deviation → resistente a valores extremos
     # x 1.4826 para estimar o desvio padrão de uma distribuição normal
    mad_std = 1.4826 * np.median(np.abs(clean_var - var_median))

    # Fallback caso mad_std seja muito próximo de zero
    ref_std = mad_std if mad_std > 1e-6 else np.std(clean_var)

    # Limiar ajustado sem contaminação do artefato (5 desvios robustos acima da mediana basal)
    threshold = var_median + 5.0 * ref_std

    # Busca apenas nos ÍNDICES fora do intervalo do artefato
    seizure_indices = np.where((r_var > threshold) & valid_mask)[0] 

    detected_events = []
    if len(seizure_indices) > 0:
        splits = np.where(np.diff(seizure_indices) > min_gap_samples)[0] + 1
        # calcula a distância (em amostras) entre índices consecutivos detectados

        for event in np.split(seizure_indices, splits):
            start_idx = int(event[0])
            end_idx = int(event[-1])
            if (end_idx - start_idx) >= min_seizure_samples:
                detected_events.append((start_idx, end_idx))

    # Máscara livre de crises (e livre do artefato global) para compor o basal de referência
    # (para evitar a sobreposição de janelas de crises próximas, o que pode
    #  contaminar o 'segmento basal' da crise seguinte)
    clean_non_ictal_mask = valid_mask.copy()

    for ev_start, ev_end in detected_events:
        lo = max(0, ev_start - seizure_margin_samples) #limite inferior da exclusão
        # max(0, ...) garante que não haja índice negativo
        hi = min(n_samples, ev_end + 1 + seizure_margin_samples) #limite superior da exclusão
        # min(n_samples, ...) garante que não haja índice acima do tamanho do sinal
        clean_non_ictal_mask[lo:hi] = False
            # sinaliza que essas amostras pertencem a uma crise ou à sua borda 
            # e, portanto, não devem compor o segmento basal limpo

    channel_rows = []

    # segmentação dos períodos de interesse (Pre-Ictal, Ictal, Pos-Ictal e Transição) para cada crise detectada
    ## para cada crise:
    for crisis_num, (s_start_idx, s_end_idx) in enumerate(detected_events, start=1):
        ictal_start_idx = s_start_idx
        ictal_end_idx = min(n_samples, s_end_idx + 1)
        crisis_len_samples = ictal_end_idx - ictal_start_idx

        # Limites impostos pelas crises adjacentes para evitar invasão de janelas
        prev_end_idx = detected_events[crisis_num - 2][1] + 1 if crisis_num > 1 else 0
            #pega o indice final da crise anterior (se houver) para limitar a janela Pre-Ictal
            # se for a primeira crise, não há crise anterior, então o limite inferior é 0
        next_start_idx = detected_events[crisis_num][0] if crisis_num < len(detected_events) else n_samples
            # pega o indice inicial da próxima crise (se houver) para limitar a janela Pos-Ictal
            # se for a última crise, não há próxima crise, então o limite superior é o tamanho total do sinal (n_samples)


        # Truncamento de Pre-Ictal e Pos-Ictal pelos eventos vizinhos
        pre_start_idx = max(0, prev_end_idx, ictal_start_idx - crisis_len_samples)
        pre_end_idx = ictal_start_idx
            # mantém a duração do Pre-Ictal igual à duração da crise, mas não ultrapassando o 
            # final da crise anterior

        post_start_idx = ictal_end_idx
        post_end_idx = min(n_samples, next_start_idx, ictal_end_idx + crisis_len_samples)
            # mantém a duração do Pos-Ictal igual à duração da crise, mas não ultrapassando o
            # início da próxima crise

        seg_pre = sig[pre_start_idx:pre_end_idx]
        seg_ictal = sig[ictal_start_idx:ictal_end_idx]
        seg_post = sig[post_start_idx:post_end_idx]
        seg_trans = sig[pre_start_idx:ictal_end_idx]

        # Segmento basal limpo (fora de crises e artefatos) para comparação de variância no Levene
        target_len = max(len(seg_pre), 50)
            # evita que o segmento basal seja muito curto após o truncamento,
            #  garantindo pelo menos 50 amostras
        cand_indices = np.where(clean_non_ictal_mask[:ictal_start_idx])[0]
        if len(cand_indices) >= 50:
            clean_baseline_seg = sig[cand_indices[-target_len:]]
                # prioriza o histórico limpo mais próximo do início da crise, 
                # pulando trechos contaminados por crises anteriores ou pelo artefato.
        else:
            clean_baseline_seg = seg_pre

        periods = [
            ("Pre-Ictal", seg_pre, pre_start_idx / fs, pre_end_idx / fs, None, True),
            ("Ictal", seg_ictal, ictal_start_idx / fs, ictal_end_idx / fs, clean_baseline_seg, False),
            ("Pos-Ictal", seg_post, post_start_idx / fs, post_end_idx / fs, clean_baseline_seg, False),
            ("Transicao(Pre+Ictal)", seg_trans, pre_start_idx / fs, ictal_end_idx / fs, clean_baseline_seg, False),
        ]

        for period_name, seg, t0, t1, ref_base, is_ref in periods:
            res = run_stationarity_tests(seg, baseline_segment=ref_base, is_reference=is_ref)
            channel_rows.append({
                "Crise": f"Crise_{crisis_num:02d}",
                "Periodo": period_name,
                "Inicio_s": f"{t0:.2f}",
                "Fim_s": f"{t1:.2f}",
                "Duracao_s": f"{max(0.0, t1 - t0):.2f}",
                "Variancia": fmt_num(res["var_seg"], 3),
                "ADF_Stat": fmt_num(res["adf_stat"], 2),
                "ADF_p": fmt_num(res["adf_p"], 2),
                "KPSS_Stat": fmt_num(res["kpss_stat"], 3),
                "KPSS_p": fmt_num(res["kpss_p"], 3),
                "Levene_p": fmt_num(res["levene_p"], 3, ref_label="Ref" if is_ref else None),
                "Conclusao_Media": res["conclusao_media"],
                "Conclusao_WSS": res["conclusao_wss"],
            })

    header = (
        f"\nCANAL: {label} | Total de crises analisadas: {len(detected_events)}\n"
        + "-" * 145
        + "\n"
    )
    if len(channel_rows) > 0:
        df_ch = pd.DataFrame(channel_rows)
        body = df_ch.to_string(index=False) + "\n"
    else:
        body = "Nenhuma crise detectada fora do intervalo de artefato (duracao >= 1.0s).\n"

    all_channels_blocks.append(header + body)

# salva tudo em um único arquivo .txt consolidado
unified_txt_file = output_dir / "comparativo_crises_geral.txt"
with open(unified_txt_file, "w", encoding="utf-8") as f:
    f.write("RELATORIO CONSOLIDADO COMPARATIVO DE ESTACIONARIEDADE WSS (1o E 2o MOMENTOS)\n")
    f.write(f"Taxa de amostragem (fs): {fs} Hz | Janelas Pre/Pos ajustadas a duracao de cada crise\n")
    f.write(f"Artefato excluido antes do calculo de limiar: [{artifact_start:.1f}s - {artifact_end:.1f}s] | Duracao minima: 1.0s\n")
    f.write("=" * 145 + "\n")

    for block in all_channels_blocks:
        f.write(block)

    f.write("\n" + "=" * 145 + "\n")
    f.write("LEGENDA E MATRIZ DE DECISAO CONJUNTA (alpha = 0.05):\n")
    f.write("1) Estacionariedade na Media (ADF + KPSS):\n")
    f.write("   - Estacionario na media         : ADF p < 0.05 E KPSS p > 0.05\n")
    f.write("   - Nao-estacionario na media     : ADF p >= 0.05 E KPSS p <= 0.05\n")
    f.write("   - Caso limitrofe / memoria longa: ADF p < 0.05 E KPSS p <= 0.05\n")
    f.write("   - Amostra insuficiente          : ADF p >= 0.05 E KPSS p > 0.05\n")
    f.write("2) Estacionariedade na Variancia (Levene vs Pre-Ictal) e WSS Completo:\n")
    f.write("   - WSS Estacionario (Ref)        : Segmento basal Pre-Ictal de referencia (Levene = Ref)\n")
    f.write("   - WSS Estacionario              : Media estacionaria E Variancia igual ao Pre-Ictal (Levene p > 0.05)\n")
    f.write("   - Quebra WSS (Variancia)        : Media estacionaria (zero), mas Variancia diferente do basal (Levene p <= 0.05)\n")
    f.write("   - Nao-Estacionario WSS          : Falha na estacionariedade da media (ou amostra insuficiente)\n")

print(f"\n[SUCESSO] Relatório único salvo em: {unified_txt_file.resolve()}")