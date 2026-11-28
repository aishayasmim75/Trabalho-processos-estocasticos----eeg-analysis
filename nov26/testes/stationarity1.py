import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss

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

# Função de Estatísticas Móveis
def compute_moving_stats(signal, window_size):
    window = np.ones(window_size) / window_size
    moving_mean = np.convolve(signal, window, mode='same')
    moving_var = np.convolve((signal - moving_mean)**2, window, mode='same')
    return moving_mean, moving_var

window_samples = int(2.0 * fs) # Janela de 2 segundos
consolidated_summary = []

# Definir a janela de tempo do artefato global a ser ignorada (em segundos)
artifact_start = 725.0
artifact_end = 740.0

#  Loop de salvamento automatizado por canal + TESTES FORMAIS (ADF & KPSS)
for i, label in enumerate(channel_labels):
    sig = data[i]
    print(f"\n[PROCESSANDO] Canal: {label} ({i+1}/{n_channels})")
    
    # A) Calcular estatísticas móveis para o sinal inteiro
    r_mean, r_var = compute_moving_stats(sig, window_samples)
    
    # B) Automatização da detecção de crise (Baseado no pico da variância móvel)
    # Procuramos onde a variância ultrapassa 5 vezes o desvio padrão acima da mediana global
    var_median = np.median(r_var)
    var_std = np.std(r_var)
    threshold = var_median + 3.0 * var_std

    # Encontrar índices brutos onde a variância estoura o limiar
    raw_seizure_indices = np.where(r_var > threshold)[0]
    
    # FILTRAGEM: Remover índices que caem na janela de artefato global (725s a 740s)
    artifact_start_sample = int(artifact_start * fs)
    artifact_end_sample = int(artifact_end * fs)
    
    seizure_indices = np.array([
        idx for idx in raw_seizure_indices 
        if not (artifact_start_sample <= idx <= artifact_end_sample)
    ])
    
    detected_seizures = []
    if len(seizure_indices) > 0:
        # Agrupar pontos contínuos em eventos de crise distintos
        split_indices = np.split(seizure_indices, np.where(np.diff(seizure_indices) > fs * 2)[0] + 1)
        for event in split_indices:
            start_time = event[0] / fs
            end_time = event[-1] / fs
            detected_seizures.append((start_time, end_time))
        print(f" -> [ALERTA] {len(detected_seizures)} período(s) de crise real detectado(s).")
    else:
        print(f" -> [INFO] Nenhuma crise real detectada (após filtrar artefato).")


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
    except:
        adf_stat, adf_p = np.nan, np.nan

    try:
        kpss_res = kpss(sig_test, regression='c', nlags='auto')
        kpss_stat, kpss_p = kpss_res[0], kpss_res[1]
    except:
        kpss_stat, kpss_p = np.nan, np.nan

    is_stat_adf = adf_p < 0.05
    is_stat_kpss = kpss_p > 0.05

    # Guardar dados para o relatório consolidado final
    seizure_str = ", ".join([f"{s[0]:.1f}s-{s[1]:.1f}s" for s in detected_seizures]) if detected_seizures else "Nenhuma detectada"
    consolidated_summary.append({
        'Channel': label,
        'ADF_Stationary': is_stat_adf,
        'KPSS_Stationary': is_stat_kpss,
        'Seizure_Times': seizure_str
    })

    # D) Salvar relatório individual em .txt para o canal
    txt_file = output_dir / f"relatorio_{label}.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write(f"RELATORIO DE ESTACIONARIEDADE E DETECCAO - CANAL {label}\n")
        f.write("=" * 50 + "\n")
        f.write(f"Taxa de Amostragem (fs): {fs} Hz\n")
        f.write(f"Filtro de Artefato Aplicado: Ignorado o intervalo [{artifact_start}s - {artifact_end}s]\n")
        f.write(f"Periodos de Crise Detectados: {seizure_str}\n\n")
        f.write("Resultados dos Testes Formais (Trecho Basal 30s):\n")
        f.write(f" - ADF Stat: {adf_stat:.4f} | p-value: {adf_p:.4e} -> Estacionario? {is_stat_adf}\n")
        f.write(f" - KPSS Stat: {kpss_stat:.4f} | p-value: {kpss_p:.4f} -> Estacionario? {is_stat_kpss}\n")

    # E) Geração e Salvamento dos Gráficos
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(time_axis, sig, color='tab:blue', alpha=0.7)
    axes[0].set_ylabel(f"Z-score ({label})")
    axes[0].set_title(f"Analise de Estacionariedade e Dinâmica (Filtrado) - Canal {label}")
    axes[0].grid(True)
    
    for idx, (s_start, s_end) in enumerate(detected_seizures):
        axes[0].axvline(s_start, color='red', linestyle='--', label='Início da Crise' if idx == 0 else "")
        axes[0].axvline(s_end, color='orange', linestyle='--', label='Fim da Crise' if idx == 0 else "")
    if detected_seizures:
        axes[0].legend(loc='upper right')

    axes[1].plot(time_axis, r_mean, color='tab:orange')
    axes[1].set_ylabel("Media Movel (2s)")
    axes[1].grid(True)
    for s_start, s_end in detected_seizures:
        axes[1].axvline(s_start, color='red', linestyle='--')
        axes[1].axvline(s_end, color='orange', linestyle='--')

    axes[2].plot(time_axis, r_var, color='tab:green')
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