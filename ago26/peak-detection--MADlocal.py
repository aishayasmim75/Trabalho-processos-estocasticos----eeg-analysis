import numpy as np
import scipy.signal as signal
from pathlib import Path
from datetime import datetime
def find_spikes_sliding_window(
    data, 
    fs, 
    window_sec=2.0, 
    overlap_ratio=0.5, 
    threshold_k=5.0, 
    min_distance_ms=50
):
    """
    Detecta picos canal a canal usando janelas deslizantes e MAD (Median Absolute Deviation) adaptativo.
    
    Parâmetros:
    - data: matriz 2D no formato (n_canais, n_amostras)
    - fs: frequência de amostragem em Hz
    - window_sec: duração da janela deslizante em segundos
    - overlap_ratio: fração de sobreposição entre janelas consecutivas (0.0 a 1.0)
    - threshold_k: multiplicador do desvio padrão robusto (k * sigma_MAD)
    - min_distance_ms: distância mínima refratária entre dois picos sucessivos (ms)
    
    Retorna:
    - spike_indices_per_channel: lista de arrays com os índices das amostras dos picos por canal
    - spike_times_per_channel: lista de arrays com os instantes (em segundos) dos picos por canal
    """
    n_channels, n_samples = data.shape
    window_samples = int(window_sec * fs) #conversão de janelas de tempo para janelas de amostras
    step_samples = int(window_samples * (1.0 - overlap_ratio))
    min_dist_samples = int((min_distance_ms / 1000.0) * fs)
    
    spike_indices_per_channel = []
    spike_times_per_channel = []
    
    for ch in range(n_channels):
        x = data[ch]
        detected_indices = set() #Cria um conjunto vazio para acumular os índices globais dos picos 
                                    # encontrados, evitando duplicatas com o mesmo índice.
        
        # Deslocamento da janela deslizante ao longo de todo o registro
        for start_idx in range(0, n_samples - window_samples + 1, step_samples):
            end_idx = start_idx + window_samples
            win_data = x[start_idx:end_idx]
            
            # Pula trechos que foram completamente zerados por artefatos
            if np.all(win_data == 0.0):
                continue
            
            # Estimativa robusta do ruído local (MAD) desconsiderando zeros
            valid_pts = win_data[win_data != 0.0] #extrai apenas pontos não nulos para o cálculo do MAD
            if len(valid_pts) < 10: #se houverem menos de 10 pontos válidos, não é possível calcular uma estatística confiável
                continue

            ## MAD (Median Absolute Deviation): 
            median_val = np.median(valid_pts)
            mad = np.median(np.abs(valid_pts - median_val))
            sigma_local = mad / 0.6745 if mad > 0 else np.std(valid_pts)
             # Para uma distribuição normal perfeita, o desvio absoluto mediano (MAD) equivale exatamente a 0.6745 vezes o desvio padrão.
             #  para estimar o desvio padrão a partir do MAD, dividimos o MAD por 0.6745.
            
            if sigma_local == 0:
                continue
                
            threshold_local = median_val + (threshold_k * sigma_local)
            
            # Detecção de máximos locais na janela que superam o limiar local
            peaks, _ = signal.find_peaks(
                win_data, 
                height=threshold_local, 
                distance=min_dist_samples
            )
            
            # Converte os índices da janela para o índice global do arquivo
            for p in peaks:
                detected_indices.add(start_idx + p)
                
        # Ordena (cronologicamente) e aplica a distância mínima refratária global
        sorted_indices = np.array(sorted(detected_indices), dtype=int)
        
        if len(sorted_indices) > 1:
            # Filtro refratário para evitar duplicação por sobreposição de janelas
                #  Como usamos 50% de sobreposição, um pico pode ser detectado no final da Janela 1 e no início da Janela 2. 
                #  Se a distância temporal entre dois picos for menor que 50ms, compara-se a amplitude real de ambos no sinal x,
                #  descarta-se o menor, preservando o ápice verdadeiro do disparo
            keep_mask = np.ones(len(sorted_indices), dtype=bool)
             # keep_mask = "lista de controle"
                # todos os picos começam como "mantidos" (True). Se um pico for considerado redundante, 
                # # seu índice correspondente em keep_mask será definido como False e dps filtrado com sorted_indices[keep_mask]
            for i in range(1, len(sorted_indices)):
                if sorted_indices[i] - sorted_indices[i - 1] < min_dist_samples:
                    # Mantém o pico de maior amplitude
                    if x[sorted_indices[i]] <= x[sorted_indices[i - 1]]:
                        keep_mask[i] = False
                    else:
                        keep_mask[i - 1] = False
            sorted_indices = sorted_indices[keep_mask]
            
        spike_indices_per_channel.append(sorted_indices)
        spike_times_per_channel.append(sorted_indices / fs)
        
    return spike_indices_per_channel, spike_times_per_channel

# ==============================================================================
# EXECUÇÃO PARA OS 16 CANAIS
# ==============================================================================
# Caminho do arquivo gerado no código 'pre-processing-allch.py' (arquivo .npz)
path = Path(r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic")
file_input = path / "preprocessed_allch_data.npz"

# Carregamento dos dados e metadados
loaded = np.load(file_input, allow_pickle=True)

data_zscore_16 = loaded['data']               # Shape: (16, amostras)
timestamps_downsampled = loaded['timestamps'] # Shape: (amostras,)
fs_analise = float(loaded['fs'])             # 1000.0 Hz
channel_labels_16 = list(loaded['channel_labels'])
channel_indices = list(loaded['channel_indices'])

print(f"Dados carregados: {data_zscore_16.shape} a {fs_analise} Hz")



n_canais_para_analise = data_zscore_16.shape[0]

# Definição dos parâmetros utilizados na detecção
param_win = 2.0        # window_sec
param_overlap = 0.5    # overlap_ratio
param_k = 5.0          # threshold_k
param_dist = 50        # min_distance_ms



picos_indices, picos_tempos = find_spikes_sliding_window(
    data=data_zscore_16, 
    fs=fs_analise, 
    window_sec=param_win,         # Janela de 2 segundos
    overlap_ratio=param_overlap,      # 50% de sobreposição
    threshold_k=param_k,        # 5 desvios padrão locais (MAD)
    min_distance_ms=param_dist      # Período refratário de 50 ms entre picos
)

print(f"=== RESULTADOS DA DETECÇÃO DE PICOS ===")
for ch in range(n_canais_para_analise):
    label = channel_labels_16[ch] if 'channel_labels_16' in locals() else f"Canal {ch}"
    n_picos = len(picos_indices[ch])
    taxa_disparo_hz = n_picos / (data_zscore_16.shape[1] / fs_analise)
    print(f"[{label}] Total de picos: {n_picos} | Taxa média: {taxa_disparo_hz:.2f} picos/s")

## xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
# ==============================================================================
# SALVAMENTO DOS RESULTADOS E PARÂMETROS EM ARQUIVO .TXT
# ==============================================================================

# Construção dinâmica do nome do arquivo .txt com os parâmetros
# Substitui pontos por 'p' para evitar problemas de extensão em caminhos de arquivo
win_str = str(param_win).replace('.', 'p')
overlap_str = str(param_overlap).replace('.', 'p')
k_str = str(param_k).replace('.', 'p')

txt_filename = f"spike_detection_results_win{win_str}s_ov{overlap_str}_k{k_str}_dist{param_dist}ms.txt"
txt_output_path = path / txt_filename

# Montagem do conteúdo do relatório
duracao_sinal_sec = data_zscore_16.shape[1] / fs_analise

linhas_relatorio = []
linhas_relatorio.append("=========================================================")
linhas_relatorio.append("       RELATÓRIO DE DETECÇÃO DE PICOS (MAD LOCAL)        ")
linhas_relatorio.append("=========================================================")
linhas_relatorio.append(f"Data e Hora da Análise : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
linhas_relatorio.append(f"Arquivo de Origem      : {file_input.name}")
linhas_relatorio.append(f"Frequência do Sinal    : {fs_analise:.1f} Hz")
linhas_relatorio.append(f"Duração Total          : {duracao_sinal_sec:.2f} s ({duracao_sinal_sec/60:.2f} min)")
linhas_relatorio.append(f"Canais Analisados      : {n_canais_para_analise}")
linhas_relatorio.append("\n--- PARÂMETROS DO SLIDING WINDOW ---")
linhas_relatorio.append(f"Janela Temporal (window_sec) : {param_win} s")
linhas_relatorio.append(f"Sobreposição (overlap_ratio) : {param_overlap * 100:.0f}%")
linhas_relatorio.append(f"Limiar Robusto (threshold_k) : {param_k} * sigma_MAD")
linhas_relatorio.append(f"Período Refratário (dist_ms) : {param_dist} ms")
linhas_relatorio.append("\n--- RESULTADOS POR CANAL ---")

# Adiciona os resultados individuais de cada canal
for ch in range(n_canais_para_analise):
    label = channel_labels_16[ch] if 'channel_labels_16' in locals() else f"Canal {ch}"
    n_picos = len(picos_indices[ch])
    taxa_disparo_hz = n_picos / duracao_sinal_sec
    linhas_relatorio.append(f"[{label:^16}] Total de Picos: {n_picos:6d} | Taxa Média: {taxa_disparo_hz:6.2f} picos/s")

linhas_relatorio.append("=========================================================")

# Escrita no disco com codificação UTF-8
texto_final = "\n".join(linhas_relatorio)
with open(txt_output_path, "w", encoding="utf-8") as f:
    f.write(texto_final)

# Imprime confirmação no terminal
print(f"\n[OK] Relatório salvo com sucesso em:")
print(f" -> {txt_output_path.name}")