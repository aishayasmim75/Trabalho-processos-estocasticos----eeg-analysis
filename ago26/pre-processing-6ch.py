import numpy as np
import scipy.signal as signal
import scipy.ndimage as ndimage
import matplotlib.pyplot as plt
from pathlib import Path

################################################################################################################################################
""" Pipeline de Pré-processamento
Seguindo a ideia do arquivo 'animal_10_data_np_bp_r1000_cn_n_info.txt'
1) Remoção de canais e reordenação 
    De acordo com o arquivo 10 canais foram removidos, restando apenas 6 canais de interesse
        Channels removed: ['none_4', 'none_3', 'none_2', 'none_1', 'ca3_r_2', 'ca3_l_1', 'amy_r_1', 'amy_l_2', 'ca1_l_1', 'ca1_r_2']
        Headstage channels: [13 11 12 10 14  9 15  8  7  6  5  4  3  2  1  0]
        Channel area: ['ca1_l_2', 'ca1_r_1', 'amy_l_1', 'amy_r_2', 'ca3_l_2', 'ca3_r_1'] (hipocampo e amígdala)
2) Filtragem
    2.1) Remoção de ruído de rede elétrica (60 Hz) e harmônicos (Filtro Notch)
    2.2) Filtro passa-banda (1-300 Hz)
3) Downsampling → redução de taxa de amostragem de 2000Hz para 1000Hz
4) Remoção de Artefatos
5) Normalização por Z-score → média em 0 e desvio padrão em 1
"""
################################################################################################################################################

################################################################################################################################################
def apply_notch_harmonics(data, fs, freqs=[60, 120, 180], q=30.0):
    """
    Remoção do ruído de rede elétrica (60 Hz) e seus harmônicos usando filtros notch IIR.
    Parâmetros:
    - data: array 2D (canais, amostras) de sinais EEG
    - fs: frequência de amostragem (Hz)
    - freqs: lista de frequências alvo para remoção (Hz)
    - q: fator de qualidade do filtro notch (quanto maior, mais estreito o filtro)
    """
    clean = data.copy()
    for f0 in freqs:
        b, a = signal.iirnotch(w0=f0, Q=q, fs=fs)
        # Calcula os coeficientes do numerador (b) e denominador (a) de um filtro IIR 2ª ordem
        # com zero posicionado exatamente na frequência f_0
        clean = signal.filtfilt(b, a, clean, axis=-1)
        # filtfilt → filtra o sinal em ambas as direções (para frente e para trás) para evitar distorção de fase
        # axis=-1 → aplica o filtro ao longo da última dimensão (o eixo temporal das amostras)
    return clean    

def apply_bandpass(data, fs, lowcut=1.0, highcut=300.0, order=4):
    """
    Aplica um filtro passa-banda Butterworth para manter apenas as frequências da banda de interesse
    """
    nyq = 0.5 * fs  # Frequência de Nyquist
    ## scipy exige freq de corte normalizados no intervalo [0,1] (1 = Nyquist)
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    # Calcula os coeficientes do filtro Butterworth passa-banda
    # filtro Butterworth → resposta em frequência suave (maximally flat), 
    #   e sem ondulações na banda passante (sem distorçam nas amplitudes das frequências de interesse)
    filtered = signal.filtfilt(b, a, data, axis=-1)
    return filtered

def detect_and_mask_artifacts(data_uV, fs, uV_sat_thresh=3000.0, std_thresh=6.0, pad_ms=50):
    """
    Detecta artefatos por saturação física e por desvio estatístico robusto (MAD) 
    (Median Absolute Deviation), expandindo a máscara por uma janela temporal (pad_ms).
    - data_uV: array 2D (canais, amostras) de sinais EEG em microvolts
    - fs: frequência de amostragem (Hz) (a original)
    - uV_sat_thresh: limiar de saturação em microvolts (valores absolutos acima disso são considerados artefatos)
    - std_thresh: limiar de desvio padrão robusto (valores acima disso são considerados artefatos)
    - pad_ms: tempo de expansão da máscara em milissegundos (para cobrir subida e descida do artefato)
    """
    n_channels, n_samples = data_uV.shape
    pad_samples = int((pad_ms / 1000.0) * fs) #conversão tempo→amostras
    mask = np.zeros_like(data_uV, dtype=bool)
        # cria uma máscara booleana do mesmo tamanho do sinal, inicializada como False (sem artefatos)
    
    # Elemento estruturante para dilatar a máscara no tempo (+- pad_ms)
    structure = np.ones((1, 2 * pad_samples + 1), dtype=bool)
     # Cria uma janela horizontal de tamanho 2 x pad_samples + 1

    for ch in range(n_channels):
        x = data_uV[ch]
        
        # 1. Saturação por voltagem absoluta (uV)
        sat_mask = np.abs(x) >= uV_sat_thresh 
         # marca as amostras onde os pontos onde o sinal excede o limiar de saturação
        
        # 2. Detecção estatística robusta via MAD 
         # não se deve usar np.std(x) diretamente, pois a presença de artefatos pode distorcer a média e o desvio padrão
         # O MAD é mais robusto a outliers, fornecendo uma estimativa mais confiável da dispersão do sinal
         # (calcula a dispersão em torno da mediana, em vez da média)
        median_val = np.median(x)
        mad = np.median(np.abs(x - median_val))
        sigma_robust = mad / 0.6745 if mad > 0 else np.std(x)
        stat_mask = np.abs(x - median_val) >= (std_thresh * sigma_robust)
        
        # 3. Variação abrupta (derivada rápida incompatível com LFP)
         # LPF não deve ter variações abruptas, pois o sinal é de baixa frequência.
         # Calcula a diferença entre amostras consecutivas (derivada discreta)
        diff_x = np.pad(np.diff(x), (0, 1), mode='edge')
            # Como np.diff reduz o tamanho do array em 1 elemento, o np.pad adiciona um ponto na borda 
            # # final para que o array continue com as mesmas dimensões exatas de x
        diff_mad = np.median(np.abs(diff_x))
        sigma_diff = diff_mad / 0.6745 if diff_mad > 0 else np.std(diff_x)
        diff_mask = np.abs(diff_x) >= (std_thresh * sigma_diff)
        
        # Combina os critérios
        mask[ch] = sat_mask | stat_mask | diff_mask

    # Dilata a máscara temporalmente para cobrir a subida e a descida do artefato
    dilated_mask = ndimage.binary_dilation(mask, structure=structure)
    return dilated_mask
################################################################################################################################################

path = Path(r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic")
file_dat = path / 'continuous.dat'
file_timestamps = path / 'timestamps.npy'


# DEMULTIPLEXAÇÃO → reshape para (amostras, 16 canais)
num_canais_gravados = 16
fs_original = 2000.0
fs_target = 1000.0
uV_scale = 0.195 #conversão para microvolts 
##  Carregando os dados brutos
raw_memmap = np.memmap(file_dat, dtype=np.int16, mode='r').reshape(-1, num_canais_gravados)
timestamps_raw = np.load(file_timestamps)


## 1) Remoção de canais e reordenação ------------------------------------------------------------------------------------------
valid_channel_indices = [13, 11, 12, 10, 14, 9]
channel_labels = ['ca1_l_2', 'ca1_r_1', 'amy_l_1', 'amy_r_2', 'ca3_l_2', 'ca3_r_1']
data_selected = (raw_memmap[:, valid_channel_indices] * uV_scale).T.astype(np.float64)

# Detecção da máscara de artefatos no sinal bruto (com janela de 50 ms)
# uV_sat_thresh = 3000 uV (aprox. 15.000 ADUs, bem antes de clipar em 32767)
mask_raw = detect_and_mask_artifacts(data_selected, fs=fs_original, uV_sat_thresh=3000.0, std_thresh=6.0, pad_ms=50)

# 2) Filtragem ------------------------------------------------------------------------------------------
data_bp = apply_bandpass(data_selected, fs=fs_original, lowcut=1.0, highcut=300.0)
data_filtered = apply_notch_harmonics(data_bp, fs=fs_original, freqs=[60, 120, 180])

# 3) Downsampling ------------------------------------------------------------------------------------------
downsample_factor = int(fs_original / fs_target)
data_downsampled = signal.decimate(data_filtered, q=downsample_factor, ftype='iir', axis=-1)
    # signal.decimate aplica internamente um filtro passa-baixa anti-aliasing de alta ordem antes de 
    # descartar uma a cada duas amostras, preservando a integridade matemática do sinal
timestamps_downsampled = timestamps_raw[::downsample_factor]
mask_downsampled = mask_raw[:, ::downsample_factor]

# 4) Remoção de Artefatos (método de 'zeramento') ------------------------------------------------------------------------------------------
data_downsampled[mask_downsampled] = 0.0

# 5) Normalização por Z-score ------------------------------------------------------------------------------------------
data_zscore = np.zeros_like(data_downsampled)
for ch in range(len(valid_channel_indices)): # a normalização precisa ser feita de forma independente para cada canal 
                                             #   (cada um pode ter características estatísticas diferentes)
    clean_samples = data_downsampled[ch, ~mask_downsampled[ch]] #indexação booleana invertida para pegar apenas os pontos limpos (não artefatos)
    if len(clean_samples) > 0:
        mu_clean = np.mean(clean_samples)
        sigma_clean = np.std(clean_samples)
        data_zscore[ch] = (data_downsampled[ch] - mu_clean) / sigma_clean
    data_zscore[ch, mask_downsampled[ch]] = 0.0  # Garante zero exato nos artefatos

### ------------------------------------------------------------------------------------------

print("=== PIPELINE CONCLUÍDO ===")
print(f"Shape final dos dados: {data_zscore.shape}")
print(f"Número de canais: {len(channel_labels)} -> {channel_labels}")
print(f"Frequência final: {fs_target} Hz")
for i in range(len(channel_labels)):
    print(f"Canal {valid_channel_indices[i]} ({channel_labels[i]}):")
    print(f"  Média pós Z-score: {data_zscore[i].mean():.4f}")
    print(f"  Desvio pós Z-score: {data_zscore[i].std():.4f}")

###################################################################################################
# VISUALIZAÇÃO DOS CANAIS 

# janela de tempo para visualização (em segundos)
t_start = 0.0   
t_end = 30.0   

# Fatiamento temporal usando os timestamps reamostrados
idx_start = int(t_start * fs_target)
idx_end = int(t_end * fs_target)

t_slice = timestamps_downsampled[idx_start:idx_end]
data_slice = data_zscore[:, idx_start:idx_end]

# plot em grid 3x2
fig, axes = plt.subplots(3, 2, figsize=(14, 8), sharex=True)
axes = axes.flatten()

# Paleta de cores para diferenciar as regiões anatômicas
cores = ['#1f77b4', '#1f77b4', '#ff7f0e', '#ff7f0e', '#2ca02c', '#2ca02c']
# azul para CA1, laranja para amígdala, verde para CA3 

for i in range(len(channel_labels)):
    ax = axes[i]
    ax.plot(t_slice, data_slice[i], color=cores[i], lw=0.9)
    
    # Identificação anatômica e formatação
    ax.set_title(f"Canal {valid_channel_indices[i]}: {channel_labels[i]}", fontsize=10, fontweight='bold')
    ax.set_ylabel("Z-score", fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.axhline(0, color='gray', linestyle=':', lw=0.8, alpha=0.7)

# Rótulos dos eixos inferiores
axes[4].set_xlabel("Tempo (s)", fontsize=10)
axes[5].set_xlabel("Tempo (s)", fontsize=10)

plt.suptitle(f"Sinal EEG Pré-Processado (Protocolo Periódico - Animal 10)", fontsize=12, fontweight='bold', y=0.99)
plt.show()

# =======================================================================================================================
# COMPARAÇÃO ENTRE SINAIS BRUTOS E PRÉ-PROCESSADOS (SINAL LIMPO)
# =======================================================================================================================
t_start = 0.0   # Segundo inicial do trecho
t_end = 15.0    # Segundo final do trecho (15 segundos para boa resolução visual)

# Índices para o sinal bruto (fs = 2000 Hz)
idx_start_raw = int(t_start * fs_original)
idx_end_raw = int(t_end * fs_original)
t_slice_raw = timestamps_raw[idx_start_raw:idx_end_raw]
data_slice_raw = data_selected[:, idx_start_raw:idx_end_raw]

# Índices para o sinal processado (fs = 1000 Hz)
idx_start_proc = int(t_start * fs_target)
idx_end_proc = int(t_end * fs_target)
t_slice_proc = timestamps_downsampled[idx_start_proc:idx_end_proc]
data_slice_proc = data_zscore[:, idx_start_proc:idx_end_proc]

# PLOTAGEM COMPARATIVA (6 LINHAS X 2 COLUNAS) ------------------------------------------------------------------

n_channels = len(channel_labels)
fig, axes = plt.subplots(n_channels, 2, figsize=(16, 12), sharex='col')

# Cores anatômicas: Azul (CA1), Laranja (Amígdala), Verde (CA3)
cores = ['#1f77b4', '#1f77b4', '#ff7f0e', '#ff7f0e', '#2ca02c', '#2ca02c']

for i in range(n_channels):
    # --- COLUNA 1: SINAL BRUTO (RAW) ---
    ax_raw = axes[i, 0]
    ax_raw.plot(t_slice_raw, data_slice_raw[i], color='gray', lw=0.8, alpha=0.85)
    ax_raw.set_ylabel(f"Ch {valid_channel_indices[i]}\n({channel_labels[i]})\n[$\mu$V]", 
                      fontsize=8, fontweight='bold')
    ax_raw.grid(True, linestyle='--', alpha=0.35)
    
    # --- COLUNA 2: SINAL PRÉ-PROCESSADO (Z-SCORE) ---
    ax_proc = axes[i, 1]
    ax_proc.plot(t_slice_proc, data_slice_proc[i], color=cores[i], lw=0.9)
    ax_proc.axhline(0, color='black', linestyle=':', lw=0.7, alpha=0.6)
    ax_proc.set_ylabel("Z-score ($\sigma$)", fontsize=8)
    ax_proc.grid(True, linestyle='--', alpha=0.35)
    
    # Títulos no topo de cada coluna
    if i == 0:
        ax_raw.set_title("1. Sinal Bruto (Raw - 2000 Hz)", fontsize=11, fontweight='bold', pad=8)
        ax_proc.set_title("2. Pré-Processado (Notch + BP + Downsample 1000 Hz + Z-score)", 
                          fontsize=11, fontweight='bold', pad=8)

# Rótulos dos eixos inferiores de tempo
axes[-1, 0].set_xlabel("Tempo (s)", fontsize=10, fontweight='bold')
axes[-1, 1].set_xlabel("Tempo (s)", fontsize=10, fontweight='bold')

plt.suptitle("Comparação do Sinal LFP/EEG: Antes vs. Depois do Pré-Processamento (Animal 10)", 
             fontsize=13, fontweight='bold', y=0.995)

plt.tight_layout(rect=[0, 0.02, 1, 0.98])
plt.show()