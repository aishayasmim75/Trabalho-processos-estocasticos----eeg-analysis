import numpy as np
import scipy.signal as signal
import scipy.ndimage as ndimage
import matplotlib.pyplot as plt
from pathlib import Path

# ==============================================================================
# FUNÇÕES DE PROCESSAMENTO
# ==============================================================================

def apply_notch_harmonics(data, fs, freqs=[60, 120, 180], q=30.0):
    clean = data.copy()
    for f0 in freqs:
        b, a = signal.iirnotch(w0=f0, Q=q, fs=fs)
        clean = signal.filtfilt(b, a, clean, axis=-1)
    return clean    

def apply_bandpass(data, fs, lowcut=1.0, highcut=300.0, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, data, axis=-1)

def detect_and_mask_artifacts(data_uV, fs, uV_sat_thresh=3000.0, std_thresh=6.0, pad_ms=50):
    n_channels, n_samples = data_uV.shape
    pad_samples = int((pad_ms / 1000.0) * fs)
    mask = np.zeros_like(data_uV, dtype=bool)
    structure = np.ones((1, 2 * pad_samples + 1), dtype=bool)

    for ch in range(n_channels):
        x = data_uV[ch]
        
        # 1. Saturação por voltagem
        sat_mask = np.abs(x) >= uV_sat_thresh
        
        # 2. Desvio robusto (MAD)
        median_val = np.median(x)
        mad = np.median(np.abs(x - median_val))
        sigma_robust = mad / 0.6745 if mad > 0 else np.std(x)
        stat_mask = np.abs(x - median_val) >= (std_thresh * sigma_robust)
        
        # 3. Variação rápida (derivada)
        diff_x = np.pad(np.diff(x), (0, 1), mode='edge')
        diff_mad = np.median(np.abs(diff_x))
        sigma_diff = diff_mad / 0.6745 if diff_mad > 0 else np.std(diff_x)
        diff_mask = np.abs(diff_x) >= (std_thresh * sigma_diff)
        
        mask[ch] = sat_mask | stat_mask | diff_mask

    return ndimage.binary_dilation(mask, structure=structure)

# ==============================================================================
#  CARREGAMENTO DE TODOS OS 16 CANAIS
# ==============================================================================
path = Path(r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic")
file_dat = path / 'continuous.dat'
file_timestamps = path / 'timestamps.npy'

num_canais_total = 16
fs_original = 2000.0
fs_target = 1000.0
uV_scale = 0.195

raw_memmap = np.memmap(file_dat, dtype=np.int16, mode='r').reshape(-1, num_canais_total)
timestamps_raw = np.load(file_timestamps)

# Carrega todos os 16 canais de 0 a 15
all_channel_indices = list(range(16))
# Labels de referência cruzada com o log
mapa_anatomico = {
    13: 'ca1_l_2', 11: 'ca1_r_1', 12: 'amy_l_1', 
    10: 'amy_r_2', 14: 'ca3_l_2', 9: 'ca3_r_1'
}
channel_labels_16 = [mapa_anatomico.get(ch, f'Descartado (Ch {ch})') for ch in all_channel_indices]

data_16_channels = (raw_memmap[:, all_channel_indices] * uV_scale).T.astype(np.float64)

# ==============================================================================
#  PIPELINE DE PRÉ-PROCESSAMENTO COMPLETO (16 CANAIS)
# ==============================================================================
# 1. Máscara de artefatos no sinal bruto
mask_raw = detect_and_mask_artifacts(data_16_channels, fs=fs_original, uV_sat_thresh=3000.0, std_thresh=6.0, pad_ms=50)

# 2. Filtragem Passa-Banda e Notch
data_bp = apply_bandpass(data_16_channels, fs=fs_original, lowcut=1.0, highcut=300.0)
data_filtered = apply_notch_harmonics(data_bp, fs=fs_original, freqs=[60, 120, 180])

# 3. Downsampling para 1000 Hz
downsample_factor = int(fs_original / fs_target)
data_downsampled = signal.decimate(data_filtered, q=downsample_factor, ftype='iir', axis=-1)
timestamps_downsampled = timestamps_raw[::downsample_factor]
mask_downsampled = mask_raw[:, ::downsample_factor]

# 4. Zeramento de artefatos
data_downsampled[mask_downsampled] = 0.0

# 5. Normalização por Z-score independente
data_zscore_16 = np.zeros_like(data_downsampled)
for ch in range(num_canais_total):
    clean_samples = data_downsampled[ch, ~mask_downsampled[ch]]
    if len(clean_samples) > 0:
        mu_clean = np.mean(clean_samples)
        sigma_clean = np.std(clean_samples)
        if sigma_clean > 0:
            data_zscore_16[ch] = (data_downsampled[ch] - mu_clean) / sigma_clean
    data_zscore_16[ch, mask_downsampled[ch]] = 0.0

print(f"=== PROCESSAMENTO DOS 16 CANAIS CONCLUÍDO ===")
print(f"Shape final: {data_zscore_16.shape}")

# ==============================================================================
# PLOT COMPARATIVO DOS 16 CANAIS (16 LINHAS X 2 COLUNAS)
# ==============================================================================
""" t_start = 0.0
t_end = 10.0   # Janela de 10 segundos para conferência limpa

idx_start_raw = int(t_start * fs_original)
idx_end_raw = int(t_end * fs_original)
t_slice_raw = timestamps_raw[idx_start_raw:idx_end_raw]
data_slice_raw = data_16_channels[:, idx_start_raw:idx_end_raw]

idx_start_proc = int(t_start * fs_target)
idx_end_proc = int(t_end * fs_target)
t_slice_proc = timestamps_downsampled[idx_start_proc:idx_end_proc]
data_slice_proc = data_zscore_16[:, idx_start_proc:idx_end_proc]

fig, axes = plt.subplots(16, 2, figsize=(18, 24), sharex='col')

for ch in range(16):
    # Destaque de cor: Se for um dos 6 canais válidos ganha cor, se for descartado fica em cinza
    is_valid = ch in mapa_anatomico
    cor = '#1f77b4' if is_valid else '#7f7f7f'
    alpha_val = 1.0 if is_valid else 0.5
    
    # Coluna 1: Sinal Bruto
    ax_raw = axes[ch, 0]
    ax_raw.plot(t_slice_raw, data_slice_raw[ch], color='black' if is_valid else 'gray', lw=0.7, alpha=alpha_val)
    ax_raw.set_ylabel(f"Ch {ch}\n({channel_labels_16[ch]})\n[$\mu$V]", fontsize=7, fontweight='bold')
    ax_raw.grid(True, linestyle='--', alpha=0.3)
    
    # Coluna 2: Sinal Pré-Processado
    ax_proc = axes[ch, 1]
    ax_proc.plot(t_slice_proc, data_slice_proc[ch], color=cor, lw=0.8, alpha=alpha_val)
    ax_proc.axhline(0, color='black', linestyle=':', lw=0.6, alpha=0.5)
    ax_proc.set_ylabel("Z-score ($\sigma$)", fontsize=7)
    ax_proc.grid(True, linestyle='--', alpha=0.3)
    
    if ch == 0:
        ax_raw.set_title("Sinal Bruto (Todos os 16 canais - 2000 Hz)", fontsize=11, fontweight='bold')
        ax_proc.set_title("Pré-Processado (Notch + BP + Downsample + Z-score)", fontsize=11, fontweight='bold')

axes[-1, 0].set_xlabel("Tempo (s)", fontsize=10, fontweight='bold')
axes[-1, 1].set_xlabel("Tempo (s)", fontsize=10, fontweight='bold')

plt.suptitle("Auditoria dos 16 Canais Físicos (Destaque nos 6 Canais Anatômicos)", fontsize=13, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0.01, 1, 0.99])
plt.show()
 """

# ==============================================================================
#  SALVAMENTO DOS DADOS PRÉ-PROCESSADOS
# ==============================================================================
# Define o nome e caminho de saída (salva na mesma pasta do experimento)
output_file = path / "preprocessed_allch_data.npz"

# Salva arrays e metadados empacotados
np.savez_compressed(
    output_file,
    data=data_zscore_16.astype(np.float32),          # float32 reduz o tamanho do arquivo pela metade sem perda de precisão
    timestamps=timestamps_downsampled.astype(np.float64),
    fs=fs_target,
    channel_labels=np.array(channel_labels_16, dtype=object),
    channel_indices=np.array(all_channel_indices, dtype=int)
)

print(f"\n[OK] Dados pré-processados salvos com sucesso em:\n -> {output_file}")
print(f" -> Tamanho do arquivo compactado: {output_file.stat().st_size / (1024**2):.2f} MB")