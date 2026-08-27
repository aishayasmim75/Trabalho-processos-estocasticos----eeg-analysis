import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os   
import seaborn as sns   
from pathlib import Path

path = Path(r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic")
FILE_DAT= os.path.join(path, 'continuous.dat')
FILE_TIMESTAMPS = os.path.join(path, 'timestamps.npy')

# Configurações experimentais

NUM_CHANNELS = 16
SAMPLING_RATE = 2000  # Hz
BIT_TO_UV = 0.195     # Fator de conversão para microvolts
DTYPE = np.int16      # Formato binário dos dados

def plot_eeg_v2(channel_idx=0, start_sec=0, duration_sec=10):
    """
    Lê os arquivos e plota o sinal convertido para microvolts.
    
    channel_idx: Canal desejado (0 a 15).
    start_sec: Segundo inicial do recorte (relativo ao início da gravação).
    duration_sec: Quantos segundos de sinal exibir no gráfico.
    """
    
    print("Carregando metadados...")
    # Carregamos os timestamps para saber o tempo absoluto
    timestamps = np.load(FILE_TIMESTAMPS)
    total_samples = len(timestamps)
    
    # Mapeamento do arquivo em disco (sem carregar tudo na RAM)
    data_mmap = np.memmap(FILE_DAT, dtype=DTYPE, mode='r', shape=(total_samples, NUM_CHANNELS))

    # Cálculo dos índices de amostras baseado no tempo solicitado
    # Usamos o deslocamento em relação ao primeiro timestamp
    start_sample = int(start_sec * SAMPLING_RATE)
    num_samples = int(duration_sec * SAMPLING_RATE)
    end_sample = start_sample + num_samples

    # Verificação de limites
    if end_sample > total_samples:
        end_sample = total_samples
        print("Aviso: O tempo solicitado excede o limite do arquivo.")

    # Extração e conversão
    # Selecionamos apenas o canal 0 (ou o desejado) e multiplicamos pelo fator uv
    raw_signal = data_mmap[start_sample:end_sample, channel_idx]
    signal_uv = raw_signal * BIT_TO_UV
    time_axis = timestamps[start_sample:end_sample]

    # Plotagem
    plt.figure(figsize=(15, 5))
    plt.plot(time_axis, signal_uv, color='#2c3e50', linewidth=0.8)
    
    plt.title(f"EEG - Canal {channel_idx} | Taxa: {SAMPLING_RATE}Hz", fontsize=12)
    plt.xlabel("Tempo", fontsize=10)
    plt.ylabel("Amplitude ($\mu V$)", fontsize=10)
    
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()

# Exemplo de uso:
# Plota x segundos do primeiro canal
plot_eeg_v2(channel_idx=0, start_sec=0, duration_sec=500)