import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
from pathlib import Path

path = Path(r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic")
file_dat = path / 'continuous.dat'
file_timestamps = path / 'timestamps.npy'

timestamps = np.load(file_timestamps)

# DEMULTIPLEXAÇÃO → reshape para (amostras, 16 canais)
num_canais_gravados = 16
data = np.fromfile(file_dat, dtype=np.int16).reshape(-1, num_canais_gravados)

def testar_pipeline_eeg(dados, timestamps=None):
    """
    Testa se o array de EEG já foi processado pelo pipeline.
    """
    dados = np.asarray(dados)
    
    # Garante que seja tratado em 2D: (canais, amostras)
    ## se for passado um array 1D, transforma em (1, N):
    if dados.ndim == 1:
        dados = dados.reshape(1, -1)

    ## como matrizes de EEG costumam ter muito mais amostras do que canais,
    ### assumimos que a dimensão maior é de amostras.
    elif dados.shape[0] > dados.shape[1]:
        dados = dados.T  # Transpõe para (canais, amostras)
                         # (facilita a indexação por canal)
        
    n_canais, n_amostras = dados.shape
    print(f"=== 1. DIAGNÓSTICO DE DIMENSÕES E TIPO ===")
    print(f"Número de canais: {n_canais}")
    print(f"Número de amostras por canal: {n_amostras}")
    print(f"Tipo de dado (dtype): {dados.dtype}")
    print(f"Mínimo: {dados.min():.3f} | Máximo: {dados.max():.3f}")
    print(f"Média: {dados.mean():.3f} | Desvio Padrão: {dados.std():.3f}")
    
    # 1. Teste de Z-Score / Escala
    ## z-score = média em 0 e desvio padrão em 1
    if dados.dtype == np.int16 or np.abs(dados).max() > 500:
        print("\n-> STATUS: Dados NÃO normalizados por Z-score (valores típicos de ADC bruto/ADUs).")
    elif np.abs(dados.mean()) < 0.5 and 0.5 < dados.std() < 3.0:
        print("\n-> STATUS: Dados parecem estar NORMALIZADOS por Z-score.")

    # 2. Teste da Taxa de Amostragem via Timestamps
    sfreq = 1000.0  # Padrão estimado
    if timestamps is not None:
        dt = np.median(np.diff(timestamps)) # pega a mediana de Delta t entre timestamps consecutivos
        sfreq_calculada = 1.0 / dt
        # f_s = 1/Delta t → deriva a frequência de amostragem a partir do intervalo de tempo entre amostras
        print(f"\n=== 2. TAXA DE AMOSTRAGEM ===")
        print(f"Delta t mediano: {dt:.6f} s")
        print(f"Taxa de amostragem estimada (via timestamps): {sfreq_calculada:.1f} Hz")
        sfreq = sfreq_calculada

    # 3. Teste Espectral (Canal 0)
    canal_0 = dados[0].astype(np.float64)
    freqs, psd = signal.welch(canal_0, fs=sfreq, nperseg=min(len(canal_0), int(sfreq * 2)))
    # Divide o sinal em janelas temporais com sobreposição e calcula a média dos periodogramas de Fourier, 
    # ## gerando uma curva suavizada da densidade espectral de potência (PSD)

    
    def pot_em_freq(f_alvo):
        idx = np.argmin(np.abs(freqs - f_alvo))
        return psd[idx]

    pot_58 = pot_em_freq(58)
    pot_60 = pot_em_freq(60)
    pot_62 = pot_em_freq(62)
    
    print(f"\n=== 3. ANÁLISE DE FILTROS ===")
    if pot_60 < min(pot_58, pot_62):
        print("-> STATUS: Filtro NOTCH de 60 Hz DETECTADO (vale de potência em 60 Hz).")
    else:
        print("-> STATUS: Filtro Notch de 60 Hz NÃO aplicado (sinal bruto ou sem notch).")
        
    # Plotagem da PSD
    plt.figure(figsize=(10, 4))
    plt.semilogy(freqs, psd, color='navy', lw=1.2)
    plt.axvline(60, color='r', linestyle='--', alpha=0.7, label='60 Hz (Notch)')
    plt.axvline(120, color='r', linestyle=':', alpha=0.7, label='120 Hz (Notch)')
    plt.axvline(180, color='r', linestyle=':', alpha=0.7, label='180 Hz (Notch)')
    plt.axvline(300, color='darkorange', linestyle='--', label='300 Hz (Corte Passa-Baixa)')
    plt.title("Densidade Espectral de Potência (PSD) - Canal 1")
    plt.xlabel("Frequência (Hz)")
    plt.ylabel("Densidade Espectral de Potência")
    plt.grid(True, which='both', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# Executa o teste
testar_pipeline_eeg(data, timestamps)