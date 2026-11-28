from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base_dir = Path(
    r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic\relatorios_comparativos_crises"
)
csv_path = base_dir / "tabela_consolidada_wss.csv"
out_dir = base_dir / "graficos_estacionariedade" / "01_evolucao_variancia_por_canal"
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)
phases = ["Pre-Ictal", "Ictal", "Pos-Ictal"]

# Filtra apenas as três fases principais para a trajetória Pre -> Ictal -> Pos
df_main = df[df["Periodo"].isin(phases)].copy()

for canal, df_ch in df_main.groupby("Canal", sort=False):
    crises = df_ch["Crise"].unique()
    if len(crises) == 0:
        continue

    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Calcula a mediana por fase no canal para destacar a tendência central
    piv_var = df_ch.pivot(index="Crise", columns="Periodo", values="Variancia")
    piv_wss = df_ch.pivot(index="Crise", columns="Periodo", values="Conclusao_WSS")

    for crise in crises:
        if crise not in piv_var.index:
            continue
        vals = [piv_var.loc[crise, p] if p in piv_var.columns else np.nan for p in phases]
        wss_ict = piv_wss.loc[crise, "Ictal"] if ("Ictal" in piv_wss.columns and pd.notna(piv_wss.loc[crise, "Ictal"])) else ""

        # Destaca crises com quebra de variância ou não-estacionariedade no período ictal
        if "Quebra WSS" in str(wss_ict):
            color, alpha, lw, marker = "tab:red", 0.75, 1.8, "o"
        elif "Nao-Estacionario" in str(wss_ict):
            color, alpha, lw, marker = "tab:purple", 0.75, 1.8, "s"
        else:
            color, alpha, lw, marker = "tab:gray", 0.50, 1.2, "^"

        ax.plot(phases, vals, marker=marker, color=color, alpha=alpha, linewidth=lw, label=crise)

    # Curva mediana do canal
    med_vals = [piv_var[p].median() if p in piv_var.columns else np.nan for p in phases]
    ax.plot(
        phases,
        med_vals,
        color="black",
        marker="D",
        markersize=7,
        linewidth=2.8,
        linestyle="--",
        zorder=10,
        label="Mediana do Canal",
    )

    ax.set_title(f"Evolução da Variância por Crise (Pre → Ictal → Pos) — {canal} (n={len(crises)})")
    ax.set_ylabel("Variância do Segmento")
    ax.set_xlabel("Fase da Crise")
    ax.grid(True, linestyle=":", alpha=0.6)

    # Legenda compacta sem duplicar entradas de crise quando houver muitas
    handles, labels = ax.get_legend_handles_labels()
    unique_legend = {}
    for h, l in zip(handles, labels):
        if l == "Mediana do Canal":
            unique_legend[l] = h
    # Adiciona itens representativos de estilo
    unique_legend["Ictal: Quebra WSS (Variancia)"] = plt.Line2D([0], [0], color="tab:red", marker="o", lw=1.8)
    unique_legend["Ictal: Nao-Estacionario WSS"] = plt.Line2D([0], [0], color="tab:purple", marker="s", lw=1.8)
    unique_legend["Ictal: Outros / Estacionário"] = plt.Line2D([0], [0], color="tab:gray", marker="^", lw=1.2)
    ax.legend(unique_legend.values(), unique_legend.keys(), loc="best", fontsize=8.5)

    plt.tight_layout()
    safe_name = canal.replace(" ", "_").replace("/", "_")
    plt.savefig(out_dir / f"evolucao_variancia_{safe_name}.png", dpi=300)
    plt.close(fig)

print(f"[SUCESSO] Gráficos da Análise da Variância salvos em: {out_dir.resolve()}")