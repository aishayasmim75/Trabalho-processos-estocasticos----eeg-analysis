import os
from pathlib import Path
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


base_dir = Path(
    r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic\relatorios_comparativos_crises"
)
csv_path = base_dir / "tabela_consolidada_wss.csv"
out_dir = base_dir / "graf_wss" / "analise_complementar"
out_dir.mkdir(parents=True, exist_ok=True)


def save_fig_safe(fig, filepath: Path, dpi: int = 300):
    """Salva a figura garantindo existência da pasta e suporte a caminhos longos no Windows."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    abs_path = os.path.abspath(filepath)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        win_long_path = "\\\\?\\" + abs_path
    else:
        win_long_path = abs_path
    fig.savefig(win_long_path, dpi=dpi)


df = pd.read_csv(csv_path)
df["Variancia"] = pd.to_numeric(df["Variancia"], errors="coerce")
df["Duracao_s"] = pd.to_numeric(df["Duracao_s"], errors="coerce")
df["Inicio_s"] = pd.to_numeric(df["Inicio_s"], errors="coerce")
df["Fim_s"] = pd.to_numeric(df["Fim_s"], errors="coerce")

channels = list(df["Canal"].unique())

# ==============================================================================
# 1) HEATMAPS DE STATUS WSS (Período × Conclusão WSS e Canal × Crise no Ictal)
# ==============================================================================
# 1A: Heatmap percentual de Conclusao_WSS por Período (todos os canais)
period_order = ["Pre-Ictal", "Ictal", "Pos-Ictal", "Transicao(Pre+Ictal)"]
ct_pct = pd.crosstab(df["Periodo"], df["Conclusao_WSS"], normalize="index") * 100.0
ct_pct = ct_pct.reindex([p for p in period_order if p in ct_pct.index])

fig, ax = plt.subplots(figsize=(10, 4.8))
im = ax.imshow(ct_pct.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
ax.set_xticks(range(len(ct_pct.columns)))
ax.set_xticklabels(ct_pct.columns, rotation=20, ha="right")
ax.set_yticks(range(len(ct_pct.index)))
ax.set_yticklabels(ct_pct.index)

for r in range(ct_pct.shape[0]):
    for c in range(ct_pct.shape[1]):
        val = ct_pct.values[r, c]
        txt_color = "white" if val > 55 else "black"
        ax.text(c, r, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")

cbar = fig.colorbar(im, ax=ax, shrink=0.85)
cbar.set_label("Proporção das Janelas (%)")
ax.set_title("Distribuição Percentual das Classificações WSS por Fase")
plt.tight_layout()
save_fig_safe(fig, out_dir / "01a_heatmap_periodo_vs_wss.png", dpi=300)
plt.close(fig)

# 1B: Matriz categórica Canal × Crise (foco no período Ictal)
df_ict = df[df["Periodo"] == "Ictal"].copy()
df_ict["Crise_Num"] = df_ict["Crise"].str.extract(r"(\d+)").astype(int)
piv_status = df_ict.pivot(index="Canal", columns="Crise_Num", values="Conclusao_WSS").reindex(channels)

status_map = {
    "WSS Estacionario": 1,
    "Quebra WSS (Variancia)": 2,
    "Nao-Estacionario WSS": 3,
    "Indeterminado": 4,
}
status_colors = {
    0: "#f2f2f2",  # Sem crise naquela coluna
    1: "#2b8cbe",  # WSS Estacionario
    2: "#e34a33",  # Quebra WSS (Variancia)
    3: "#8856a7",  # Nao-Estacionario WSS
    4: "#bdbdbd",  # Indeterminado
}
cmap_cat = mcolors.ListedColormap([status_colors[k] for k in range(5)])
bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
norm_cat = mcolors.BoundaryNorm(bounds, cmap_cat.N)

mat_num = piv_status.replace(status_map).fillna(0).astype(int)

fig, ax = plt.subplots(figsize=(max(10, 0.28 * mat_num.shape[1]), max(5, 0.45 * len(channels))))
ax.imshow(mat_num.values, cmap=cmap_cat, norm=norm_cat, aspect="auto")
ax.set_yticks(range(len(mat_num.index)))
ax.set_yticklabels(mat_num.index)
ax.set_xticks(range(len(mat_num.columns)))
ax.set_xticklabels([f"C{c:02d}" for c in mat_num.columns], rotation=90, fontsize=8)
ax.set_xlabel("Índice da Crise no Canal")
ax.set_ylabel("Canal")
ax.set_title("Matriz Categórica WSS no Período Ictal (Canal × Crise)")

legend_patches = [
    mpatches.Patch(color=status_colors[1], label="WSS Estacionario"),
    mpatches.Patch(color=status_colors[2], label="Quebra WSS (Variancia)"),
    mpatches.Patch(color=status_colors[3], label="Nao-Estacionario WSS"),
    mpatches.Patch(color=status_colors[4], label="Indeterminado"),
    mpatches.Patch(color=status_colors[0], label="Sem evento neste índice"),
]
ax.legend(handles=legend_patches, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8.5)
plt.tight_layout()
save_fig_safe(fig, out_dir / "01b_heatmap_canal_vs_crise_ictal.png", dpi=300)
plt.close(fig)

# ==============================================================================
# 2) GANHO RELATIVO DE VARIÂNCIA (Var_Ictal / Var_Pre e Var_Pos / Var_Pre)
# ==============================================================================
piv_var = df.pivot_table(index=["Canal", "Crise"], columns="Periodo", values="Variancia").reset_index()
piv_var["Gain_Ict_Pre"] = piv_var["Ictal"] / piv_var["Pre-Ictal"]
piv_var["Gain_Pos_Pre"] = piv_var["Pos-Ictal"] / piv_var["Pre-Ictal"]

# Remove razões inválidas ou não-positivas para plotagem em escala log10
piv_var_clean = piv_var.replace([np.inf, -np.inf], np.nan)

fig, axes = plt.subplots(2, 1, figsize=(max(10, 0.65 * len(channels)), 8.5), sharex=True)

ict_data_by_ch = [
    piv_var_clean.loc[(piv_var_clean["Canal"] == ch) & (piv_var_clean["Gain_Ict_Pre"] > 0), "Gain_Ict_Pre"].dropna().values
    for ch in channels
]
pos_data_by_ch = [
    piv_var_clean.loc[(piv_var_clean["Canal"] == ch) & (piv_var_clean["Gain_Pos_Pre"] > 0), "Gain_Pos_Pre"].dropna().values
    for ch in channels
]

# Painel superior: Ganho Ictal / Pre-Ictal
bp1 = axes[0].boxplot(ict_data_by_ch, patch_artist=True, showfliers=False)
for patch in bp1["boxes"]:
    patch.set_facecolor("#fc9272")
    patch.set_alpha(0.6)
for idx, vals in enumerate(ict_data_by_ch, start=1):
    if len(vals) > 0:
        jitter = np.random.default_rng(42 + idx).uniform(-0.14, 0.14, size=len(vals))
        axes[0].scatter(np.full_like(vals, idx, dtype=float) + jitter, vals, color="#99000d", alpha=0.65, s=18, zorder=3)
axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="Linha Basal (1.0x)")
axes[0].set_yscale("log")
axes[0].set_ylabel("Var(Ictal) / Var(Pre-Ictal) [log]")
axes[0].set_title("Ganho Relativo de Variância por Canal (Ictal vs. Pós-Ictal)")
axes[0].grid(True, linestyle=":", alpha=0.6)
axes[0].legend(loc="upper right")

# Painel inferior: Razão Pós-Ictal / Pre-Ictal (valores < 1 indicam supressão pós-ictal)
bp2 = axes[1].boxplot(pos_data_by_ch, patch_artist=True, showfliers=False)
for patch in bp2["boxes"]:
    patch.set_facecolor("#9ecae1")
    patch.set_alpha(0.6)
for idx, vals in enumerate(pos_data_by_ch, start=1):
    if len(vals) > 0:
        jitter = np.random.default_rng(142 + idx).uniform(-0.14, 0.14, size=len(vals))
        axes[1].scatter(np.full_like(vals, idx, dtype=float) + jitter, vals, color="#08519c", alpha=0.65, s=18, zorder=3)
axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="Linha Basal (1.0x)")
axes[1].axhline(0.85, color="teal", linestyle=":", linewidth=1.1, label="Limiar Supressão (0.85x)")
axes[1].set_yscale("log")
axes[1].set_ylabel("Var(Pos-Ictal) / Var(Pre-Ictal) [log]")
axes[1].set_xticks(range(1, len(channels) + 1))
axes[1].set_xticklabels(channels, rotation=30, ha="right")
axes[1].set_xlabel("Canal")
axes[1].grid(True, linestyle=":", alpha=0.6)
axes[1].legend(loc="upper right")

plt.tight_layout()
save_fig_safe(fig, out_dir / "02_ganho_relativo_variancia_log.png", dpi=300)
plt.close(fig)

# ==============================================================================
# 3) DURAÇÃO DA CRISE vs. GANHO DE VARIÂNCIA E CLASSIFICAÇÃO WSS (ICTAL)
# ==============================================================================
df_scatter = df_ict.merge(piv_var_clean[["Canal", "Crise", "Gain_Ict_Pre"]], on=["Canal", "Crise"], how="left")
df_scatter = df_scatter[(df_scatter["Duracao_s"] > 0) & (df_scatter["Gain_Ict_Pre"] > 0)].dropna(
    subset=["Duracao_s", "Gain_Ict_Pre"]
)

palette_wss = {
    "Quebra WSS (Variancia)": ("tab:red", "o"),
    "Nao-Estacionario WSS": ("tab:purple", "s"),
    "WSS Estacionario": ("tab:blue", "^"),
    "Indeterminado": ("tab:gray", "x"),
}

fig, ax = plt.subplots(figsize=(9, 5.5))
for wss_label, (col, mk) in palette_wss.items():
    sub = df_scatter[df_scatter["Conclusao_WSS"] == wss_label]
    if sub.empty:
        continue
    ax.scatter(
        sub["Duracao_s"],
        sub["Gain_Ict_Pre"],
        color=col,
        marker=mk,
        s=45,
        alpha=0.78,
        edgecolors="white",
        linewidth=0.5,
        label=f"{wss_label} (n={len(sub)})",
    )

ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="Sem alteração vs. basal (1.0x)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Duração da Crise Ictal (s) [escala log]")
ax.set_ylabel("Ganho de Variância: Var(Ictal) / Var(Pre-Ictal) [escala log]")
ax.set_title("Duração da Crise vs. Ganho de Variância e Status WSS")
ax.grid(True, which="both", linestyle=":", alpha=0.55)
ax.legend(loc="best", fontsize=8.5)

plt.tight_layout()
save_fig_safe(fig, out_dir / "03_duracao_vs_ganho_variancia_wss.png", dpi=300)
plt.close(fig)

# ==============================================================================
# 4) LINHA DO TEMPO DOS EVENTOS ICTAIS POR CANAL (RASTER / GANTT TEMPORAL)
# ==============================================================================
ch_to_y = {ch: idx for idx, ch in enumerate(channels)}
gantt_colors = {
    "Quebra WSS (Variancia)": "#e34a33",
    "Nao-Estacionario WSS": "#8856a7",
    "WSS Estacionario": "#2b8cbe",
    "Indeterminado": "#969696",
}

fig, ax = plt.subplots(figsize=(14, max(5, 0.45 * len(channels))))

for _, row in df_ict.iterrows():
    ch = row["Canal"]
    t0 = row["Inicio_s"]
    t1 = row["Fim_s"]
    if not (np.isfinite(t0) and np.isfinite(t1)):
        continue
    dur = max(t1 - t0, 0.35)  # largura mínima visual para eventos muito breves
    y = ch_to_y[ch]
    col = gantt_colors.get(row["Conclusao_WSS"], "#969696")

    ax.broken_barh(
        [(t0, dur)],
        (y - 0.32, 0.64),
        facecolors=col,
        edgecolors="black",
        linewidth=0.4,
        alpha=0.88,
    )

ax.set_yticks(range(len(channels)))
ax.set_yticklabels(channels)
ax.set_xlabel("Tempo do Registro (s)")
ax.set_ylabel("Canal")
ax.set_title("Linha do Tempo das Crises Ictais por Canal Colorida por Status WSS")
ax.grid(True, axis="x", linestyle=":", alpha=0.6)

gantt_legend = [mpatches.Patch(color=c, label=lbl) for lbl, c in gantt_colors.items()]
ax.legend(handles=gantt_legend, loc="upper right", fontsize=8.5)

plt.tight_layout()
save_fig_safe(fig, out_dir / "04_gantt_temporal_crises_wss.png", dpi=300)
plt.close(fig)

print(f"[SUCESSO] Todos os gráficos complementares foram salvos em:\n -> {out_dir.resolve()}")