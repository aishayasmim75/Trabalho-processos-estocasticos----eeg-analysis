import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base_dir = Path(
    r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic\relatorios_comparativos_crises"
)
csv_path = base_dir / "tabela_consolidada_wss.csv"

out_dir_21 = base_dir / "graf_wss" / "sim_2_1"
out_dir_22 = base_dir / "graf_wss" / "sim_2_2"
out_dir_21.mkdir(parents=True, exist_ok=True)
out_dir_22.mkdir(parents=True, exist_ok=True)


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

# Extrai uma linha por (Canal, Crise) para o período Ictal
df_ict = df[df["Periodo"] == "Ictal"].copy()
df_ict["Inicio_s"] = pd.to_numeric(df_ict["Inicio_s"], errors="coerce")
df_ict["Fim_s"] = pd.to_numeric(df_ict["Fim_s"], errors="coerce")
df_ict = df_ict.dropna(subset=["Inicio_s", "Fim_s"]).sort_values(["Inicio_s", "Canal"]).reset_index(drop=True)


def find_simultaneous_groups(ict_df: pd.DataFrame, tol_s: float = 0.0):
    """
    Agrupa eventos ictais de canais distintos que se sobrepõem no tempo.
    Dois eventos [s1, e1] e [s2, e2] se sobrepõem se s1 <= e2 + tol_s e s2 <= e1 + tol_s.
    """
    #  também da pra interpretar essa função como uma modelagem dos eventos ictais
    # como um GRAFO → cada evento detectado como um nó (0 até n-1)
    # Existe uma 'aresta' entre dois nós se eles pertenem a canais diferentes
    ## mas seus intervalos de tempo se sobrepõem (dentro de uma tolerância tol_s)

    # A função então usa essa modelagem para encontrar as componentes conexas do grafo
    ## para retornar uma lista com registros completos dos eventos simultaneos


    events = ict_df.to_dict("records") # transforma o dataframe de crises em uma   
                                        # lista de dicionáR ios 
    n = len(events)
    adj = {i: set() for i in range(n)} #cria a lista de adjacência do grafo
                                        # cada índice de evento i é associado com os 
                                        # índices dos eventos j que se sobrepõem a i

    for i in range(n):
        for j in range(i + 1, n):
            if events[i]["Canal"] == events[j]["Canal"]:
                continue
            s1, e1 = events[i]["Inicio_s"], events[i]["Fim_s"]
            s2, e2 = events[j]["Inicio_s"], events[j]["Fim_s"]
            if (s1 <= e2 + tol_s) and (s2 <= e1 + tol_s): # conexão bidirecional
                adj[i].add(j)
                adj[j].add(i)

    visited = set() #vai ser o conjunto de eventos 'já visitados'
    groups = [] #vai formar a lista final 

    # DFS: Depth-First Search → busca em profundidade
        # algoritmo clássico para percorrer ou buscar elementos em um grafo
        # ideia central: explorar o máximo possível ao longo de cada ramificação antes de retroceder

    for i in range(n):
        if i in visited or len(adj[i]) == 0:
            continue # pula se i já pertence a algum grupo descoberto antes ou se 
                     # não tem sobreposição com nenhum outro canal
        comp = []
        stack = [i] # LIFO structure → Last in, First Out
        visited.add(i)

        while stack: # começa com stack contendo apenas o nó inicial i, e vai explorando os vizinhos
            curr = stack.pop() # retira o último elemento da pilha (nó atual)
            comp.append(events[curr]) # adiciona o evento atual à componente conexa
            for nxt in adj[curr]: # olha todos os vizinhos do nó atual conectados a curr em adj[curr]
                if nxt not in visited: # se o vizinho ainda não foi visitado, marca como visitado e adiciona à pilha
                    visited.add(nxt)
                    stack.append(nxt)
            # repete o processo até que todos os nós conectados a i sejam visitados, formando uma componente conexa
        
        comp = sorted(comp, key=lambda x: (x["Inicio_s"], x["Canal"])) #ordenação cronológica
        groups.append(comp)

    return groups


sim_groups = find_simultaneous_groups(df_ict, tol_s=0.0)
print(f"[INFO] {len(sim_groups)} grupo(s) de crises simultâneas entre ≥ 2 canais encontrado(s).")

# ==============================================================================
# QUESTÃO 2.1: Gráfico de crises simultâneas entre mais de um canal
# ==============================================================================
channels_all = list(df["Canal"].unique())
ch_to_y = {ch: idx for idx, ch in enumerate(channels_all)}

sim_pairs = set()
for grp in sim_groups:
    for ev in grp:
        sim_pairs.add((ev["Canal"], ev["Crise"]))

fig, ax = plt.subplots(figsize=(13, max(5, 0.45 * len(channels_all))))

for _, row in df_ict.iterrows():
    ch = row["Canal"]
    crise = row["Crise"]
    t0, t1 = row["Inicio_s"], row["Fim_s"]
    dur = max(t1 - t0, 0.2)
    y = ch_to_y[ch]
    is_sim = (ch, crise) in sim_pairs

    ax.broken_barh(
        [(t0, dur)],
        (y - 0.32, 0.64),
        facecolors="tab:red" if is_sim else "lightgray",
        edgecolors="darkred" if is_sim else "dimgray",
        linewidth=0.8 if is_sim else 0.5,
        alpha=0.85 if is_sim else 0.65,
    )

for grp in sim_groups:
    g_start = min(ev["Inicio_s"] for ev in grp)
    g_end = max(ev["Fim_s"] for ev in grp)
    ax.axvspan(g_start, g_end, color="gold", alpha=0.18, zorder=0)

ax.set_yticks(range(len(channels_all)))
ax.set_yticklabels(channels_all)
ax.set_xlabel("Tempo (s)")
ax.set_ylabel("Canal")
ax.set_title(f"Crises Simultâneas entre Canais ({len(sim_groups)} grupos coincidentes detectados)")
ax.grid(True, axis="x", linestyle=":", alpha=0.6)

legend_handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor="tab:red", edgecolor="darkred", alpha=0.85, label="Crise simultânea (≥ 2 canais)"),
    plt.Rectangle((0, 0), 1, 1, facecolor="lightgray", edgecolor="dimgray", alpha=0.65, label="Crise isolada no período"),
    plt.Rectangle((0, 0), 1, 1, facecolor="gold", alpha=0.25, label="Janela de coincidência temporal"),
]
ax.legend(handles=legend_handles, loc="upper right")

plt.tight_layout()
save_fig_safe(fig, out_dir_21 / "crises_simultaneas.png", dpi=300)
plt.close(fig)

# ==============================================================================
# QUESTÃO 2.2: Trajetória de variância BRUTA e RELATIVA nas crises simultâneas
# ==============================================================================
phases = ["Pre-Ictal", "Ictal", "Pos-Ictal"]
df_main = df[df["Periodo"].isin(phases)].copy()

for grp_idx, grp in enumerate(sim_groups, start=1):
    g_start = min(ev["Inicio_s"] for ev in grp)
    g_end = max(ev["Fim_s"] for ev in grp)

    fig, (ax_raw, ax_rel) = plt.subplots(1, 2, figsize=(14.5, 5.4), sharex=True)

    for ev in grp:
        canal = ev["Canal"]
        crise = ev["Crise"]
        sub = df_main[(df_main["Canal"] == canal) & (df_main["Crise"] == crise)].set_index("Periodo")

        vals_raw = [sub.loc[p, "Variancia"] if p in sub.index else np.nan for p in phases]
        var_pre = vals_raw[0]
        if np.isfinite(var_pre) and var_pre > 0:
            vals_rel = [v / var_pre if np.isfinite(v) else np.nan for v in vals_raw]
        else:
            vals_rel = [np.nan] * len(phases)

        wss_ict = sub.loc["Ictal", "Conclusao_WSS"] if "Ictal" in sub.index else ""
        lbl = f"{canal} — {crise} [{ev['Inicio_s']:.1f}s–{ev['Fim_s']:.1f}s] ({wss_ict})"

        # Painel 1: Variância Bruta
        line_raw, = ax_raw.plot(phases, vals_raw, marker="o", linewidth=2.2, label=lbl)

        # Painel 2: Variância Relativa ao Pre-Ictal (mantendo a mesma cor do canal)
        ax_rel.plot(phases, vals_rel, marker="s", linewidth=2.2, color=line_raw.get_color(), label=lbl)

    ax_raw.set_title("Variância Bruta")
    ax_raw.set_ylabel("Variância do Segmento")
    ax_raw.set_xlabel("Fase da Crise")
    ax_raw.grid(True, linestyle=":", alpha=0.6)

    ax_rel.axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="Referência Basal (1.0x)")
    ax_rel.set_title("Variância Relativa (Var / Var_Pre-Ictal)")
    ax_rel.set_ylabel("Razão de Variância (× Pre-Ictal)")
    ax_rel.set_xlabel("Fase da Crise")
    ax_rel.grid(True, linestyle=":", alpha=0.6)
    ax_rel.legend(loc="best", fontsize=8)

    fig.suptitle(f"Grupo Simultâneo #{grp_idx} [{g_start:.1f}s – {g_end:.1f}s] | Trajetória de Variância Bruta e Relativa", fontsize=12)
    plt.tight_layout()
    save_fig_safe(fig, out_dir_22 / f"sim_{grp_idx:02d}_{g_start:.0f}s.png", dpi=300)
    plt.close(fig)


print(f"[SUCESSO] Gráfico da Simultaneidade de Crises salvo em: {out_dir_21.resolve()}")
print(f"[SUCESSO] Gráficos da Comparação de Variância salvos em: {out_dir_22.resolve()}")