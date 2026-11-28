import re #  built-in standard library used for working with Regular Expressions
from pathlib import Path
import numpy as np
import pandas as pd


def parse_general_report(txt_path: Path) -> pd.DataFrame:
    """Lê o arquivo comparativo_crises_geral.txt e extrai os dados estruturados."""
    records = []
    current_channel = None

    channel_pattern = re.compile(r"^CANAL:\s*(.+?)\s*\|")
    row_pattern = re.compile(
        r"^(Crise_\d+)\s+"
        r"(Pre-Ictal|Ictal|Pos-Ictal|Transicao\(Pre\+Ictal\))\s+"
        r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+"
        r"([-\d.]+|NaN)\s+([-\d.]+|NaN)\s+([-\d.]+|NaN)\s+"
        r"([-\d.]+|NaN)\s+([-\d.]+|NaN)\s+(Ref|[-\d.]+|NaN)\s+"
        r"(Estacionario na media|Nao-estacionario na media|Caso limitrofe / memoria longa|Amostra insuficiente(?:\s*\(NaN\))?)\s+"
        r"(.+)$"
    )

    with open(txt_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            ch_match = channel_pattern.match(line)
            if ch_match:
                current_channel = ch_match.group(1).strip()
                continue

            row_match = row_pattern.match(line)
            if row_match and current_channel is not None:
                (
                    crise,
                    periodo,
                    inicio_s,
                    fim_s,
                    duracao_s,
                    var_str,
                    adf_stat,
                    adf_p,
                    kpss_stat,
                    kpss_p,
                    levene_p,
                    conc_media,
                    conc_wss,
                ) = row_match.groups()

                records.append(
                    {
                        "Canal": current_channel,
                        "Crise": crise,
                        "Periodo": periodo,
                        "Inicio_s": float(inicio_s),
                        "Fim_s": float(fim_s),
                        "Duracao_s": float(duracao_s),
                        "Variancia": np.nan if var_str == "NaN" else float(var_str),
                        "ADF_Stat": np.nan if adf_stat == "NaN" else float(adf_stat),
                        "ADF_p": np.nan if adf_p == "NaN" else float(adf_p),
                        "KPSS_Stat": np.nan if kpss_stat == "NaN" else float(kpss_stat),
                        "KPSS_p": np.nan if kpss_p == "NaN" else float(kpss_p),
                        "Levene_p": levene_p.strip(),
                        "Conclusao_Media": conc_media.strip(),
                        "Conclusao_WSS": conc_wss.strip(),
                    }
                )

    return pd.DataFrame(records)


def diagnose_physical_trajectory(group: pd.DataFrame) -> str:
    """Interpreta fisicamente a trajetória Pre -> Ictal -> Pos de uma crise."""


    # Organiza os dados por período
    by_period = group.set_index("Periodo") #transforma a coluna 'Periodo' em índice do DataFrame, 
                                           # permitindo acesso direto aos dados de cada período 
                                           # (Pre-Ictal, Ictal, Pos-Ictal) para análise subsequente.

    pre = by_period.loc["Pre-Ictal"] if "Pre-Ictal" in by_period.index else None
    ict = by_period.loc["Ictal"] if "Ictal" in by_period.index else None
    pos = by_period.loc["Pos-Ictal"] if "Pos-Ictal" in by_period.index else None

    if pre is None or ict is None:
        return "Dados incompletos"

    var_pre = pre["Variancia"]
    var_ict = ict["Variancia"]
    var_pos = pos["Variancia"] if pos is not None else np.nan

    # calculo da razão das variâncias 
    ratio_ict = var_ict / var_pre if (np.isfinite(var_pre) and var_pre > 0) else np.nan
    ratio_pos = var_pos / var_pre if (np.isfinite(var_pre) and var_pre > 0 and np.isfinite(var_pos)) else np.nan

    notes = []

    # 1. Qualidade do basal
    if "Ref" in pre["Conclusao_WSS"] and "WSS Estacionario" not in pre["Conclusao_WSS"]:
        notes.append("Basal Pre-Ictal ja instavel/memoria longa (possivel crise proxima anterior)")

    # 2. Dinâmica Ictal
    if ict["Conclusao_WSS"] == "Quebra WSS (Variancia)":
        if np.isfinite(ratio_ict) and ratio_ict > 1.2:
            # registra porcentagem de aumento da variância em relação ao basal 
            # (se o aumento for maior que 20%, considera-se hiper-sincronia ictal clássica; 
            # caso contrário, considera-se uma quebra de variância sutil)
            notes.append(f"Hiper-sincronia ictal classica (+{(ratio_ict - 1)*100:.0f}% var)")
        else:
            notes.append("Quebra de variancia ictal sutil")
    elif ict["Conclusao_WSS"] == "Nao-Estacionario WSS":
        if "memoria longa" in ict["Conclusao_Media"]:
            # distinção entre um ictal associado a memória longa/deriva lenta e um 
            # ictal com não-estacionariedade na média (como ondas lentas ou janelas curtas)
            notes.append("Ictal com deriva lenta / memoria longa (KPSS)")
        else:
            notes.append("Ictal fortemente nao-estacionario na media (onda lenta/janela curta)")
    elif ict["Conclusao_WSS"] == "WSS Estacionario":
        notes.append("Ictal sem quebra estatistica significativa vs basal")

    # 3. Dinâmica Pós-Ictal
    if pos is not None:
        # Avalia a conclusão WSS do período Pós-Ictal e registra observações correspondentes:
        ## WSS Estacionario: recuperação completa no Pós-Ictal
        ## Quebra WSS (Variancia): avalia a razão da variância Pós-Ictal em relação ao basal e 
        #                           registra supressão ou atividade residual elevada
        # Nao-Estacionario WSS: indica transição lenta/memória longa no Pós-Ictal
        
        if pos["Conclusao_WSS"] == "WSS Estacionario":
            notes.append("Recuperacao completa no Pos-Ictal")
        elif pos["Conclusao_WSS"] == "Quebra WSS (Variancia)":
            if np.isfinite(ratio_pos) and ratio_pos < 0.85:
                notes.append(f"Supressao pos-ictal ({ratio_pos:.2f}x var basal)")
            elif np.isfinite(ratio_pos) and ratio_pos > 1.15:
                notes.append(f"Atividade residual elevada no Pos-Ictal ({ratio_pos:.2f}x var basal)")
            else:
                notes.append("Alteracao de dispersao no Pos-Ictal")
        elif pos["Conclusao_WSS"] == "Nao-Estacionario WSS":
            notes.append("Pos-Ictal em transicao lenta / memoria longa")

    return " | ".join(notes)


def generate_organized_report(input_txt: Path, output_txt: Path, output_csv: Path):
    df = parse_general_report(input_txt)
    if df.empty:
        raise ValueError("Nenhum registro válido encontrado no relatório geral.")

    # Salva CSV completo para análises futuras
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    period_order = ["Pre-Ictal", "Ictal", "Pos-Ictal", "Transicao(Pre+Ictal)"]

    with open(output_txt, "w", encoding="utf-8") as out:
        out.write("ORGANIZACAO INTERPRETATIVA DE ESTACIONARIEDADE WSS POR CANAL E CRISE\n")
        out.write("=" * 130 + "\n\n")

        # 1. Panorama Global
        out.write("1. PANORAMA GERAL DE QUEBRA DE ESTACIONARIEDADE (TODOS OS CANAIS)\n")
        out.write("-" * 130 + "\n")
        global_ct = pd.crosstab(df["Periodo"], df["Conclusao_WSS"], margins=True)
        global_ct = global_ct.reindex([p for p in period_order if p in global_ct.index] + ["All"])
        out.write(global_ct.to_string() + "\n\n")

        # 2. Resumo por Canal
        out.write("2. TAXA DE QUEBRA WSS NO PERIODO ICTAL E POS-ICTAL POR CANAL\n")
        out.write("-" * 130 + "\n")
        channel_summary = []
        for canal, df_ch in df.groupby("Canal", sort=False):
            n_crises = df_ch["Crise"].nunique()
            ict_df = df_ch[df_ch["Periodo"] == "Ictal"]
            pos_df = df_ch[df_ch["Periodo"] == "Pos-Ictal"]

            n_ict_quebra_var = (ict_df["Conclusao_WSS"] == "Quebra WSS (Variancia)").sum()
            n_ict_nao_est = (ict_df["Conclusao_WSS"] == "Nao-Estacionario WSS").sum()
            n_ict_est = (ict_df["Conclusao_WSS"] == "WSS Estacionario").sum()
            n_pos_est = (pos_df["Conclusao_WSS"] == "WSS Estacionario").sum()

            # Razão mediana de variância Ictal / Pre-Ictal
            piv_var = df_ch.pivot(index="Crise", columns="Periodo", values="Variancia")
            ganho_var = (piv_var["Ictal"] / piv_var["Pre-Ictal"]).median()

            channel_summary.append(
                {
                    "Canal": canal,
                    "Total_Crises": n_crises,
                    "Ictal_Quebra_Var": f"{n_ict_quebra_var} ({100*n_ict_quebra_var/n_crises:.0f}%)",
                    "Ictal_Nao_Est_WSS": f"{n_ict_nao_est} ({100*n_ict_nao_est/n_crises:.0f}%)",
                    "Ictal_WSS_Estac": f"{n_ict_est} ({100*n_ict_est/n_crises:.0f}%)",
                    "PosIctal_Recupera_WSS": f"{n_pos_est} ({100*n_pos_est/n_crises:.0f}%)",
                    "Ganho_Var_Mediano(Ict/Pre)": f"{ganho_var:.2f}x",
                }
            )

        df_summary = pd.DataFrame(channel_summary)
        out.write(df_summary.to_string(index=False) + "\n\n")

        # 3. Detalhamento Crise a Crise por Canal
        out.write("3. MATRIZ DETALHADA POR CANAL E POR CRISE (TRAJETORIA WSS E INTERPRETACAO FISICA)\n")
        out.write("=" * 130 + "\n")

        for canal, df_ch in df.groupby("Canal", sort=False):
            out.write(f"\n>>> {canal} (Total: {df_ch['Crise'].nunique()} crises)\n")
            out.write("-" * 130 + "\n")

            rows_crise = []
            for crise, df_cr in df_ch.groupby("Crise", sort=False):
                by_p = df_cr.set_index("Periodo")
                t_ini = by_p.loc["Ictal", "Inicio_s"] if "Ictal" in by_p.index else np.nan
                t_fim = by_p.loc["Ictal", "Fim_s"] if "Ictal" in by_p.index else np.nan
                dur = by_p.loc["Ictal", "Duracao_s"] if "Ictal" in by_p.index else np.nan

                v_pre = by_p.loc["Pre-Ictal", "Variancia"] if "Pre-Ictal" in by_p.index else np.nan
                v_ict = by_p.loc["Ictal", "Variancia"] if "Ictal" in by_p.index else np.nan
                v_pos = by_p.loc["Pos-Ictal", "Variancia"] if "Pos-Ictal" in by_p.index else np.nan

                rows_crise.append(
                    {
                        "Crise": crise,
                        "Ictal_s": f"{t_ini:.1f}-{t_fim:.1f} ({dur:.1f}s)",
                        "Var(Pre|Ict|Pos)": f"{v_pre:.2f} | {v_ict:.2f} | {v_pos:.2f}",
                        "Pre-Ictal": by_p.loc["Pre-Ictal", "Conclusao_WSS"] if "Pre-Ictal" in by_p.index else "-",
                        "Ictal": by_p.loc["Ictal", "Conclusao_WSS"] if "Ictal" in by_p.index else "-",
                        "Pos-Ictal": by_p.loc["Pos-Ictal", "Conclusao_WSS"] if "Pos-Ictal" in by_p.index else "-",
                        "Transicao": by_p.loc["Transicao(Pre+Ictal)", "Conclusao_WSS"] if "Transicao(Pre+Ictal)" in by_p.index else "-",
                        "Diagnostico_Fisico": diagnose_physical_trajectory(df_cr),
                    }
                )

            df_crises_canal = pd.DataFrame(rows_crise)
            out.write(df_crises_canal.to_string(index=False) + "\n")

    print(f"[SUCESSO] Resumo interpretativo salvo em: {output_txt.resolve()}")
    print(f"[SUCESSO] Tabela CSV salva em: {output_csv.resolve()}")


if __name__ == "__main__":
    # Ajuste o caminho para a pasta onde está o seu comparativo_crises_geral.txt
    base_dir = Path(
        r"C:\Users\Aishã Yasmim\Desktop\MESTRADO ENG ELETRICA\eeg mice data\Seizure Attractor\animal_10_2023-04-27_20-42-08_kainic_periodic\relatorios_comparativos_crises"
    )
    input_file = base_dir / "comparativo_crises_geral.txt"
    output_summary_file = base_dir / "resumo_interpretativo_wss.txt"
    output_csv_file = base_dir / "tabela_consolidada_wss.csv"

    generate_organized_report(input_file, output_summary_file, output_csv_file)