"""
Cenarios e analises de sensibilidade da unidade M1. Sem interface: tudo devolve DataFrame.

CENARIOS DE C1
  O contactor C1 nao e simulado aqui. Cada cenario e definido por y_CO2 na corrente 1 e pH na corrente 4 e
  precisa de pH5 e CT5, que sao a RESPOSTA do modelo do contactor. Enquanto esses valores nao forem
  informados, `estimar_corrente5` gera valores PROVISORIOS por equilibrio, nao por transferencia de massa.
"""
from __future__ import annotations

import io
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from modelo_m1 import EntradaM1, simular_m1
from quimica_carbonato import especiar, kH_T, na_de_pH_ct

PROVISORIO, CONTACTOR = "Provisório", "Contactor"
COLUNAS = ["Cenário", "yCO2_1 (%)", "pH4", "pH5", "CT5 (mol/m³)", "Q5 (L/h)", "Origem"]
Y_PADRAO, PH4_PADRAO = (5.0, 10.0, 15.0), (12.0, 12.5, 13.0, 13.5)


def estimar_corrente5(y1: float, pH4: float, aproximacao: float = 0.75, T_C: float = 25.0,
                      P_atm: float = 1.0, atividade: bool = False) -> tuple[float, float]:
    """(pH5, CT5 em mol/m3) PROVISORIOS. O Na+ vem de pH4 (corrente 4 sem carbono) e
    CT5 = aproximacao * CT de equilibrio com o gas de entrada de C1."""
    na = na_de_pH_ct(pH4, 0.0, T_C, atividade)
    alvo = kH_T(T_C) * y1 * P_atm
    ct_eq = brentq(lambda ct: especiar(na, 0.0, ct, T_C, atividade)["CO2aq"] - alvo,
                   0.0, 2.0 * na + 2.0 * alvo + 1e-6, xtol=1e-15)
    ct5 = aproximacao * ct_eq
    return float(especiar(na, 0.0, ct5, T_C, atividade)["pH"]), ct5 * 1000.0


def grade_cenarios(ys_pct=Y_PADRAO, pHs4=PH4_PADRAO, Q5_Lh: float = 280.0, aproximacao: float = 0.75,
                   T_C: float = 25.0, atividade: bool = False) -> pd.DataFrame:
    linhas = []
    for y in ys_pct:
        for ph4 in pHs4:
            ph5, ct5 = estimar_corrente5(y / 100.0, ph4, aproximacao, T_C, 1.0, atividade)
            linhas.append([f"{y:g}% CO₂ · pH₄ {ph4:g}", y, ph4, round(ph5, 3), round(ct5, 3), Q5_Lh, PROVISORIO])
    return pd.DataFrame(linhas, columns=COLUNAS)


def ler_cenarios_csv(conteudo: bytes) -> pd.DataFrame:
    """Le CSV com as COLUNAS (Origem e Cenário opcionais). Aceita ',' com ponto ou ';' com virgula decimal."""
    texto = conteudo.decode("utf-8-sig")
    sep = ";" if ";" in texto.splitlines()[0] else ","
    df = pd.read_csv(io.StringIO(texto), sep=sep, decimal="," if sep == ";" and "," in texto else ".")
    df.columns = [str(c).strip() for c in df.columns]
    numericas = COLUNAS[1:6]
    faltam = [c for c in numericas if c not in df.columns]
    if faltam:
        raise ValueError("Colunas ausentes no CSV: " + ", ".join(faltam))
    for c in numericas:
        df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
    if "Origem" not in df.columns:
        df["Origem"] = CONTACTOR
    if "Cenário" not in df.columns:
        df["Cenário"] = [f"{y:g}% CO₂ · pH₄ {p:g}" for y, p in zip(df["yCO2_1 (%)"], df["pH4"])]
    return df[COLUNAS]


def avaliar_cenarios(cen: pd.DataFrame, base: EntradaM1) -> pd.DataFrame:
    """Roda M1 para cada cenario com as condicoes de `base`. Linhas invalidas trazem a mensagem em 'Aviso'."""
    saida = []
    for _, c in cen.iterrows():
        linha = {k: c[k] for k in ("Cenário", "yCO2_1 (%)", "pH4", "pH5", "CT5 (mol/m³)", "Origem")}
        try:
            if pd.isna([c[k] for k in COLUNAS[1:6]]).any():
                raise ValueError("Preencha todos os campos.")
            r = simular_m1(replace(base, pH5=float(c["pH5"]), CT5_molm3=float(c["CT5 (mol/m³)"]),
                                   Q5_Lh=float(c["Q5 (L/h)"]), na5_molL=None))
            na4 = na_de_pH_ct(float(c["pH4"]), 0.0, base.T_C, base.atividade)
            dif = 100.0 * (r.m1["Na5_molL"] / na4 - 1.0)
            linha |= {"HCl (mol/h)": r.m1["nHCl_mol_h"], "HCl (kg/h)": r.m1["mHCl_kg_h"],
                      "Q6 (L/h)": r.m1["Q6_L_h"], "pH7": r.c7.pH, "α₀ corrente 7 (%)": 100 * r.m1["alfa0_7"],
                      "HCl/CO₂ (mol/mol)": r.m1["HCl_por_CO2_captado"], "HCl/Na⁺ (mol/mol)": r.m1["HCl_por_Na"],
                      "CO₂ para o gás (%)": r.gas["recuperacao_pct"], "CO₂ para o gás (kg/h)": r.gas["CO2_kg_h"],
                      "P de bolha (atm)": r.gas["P_bolha_atm"], "α₀ após gás (%)": 100 * r.gas["alfa0_final"],
                      "Desvio de Na⁺ 4→5 (%)": dif,
                      "Aviso": "Na⁺ de pH₅/CT₅ não fecha com pH₄" if abs(dif) > 5 else ""}
        except (ValueError, ZeroDivisionError) as exc:
            linha["Aviso"] = str(exc)
        saida.append(linha)
    return pd.DataFrame(saida)


def curva_titulacao(ent: EntradaM1, n: int = 160) -> pd.DataFrame:
    """pH e especiacao da corrente 7 em funcao da dose de HCl (em % da dose calculada)."""
    x0 = simular_m1(ent).m1["HCl_por_L_corr5_mol"]
    linhas = []
    for f in np.unique(np.append(np.linspace(0.0, 1.25, n), 1.0)):
        c7 = simular_m1(ent, x_HCl=f * x0).c7
        linhas.append({"Dose (%)": 100 * f, "HCl (mol/h)": f * x0 * ent.Q5_Lh, "pH7": c7.pH,
                       "H2CO3*": 100 * c7.alfa("H2CO3*"), "HCO3-": 100 * c7.alfa("HCO3-"),
                       "CO3--": 100 * c7.alfa("CO3--")})
    return pd.DataFrame(linhas)


def erro_dosagem(ent: EntradaM1, erros_pct=(-5, -2, -1, 0, 1, 2, 5)) -> pd.DataFrame:
    """Efeito de um erro na vazao de HCl sobre pH7 e alfa0."""
    x0 = simular_m1(ent).m1["HCl_por_L_corr5_mol"]
    linhas = []
    for e in erros_pct:
        r = simular_m1(ent, x_HCl=x0 * (1 + e / 100.0))
        linhas.append({"Erro na vazão de HCl (%)": e, "pH7": r.c7.pH, "α₀ corrente 7 (%)": 100 * r.m1["alfa0_7"],
                       "CO₂ para o gás (%)": r.gas["recuperacao_pct"]})
    return pd.DataFrame(linhas)


def sensibilidade_meta(ent: EntradaM1, metas=(0.90, 0.95, 0.98, 0.99, 0.995, 0.999)) -> pd.DataFrame:
    linhas = []
    for a in metas:
        r = simular_m1(replace(ent, alvo_alfa0=a))
        linhas.append({"Meta α₀ (%)": 100 * a, "pH7": r.c7.pH, "HCl (mol/h)": r.m1["nHCl_mol_h"],
                       "HCl (kg/h)": r.m1["mHCl_kg_h"], "CO₂ para o gás (%)": r.gas["recuperacao_pct"]})
    return pd.DataFrame(linhas)


def sensibilidade_hcl(ent: EntradaM1, concs=(0.1, 0.25, 0.5, 1.0, 2.0, 6.0, 12.0)) -> pd.DataFrame:
    """Efeito da concentracao da corrente 6 (o que a ED consegue entregar)."""
    linhas = []
    for c in concs:
        r = simular_m1(replace(ent, c_HCl_molL=c))
        linhas.append({"[HCl] (mol/L)": c, "Q6 (L/h)": r.m1["Q6_L_h"], "Q6/Q5 (%)": r.m1["diluicao_pct"],
                       "HCl (kg/h)": r.m1["mHCl_kg_h"], "CT7 (mol/m³)": r.c7.CT,
                       "P de bolha (atm)": r.gas["P_bolha_atm"], "CO₂ para o gás (%)": r.gas["recuperacao_pct"]})
    return pd.DataFrame(linhas)


def sensibilidade_pressao(ent: EntradaM1, Ts=(15.0, 25.0, 40.0), Ps=None) -> pd.DataFrame:
    """CO2 que sairia espontaneamente em funcao da pressao de M1 (mesma corrente 7, varias T)."""
    Ps = np.geomspace(0.1, 10.0, 60) if Ps is None else Ps
    na5 = simular_m1(ent).m1["Na5_molL"]
    linhas = []
    for T in Ts:
        for P in Ps:
            r = simular_m1(replace(ent, T_C=T, P_atm=float(P), modo_gas="espontanea", na5_molL=na5))
            linhas.append({"T (°C)": T, "P (atm)": float(P), "CO₂ para o gás (%)": r.gas["recuperacao_pct"]})
    return pd.DataFrame(linhas)


def comparar_gases(ent: EntradaM1) -> pd.DataFrame:
    """A mesma corrente 7 frente a diferentes fases gasosas."""
    casos = [("Sem gás externo (bolhas de CO₂ úmido)", dict(modo_gas="espontanea")),
             ("CO₂ puro", dict(modo_gas="reservatorio", y_gas=1.0)),
             ("Gás com 10% de CO₂", dict(modo_gas="reservatorio", y_gas=0.10)),
             ("Gás com 1% de CO₂", dict(modo_gas="reservatorio", y_gas=0.01)),
             ("Ar (420 ppm)", dict(modo_gas="reservatorio", y_gas=420e-6))]
    linhas = []
    for nome, k in casos:
        r = simular_m1(replace(ent, base_meta="antes", **k))
        linhas.append({"Fase gasosa": nome, "CO₂ para o gás (%)": r.gas["recuperacao_pct"],
                       "CO₂ para o gás (mol/h)": r.gas["CO2_mol_h"], "CO₂ para o gás (kg/h)": r.gas["CO2_kg_h"],
                       "CO₂ que fica no líquido (mol/m³)": r.c7_eq.CT, "pH final": r.c7_eq.pH,
                       "α₀ final (%)": 100 * r.gas["alfa0_final"]})
    return pd.DataFrame(linhas)


def ideal_vs_davies(ent: EntradaM1, pH4: float | None = None) -> pd.DataFrame:
    """Compara solucao ideal e Davies. Com pH4, o Na+ vem do pH da corrente 4; sem ele, de pH5 e CT5."""
    linhas = []
    for nome, a in (("Ideal", False), ("Davies", True)):
        na = na_de_pH_ct(pH4, 0.0, ent.T_C, a) if pH4 is not None else None
        r = simular_m1(replace(ent, atividade=a, na5_molL=na))
        linhas.append({"Modelo": nome, "Na⁺ na corrente 5 (mol/m³)": r.c5.conc["Na+"], "pH7": r.c7.pH,
                       "HCl (mol/h)": r.m1["nHCl_mol_h"], "HCl (kg/h)": r.m1["mHCl_kg_h"],
                       "CO₂ para o gás (%)": r.gas["recuperacao_pct"]})
    return pd.DataFrame(linhas)
