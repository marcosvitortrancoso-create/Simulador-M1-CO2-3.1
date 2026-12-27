"""
Modelo da unidade M1 (tanque de acidificacao).

    C1 --(5)--> M1 --(7)--> C2        corrente 6 = HCl vindo da eletrodialise (ED)
                 ^ (6)

ORGANIZACAO
  simular_m1(EntradaM1) -> ResultadoM1   ponto de entrada unico, usado pela interface e pelas analises.
  m1_acidificar(...)                     menor vazao de HCl que leva alfa0 (H2CO3*) da corrente 7 ao alvo.
  recuperacao_*(...)                     quanto CO2 iria para o gas pelo equilibrio (Henry + balanco de carga).
  verificar_conservacao(...)             residuos de C, Na, Cl, carga e Henry.
  As funcoes da versao anterior foram mantidas com a mesma assinatura e as mesmas chaves.

FASE GASOSA (tres hipoteses)
  espontanea   : M1 na pressao P, sem gas externo. Se P_CO2,eq + P_H2O > P formam-se bolhas de CO2 umido.
  reservatorio : contato com gas de composicao fixa y (volume infinito).
  finito       : contato com uma vazao G de gas, balanco de CO2 nas duas fases.

HIPOTESES
  * Mistura perfeita, isotermica, reacoes acido-base instantaneas, volumes aditivos.
  * Ions fortes: Na+ (NaOH) e Cl- (HCl). H2CO3* = CO2(aq) + H2CO3.
  * CO2(aq) com coeficiente de atividade 1 (sem salting-out).
  * Os valores de fase gasosa sao LIMITES TERMODINAMICOS; a taxa real depende de transferencia de massa.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from quimica_carbonato import (DH_CO3_HCO3, DH_DEGASAGEM, DH_HCO3_CO2, DH_NEUTRALIZACAO, M_CO2, M_HCL,
                               alfas_de_pH, capacidade_tamponante, constantes, especiar, gamma_davies,
                               kH_T, na_de_pH_ct, pressao_vapor_agua, pH_para_alfa0 as _pH_alfa0)

Y_AR = 420e-6          # CO2 no ar ambiente (fracao molar)
GAS_PADRAO = {"Ar atmosférico (420 ppm)": Y_AR, "Baixo CO₂ (1%)": 0.01,
              "CO₂ intermediário (10%)": 0.10, "CO₂ puro (100%)": 1.0}


def naoh_para_pH(pH_alvo: float) -> float:
    """[NaOH] (mol/L) que produz um dado pH (ideal): [OH-] = 10^(pH-14)."""
    return float(10.0 ** (pH_alvo - 14.0))


# --------------------------------------------------------------------------- #
# Auxiliares compativeis com a versao anterior
# --------------------------------------------------------------------------- #
def alfas_pH(pH, T_C: float = 25.0):
    return alfas_de_pH(pH, T_C)


def pH_para_alfa0(alvo: float, T_C: float = 25.0, atividade: bool = False, I: float = 0.0) -> float:
    return _pH_alfa0(alvo, T_C, I, atividade)


def carga_liquida(pH: float, CT_molL: float, T_C: float = 25.0, atividade: bool = False) -> float:
    """[Na+]-[Cl-] (mol/L) exigido pelo balanco de carga para pH e CT dados."""
    return na_de_pH_ct(pH, CT_molL, T_C, atividade)


def pH_da_carga(net_molL: float, CT_molL: float, T_C: float = 25.0) -> float:
    """pH (solucao ideal) dado [Na+]-[Cl-] (pode ser negativo = excesso de acido)."""
    return especiar(net_molL, 0.0, CT_molL, T_C, False)["pH"]


# --------------------------------------------------------------------------- #
# Corrente 5
# --------------------------------------------------------------------------- #
def descrever_corrente5(pH5: float, CT5_molm3: float, Q5_m3s: float, T_C: float = 25.0,
                        atividade: bool = False, na_naoh_molL: float | None = None) -> dict:
    """Composicao da corrente 5 (antes de M1). Na+ vem do balanco de carga (pH5, CT5); se a NaOH
    efetivamente introduzida for informada, devolve tambem a diferenca (conservacao de Na)."""
    ct = CT5_molm3 / 1000.0
    na = na_de_pH_ct(pH5, ct, T_C, atividade)
    e = especiar(na, 0.0, ct, T_C, atividade)
    I = e["I"]
    d = dict(pH=e["pH"], CT_molm3=CT5_molm3, Na_molL=na, alcalinidade_eq_m3=na * 1000.0,
             H2CO3_molm3=e["CO2aq"] * 1000, HCO3_molm3=e["HCO3"] * 1000, CO3_molm3=e["CO3"] * 1000,
             OH_molm3=e["OH"] * 1000, a0=e["a0"], a1=e["a1"], a2=e["a2"], I_molL=I,
             tampao_mol_m3_pH=float(capacidade_tamponante(e["pH"], ct, T_C, I, atividade)) * 1000.0,
             Q_L_h=Q5_m3s * 3.6e6, CO2_carbono_mol_s=CT5_molm3 * Q5_m3s)
    if na_naoh_molL is not None:
        d["Na_NaOH_molL"] = na_naoh_molL
        d["dif_rel_Na"] = (na - na_naoh_molL) / na_naoh_molL if na_naoh_molL else float("nan")
    return d


# --------------------------------------------------------------------------- #
# M1 - demanda minima de HCl
# --------------------------------------------------------------------------- #
def _hcl_por_litro(na5: float, ct5: float, alvo: float, c_HCl: float, T_C: float, atividade: bool) -> float:
    """mol de HCl por litro de corrente 5 para alfa0 = alvo na corrente 7 (solucao explicita).
    alfa0 fixa a atividade de H+ (equacao do 2o grau); o balanco de carga, com a diluicao pela
    corrente 6, da a dose. Com Davies, itera-se apenas na forca ionica."""
    K1, K2, KW = constantes(T_C)
    r = (1.0 - alvo) / alvo                     # (HCO3 + CO3) / H2CO3*
    I = na5 if atividade else 0.0
    for _ in range(200):
        g1, g2 = (gamma_davies(1, I, T_C), gamma_davies(2, I, T_C)) if atividade else (1.0, 1.0)
        b, c = K1 / g1, K1 * K2 / g2
        h = (b + np.sqrt(b * b + 4.0 * r * c)) / (2.0 * r)
        a1, a2 = alvo * b / h, alvo * c / h ** 2
        livre = (h - KW / h) / g1               # [H+] - [OH-]
        if c_HCl <= livre:
            raise ValueError("HCl diluído demais: nem HCl em excesso leva a corrente 7 à meta de α₀.")
        x = (na5 - ct5 * (a1 + 2.0 * a2) + livre) / (1.0 - livre / c_HCl)
        if not atividade:
            break
        V = 1.0 + x / c_HCl
        I_new = 0.5 * ((na5 + x + ct5 * (a1 + 4.0 * a2)) / V + (h + KW / h) / g1)
        if abs(I_new - I) < 1e-14:
            break
        I = I_new
    return float(max(x, 0.0))


def m1_acidificar(pH5: float, CT5_molm3: float, Q5_m3s: float, alvo_alfa0: float = 0.99,
                  c_HCl_molL: float = 1.0, T_C: float = 25.0, atividade: bool = False,
                  co2_captado_mol_s: float | None = None, na5_molL: float | None = None,
                  x_HCl: float | None = None) -> dict:
    """Menor n_HCl (corrente 6, HCl de concentracao c_HCl) que leva a corrente 7 a alfa0 >= alvo."""
    if c_HCl_molL <= 0:
        raise ValueError("c_HCl deve ser > 0")
    ct5 = CT5_molm3 / 1000.0
    na5 = na5_molL if na5_molL is not None else na_de_pH_ct(pH5, ct5, T_C, atividade)
    e5 = especiar(na5, 0.0, ct5, T_C, atividade)

    ja = e5["a0"] >= alvo_alfa0
    x = 0.0 if ja else _hcl_por_litro(na5, ct5, alvo_alfa0, c_HCl_molL, T_C, atividade)
    if x_HCl is not None:                       # dose imposta (titulacao, erro de dosagem)
        x = x_HCl
    V = 1.0 + x / c_HCl_molL                    # litros de corrente 7 por litro de corrente 5
    e7 = especiar(na5 / V, x / V, ct5 / V, T_C, atividade)

    Q5 = Q5_m3s * 1000.0                        # L/s
    nHCl = x * Q5                               # mol/s
    Q6 = nHCl / c_HCl_molL                      # L/s
    Q7 = Q5 * V                                 # L/s
    captado = co2_captado_mol_s if co2_captado_mol_s is not None else CT5_molm3 * Q5_m3s
    return dict(
        pH5=pH5, CT5_molm3=CT5_molm3, Na5_molL=na5, alvo_alfa0=alvo_alfa0, c_HCl_molL=c_HCl_molL,
        pH_alvo=pH_para_alfa0(alvo_alfa0, T_C, atividade, e7["I"]),
        nHCl_mol_s=nHCl, mHCl_g_s=nHCl * M_HCL, mHCl_kg_h=nHCl * M_HCL * 3.6,
        HCl_por_L_corr5_mol=x, Q6_L_h=Q6 * 3600.0, Q7_L_h=Q7 * 3600.0, diluicao_pct=Q6 / Q5 * 100.0,
        pH7=e7["pH"], alfa0_7=e7["a0"], alfa1_7=e7["a1"], alfa2_7=e7["a2"],
        CT7_molm3=e7["ct"] * 1000.0, CO2aq7_molm3=e7["CO2aq"] * 1000.0, Cl7_molL=e7["cl"], Na7_molL=e7["na"],
        forca_ionica_M=e7["I"], ja_acido=bool(ja), alfa0_5=e5["a0"], T_C=T_C, atividade=atividade,
        HCl_por_CO2_captado=(nHCl / captado) if captado > 0 else float("inf"),
    )


def hcl_forma_fechada_ideal(pH5, CT5_molm3, Q5_m3s, alvo=0.99, c_HCl=1.0, T_C=25.0) -> float:
    """Verificacao analitica (solucao ideal): mol/s de HCl pela forma fechada do balanco de carga."""
    K1, K2, KW = constantes(T_C)
    ct, na = CT5_molm3 / 1000.0, na_de_pH_ct(pH5, CT5_molm3 / 1000.0, T_C)
    r = (1 - alvo) / alvo
    H = (K1 + np.sqrt(K1 ** 2 + 4 * r * K1 * K2)) / (2 * r)
    a0, a1, a2 = alfas_de_pH(-np.log10(H), T_C)
    dH = H - KW / H
    return max((na - ct * (a1 + 2 * a2) + dH) / (1 - dH / c_HCl), 0.0) * Q5_m3s * 1000.0


# --------------------------------------------------------------------------- #
# Recuperacao de CO2 (equilibrio termodinamico)
# --------------------------------------------------------------------------- #
def _estado7(m1: dict):
    return m1["Na7_molL"], m1["Cl7_molL"], m1["CT7_molm3"] / 1000.0, m1["Q7_L_h"] / 3600.0   # mol/L, L/s


def recuperacao_reservatorio(m1: dict, y_gas: float, P_atm: float = 1.0, T_C: float | None = None,
                             atividade: bool | None = None, kH25: float = 0.034) -> dict:
    """MODELO (a): equilibrio com reservatorio gasoso infinito de composicao y_gas a P_atm.
    [CO2(aq)]_eq = kH(T) * y_gas * P.  Flash fechado em carga (Na+, Cl- fixos)."""
    T_C = m1["T_C"] if T_C is None else T_C
    atv = m1["atividade"] if atividade is None else atividade
    na, cl, ct7, Q7 = _estado7(m1)
    kH = kH_T(T_C, kH25)
    Csat = kH * y_gas * P_atm
    co2 = lambda ct: especiar(na, cl, ct, T_C, atv)["CO2aq"]
    co2_7 = co2(ct7)
    if co2_7 <= Csat:
        ct_eq, frac = ct7, 0.0
    elif Csat <= 0.0:
        ct_eq, frac = 0.0, 1.0
    else:
        ct_eq = brentq(lambda c: co2(c) - Csat, 0.0, ct7, xtol=1e-16)
        frac = 1.0 - ct_eq / ct7
    return dict(modelo="reservatório", y_gas=y_gas, P_atm=P_atm, T_C=T_C,
                CO2aq7_molm3=co2_7 * 1000.0, P_eq_atm=co2_7 / kH, Csat_molm3=Csat * 1000.0,
                frac_degasada=frac, recuperacao_pct=frac * 100.0,
                liberavel_mol_s=(ct7 - ct_eq) * Q7, remanescente_mol_s=ct_eq * Q7,
                dissolvido_mol_s=ct7 * Q7, CT_eq_molm3=ct_eq * 1000.0,
                pH_eq=especiar(na, cl, ct_eq, T_C, atv)["pH"] if ct_eq > 0 else float("nan"))


def recuperacao_espontanea(m1: dict, P_atm: float = 1.0) -> dict:
    """Degasagem sem gas externo: a bolha formada em M1 e CO2 + vapor d'agua, y_CO2 = 1 - P_H2O/P."""
    Pw = pressao_vapor_agua(m1["T_C"])
    if P_atm <= Pw:
        raise ValueError("Pressão abaixo da pressão de vapor da água: a solução ferveria.")
    r = recuperacao_reservatorio(m1, 1.0 - Pw / P_atm, P_atm)
    r["modelo"] = "espontânea"
    return r


def recuperacao_gas_finito(m1: dict, G_gas_mol_s: float, y_in_gas: float, P_atm: float = 1.0,
                           T_C: float | None = None, atividade: bool | None = None,
                           kH25: float = 0.034) -> dict:
    """MODELO (b): equilibrio em um estagio com balanco de CO2 nas duas fases.
       CO2 sai do liquido: R = Q7 (CT7 - CT_liq);  gas de saida: y_out = (G*y_in + R)/(G + R);
       equilibrio: [CO2(aq)](CT_liq) = kH * y_out * P.  (inerte do gas conservado)"""
    T_C = m1["T_C"] if T_C is None else T_C
    atv = m1["atividade"] if atividade is None else atividade
    na, cl, ct7, Q7 = _estado7(m1)
    kH = kH_T(T_C, kH25)

    def y_out(ct):
        R = Q7 * (ct7 - ct)
        return (G_gas_mol_s * y_in_gas + R) / (G_gas_mol_s + R)

    h = lambda ct: especiar(na, cl, ct, T_C, atv)["CO2aq"] - kH * P_atm * y_out(ct)
    if h(ct7) <= 0.0:                       # gas ja mais concentrado que o equilibrio do liquido
        ct_eq = ct7
    else:
        ct_eq = brentq(h, 0.0, ct7, xtol=1e-16)
    R = Q7 * (ct7 - ct_eq)
    return dict(modelo="gás finito", G_gas_mol_s=G_gas_mol_s, y_in_gas=y_in_gas, P_atm=P_atm, T_C=T_C,
                liberavel_mol_s=R, remanescente_mol_s=Q7 * ct_eq, dissolvido_mol_s=Q7 * ct7,
                recuperacao_pct=R / (Q7 * ct7) * 100.0 if ct7 > 0 else 0.0, y_gas_saida=float(y_out(ct_eq)),
                CT_eq_molm3=ct_eq * 1000.0, CO2aq_eq_molm3=especiar(na, cl, ct_eq, T_C, atv)["CO2aq"] * 1000.0,
                pH_eq=especiar(na, cl, ct_eq, T_C, atv)["pH"] if ct_eq > 0 else float("nan"),
                G_gas_saida_mol_s=G_gas_mol_s + R, L_sobre_G=(Q7 / G_gas_mol_s) if G_gas_mol_s else float("inf"))


def degasagem(res_m1: dict, y_gas: float, P_atm: float = 1.0, T_C: float = 25.0, kH25: float = 0.034) -> dict:
    """Interface da versao anterior (reservatorio infinito)."""
    r = recuperacao_reservatorio(res_m1, y_gas, P_atm, T_C, None, kH25)
    return dict(frac_degasada=r["frac_degasada"], Csat_molm3=r["Csat_molm3"], P_eq_atm=r["P_eq_atm"],
                CT_eq_molm3=r["CT_eq_molm3"], pH_eq=r["pH_eq"])


# --------------------------------------------------------------------------- #
# Conservacao e consistencia
# --------------------------------------------------------------------------- #
def verificar_conservacao(m1: dict, rec_finito: dict | None = None) -> dict:
    """Residuos (devem ser ~0). Unidades: mol/s (balancos) ou mol/L (carga)."""
    na7, cl7, ct7, Q7 = _estado7(m1)
    Q5 = m1["Q7_L_h"] / 3600.0 - m1["Q6_L_h"] / 3600.0
    e7 = especiar(na7, cl7, ct7, m1["T_C"], m1["atividade"])
    out = dict(
        carbono_5_7=ct7 * Q7 - m1["CT5_molm3"] / 1000.0 * Q5,
        sodio_5_7=na7 * Q7 - m1["Na5_molL"] * Q5,
        cloreto_HCl_7=cl7 * Q7 - m1["nHCl_mol_s"],
        eletroneutralidade_molL=na7 + e7["H"] - cl7 - e7["OH"] - e7["HCO3"] - 2 * e7["CO3"],
        soma_alfas=m1["alfa0_7"] + m1["alfa1_7"] + m1["alfa2_7"] - 1.0,
        massa_vs_molar_g_s=m1["mHCl_g_s"] - m1["nHCl_mol_s"] * M_HCL,
        pH7_consistente=m1["pH7"] - e7["pH"],
    )
    if rec_finito is not None:
        kH = kH_T(rec_finito["T_C"])
        out["carbono_entre_fases"] = (rec_finito["liberavel_mol_s"] + rec_finito["remanescente_mol_s"]
                                      - rec_finito["dissolvido_mol_s"])
        out["henry_finito"] = (rec_finito["CO2aq_eq_molm3"] / 1000.0
                               - kH * rec_finito["P_atm"] * rec_finito["y_gas_saida"]) if rec_finito["liberavel_mol_s"] > 0 else 0.0
        out["carbono_gas"] = (rec_finito["G_gas_saida_mol_s"] * rec_finito["y_gas_saida"]
                              - rec_finito["G_gas_mol_s"] * rec_finito["y_in_gas"] - rec_finito["liberavel_mol_s"])
    return out


# --------------------------------------------------------------------------- #
# Simulacao completa de M1
# --------------------------------------------------------------------------- #
MODOS_GAS = ("espontanea", "reservatorio", "finito")
MASSAS = {"H2CO3*": M_CO2, "HCO3-": 61.017, "CO3--": 60.009, "Na+": 22.990, "Cl-": 35.453,
          "H+": 1.008, "OH-": 17.007}         # g/mol (H2CO3* contado como CO2)


@dataclass(frozen=True)
class EntradaM1:
    pH5: float
    CT5_molm3: float
    Q5_Lh: float
    T_C: float = 25.0
    P_atm: float = 1.0
    alvo_alfa0: float = 0.99
    base_meta: str = "antes"            # "antes" ou "depois" da degasagem
    c_HCl_molL: float = 1.0
    atividade: bool = False
    na5_molL: float | None = None       # None: calculado pelo balanco de carga (pH5, CT5)
    modo_gas: str = "espontanea"
    y_gas: float = 0.10                 # CO2 no gas de contato (reservatorio e finito)
    G_gas_mol_s: float = 1e-3           # vazao de gas (finito)


@dataclass(frozen=True)
class Corrente:
    """Corrente liquida: condicoes + concentracoes (mol/m3)."""
    nome: str
    pH: float
    Q_Lh: float
    T_C: float
    conc: dict = field(default_factory=dict)

    @property
    def CT(self) -> float:
        return sum(self.conc.get(k, 0.0) for k in ("H2CO3*", "HCO3-", "CO3--"))

    def alfa(self, especie: str) -> float:
        return self.conc.get(especie, 0.0) / self.CT if self.CT > 0 else float("nan")

    def tabela(self) -> pd.DataFrame:
        linhas = []
        for sp, c in self.conc.items():
            n = c * self.Q_Lh / 1000.0
            carbono = sp in ("H2CO3*", "HCO3-", "CO3--") and self.CT > 0
            linhas.append({"Espécie": sp, "mol/m³": c, "mol/h": n, "kg/h": n * MASSAS[sp] / 1000.0,
                           "% do carbono": 100.0 * self.alfa(sp) if carbono else np.nan})
        return pd.DataFrame(linhas)


@dataclass(frozen=True)
class ResultadoM1:
    entrada: EntradaM1
    c5: Corrente
    c6: Corrente
    c7: Corrente                # saida de M1 com todo o carbono ainda dissolvido
    c7_eq: Corrente             # liquido depois do equilibrio com o gas
    m1: dict
    gas: dict
    destino_hcl: dict           # mol/h de HCl por finalidade
    termico: dict
    conservacao: dict


def _corrente(nome, e, Q_Lh, T_C) -> Corrente:
    c = {"H2CO3*": e["CO2aq"], "HCO3-": e["HCO3"], "CO3--": e["CO3"], "Na+": e["na"], "Cl-": e["cl"],
         "H+": e["H"], "OH-": e["OH"]}
    return Corrente(nome, float(e["pH"]), float(Q_Lh), T_C, {k: float(v) * 1000.0 for k, v in c.items()})


def _fase_gasosa(m1: dict, ent: EntradaM1) -> dict:
    if ent.modo_gas == "espontanea":
        return recuperacao_espontanea(m1, ent.P_atm)
    if ent.modo_gas == "reservatorio":
        return recuperacao_reservatorio(m1, ent.y_gas, ent.P_atm)
    if ent.modo_gas == "finito":
        return recuperacao_gas_finito(m1, ent.G_gas_mol_s, ent.y_gas, ent.P_atm)
    raise ValueError(f"modo_gas deve ser um de {MODOS_GAS}")


def _alfa0_final(m1: dict, gas: dict) -> float:
    return float(especiar(m1["Na7_molL"], m1["Cl7_molL"], gas["CT_eq_molm3"] / 1000.0,
                          m1["T_C"], m1["atividade"])["a0"])


def simular_m1(ent: EntradaM1, x_HCl: float | None = None) -> ResultadoM1:
    """Resolve M1: dose de HCl, corrente 7, CO2 que iria para o gas, balancos e calor.
    x_HCl (mol por litro de corrente 5) impoe a dose em vez de calcula-la."""
    if ent.base_meta not in ("antes", "depois"):
        raise ValueError("base_meta deve ser 'antes' ou 'depois'")
    T, atv = ent.T_C, ent.atividade
    ct5 = ent.CT5_molm3 / 1000.0
    na5 = ent.na5_molL if ent.na5_molL is not None else na_de_pH_ct(ent.pH5, ct5, T, atv)
    if na5 < 0:
        raise ValueError("pH₅ e CT₅ exigem [Na⁺] negativa: a corrente 5 já teria ácido forte livre.")

    def acidificar(x=None):
        return m1_acidificar(ent.pH5, ent.CT5_molm3, ent.Q5_Lh / 3.6e6, ent.alvo_alfa0, ent.c_HCl_molL,
                             T, atv, na5_molL=na5, x_HCl=x)

    m1 = acidificar(x_HCl)
    gas = _fase_gasosa(m1, ent)
    if ent.base_meta == "depois" and x_HCl is None and ct5 > 0 and _alfa0_final(m1, gas) < ent.alvo_alfa0:
        # A saida de CO2 reduz alfa0 com a alcalinidade constante: procura-se a dose que compensa isso.
        def falta(x):
            m = acidificar(x)
            return _alfa0_final(m, _fase_gasosa(m, ent)) - ent.alvo_alfa0
        lo = m1["HCl_por_L_corr5_mol"]
        passo = max(0.01 * lo, 1e-5)
        hi = lo + passo
        while falta(hi) < 0.0:
            passo *= 2.0
            hi = lo + passo
            if passo > 1e3:
                raise ValueError("HCl diluído demais para atingir a meta depois da degasagem.")
        m1 = acidificar(brentq(falta, lo, hi, xtol=1e-14))
        gas = _fase_gasosa(m1, ent)

    e5 = especiar(na5, 0.0, ct5, T, atv)
    e7 = especiar(m1["Na7_molL"], m1["Cl7_molL"], m1["CT7_molm3"] / 1000.0, T, atv)
    ef = especiar(m1["Na7_molL"], m1["Cl7_molL"], gas["CT_eq_molm3"] / 1000.0, T, atv)
    Q6, Q7 = m1["Q6_L_h"], m1["Q7_L_h"]
    c5 = _corrente("5", e5, ent.Q5_Lh, T)
    c7 = _corrente("7", e7, Q7, T)
    c7_eq = _corrente("7 (após equilíbrio)", ef, Q7, T)
    c6 = Corrente("6", float(0.0 - np.log10(ent.c_HCl_molL)), Q6, T,
                  {"H+": ent.c_HCl_molL * 1000.0, "Cl-": ent.c_HCl_molL * 1000.0})

    # Destino do HCl: a soma das parcelas e a vazao de HCl (balanco de carga entre 5 e 7).
    d = lambda sp: (c5.conc[sp] * c5.Q_Lh - c7.conc[sp] * c7.Q_Lh) / 1000.0     # mol/h consumidos em M1
    destino = {"Neutralizar OH⁻ livre": d("OH-"), "Converter CO₃²⁻": 2.0 * d("CO3--"),
               "Converter HCO₃⁻": d("HCO3-"), "H⁺ livre na saída": -d("H+")}

    nCO2_h = gas["liberavel_mol_s"] * 3600.0
    calor = d("OH-") * DH_NEUTRALIZACAO + d("CO3--") * DH_CO3_HCO3 - d("H2CO3*") * DH_HCO3_CO2   # kJ/h
    calor_liq = calor + nCO2_h * DH_DEGASAGEM
    termico = dict(calor_kW=calor / 3600.0, dT_adiabatico=calor / (4.18 * Q7),
                   dT_com_degasagem=calor_liq / (4.18 * Q7))

    gas = dict(gas)
    gas["P_CO2_eq_atm"] = c7.conc["H2CO3*"] / 1000.0 / kH_T(T)
    gas["P_bolha_atm"] = gas["P_CO2_eq_atm"] + pressao_vapor_agua(T)
    gas["CO2_mol_h"], gas["CO2_kg_h"] = nCO2_h, nCO2_h * M_CO2 / 1000.0
    gas["CO2_NL_h"] = nCO2_h * 22.414           # 0 C, 1 atm
    gas["alfa0_final"] = float(ef["a0"])
    m1 = dict(m1)
    m1["pH5"] = float(e5["pH"])
    m1["nHCl_mol_h"] = m1["nHCl_mol_s"] * 3600.0
    m1["HCl_por_Na"] = m1["HCl_por_L_corr5_mol"] / na5 if na5 > 0 else float("nan")
    cons = verificar_conservacao(m1, gas if ent.modo_gas == "finito" else None)
    cons["destino_HCl_mol_h"] = sum(destino.values()) - m1["nHCl_mol_h"]
    return ResultadoM1(ent, c5, c6, c7, c7_eq, m1, gas, destino, termico, cons)
