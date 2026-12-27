"""Testes do modelo M1:  pytest test_m1.py"""
import numpy as np
import pytest

from analises_m1 import avaliar_cenarios, estimar_corrente5, grade_cenarios, ideal_vs_davies, ler_cenarios_csv
from modelo_m1 import EntradaM1, hcl_forma_fechada_ideal, m1_acidificar, simular_m1
from quimica_carbonato import _pkw_corr, alfas_de_pH, na_de_pH_ct, pK_T, pressao_vapor_agua

CASOS = [(12.5, 20, 280, 1.0), (10, 100, 280, 1.0), (9, 250, 50, 0.3), (8, 40, 1000, 12.0), (13.3, 5, 10, 0.1)]
MODOS = [dict(modo_gas="espontanea"), dict(modo_gas="reservatorio", y_gas=0.1),
         dict(modo_gas="finito", y_gas=0.0, G_gas_mol_s=1e-3)]


@pytest.mark.parametrize("pH,ct,Q,c", CASOS)
@pytest.mark.parametrize("atv", [False, True])
@pytest.mark.parametrize("modo", MODOS)
def test_balancos_e_meta(pH, ct, Q, c, atv, modo):
    r = simular_m1(EntradaM1(pH, ct, Q, c_HCl_molL=c, atividade=atv, **modo))
    assert r.m1["alfa0_7"] == pytest.approx(0.99, abs=1e-8)
    assert r.c7.pH == pytest.approx(r.m1["pH_alvo"], abs=1e-6)
    for nome, v in r.conservacao.items():
        assert abs(v) < 1e-8, nome
    assert 0 <= r.gas["recuperacao_pct"] <= 100
    # a dose e a minima: 0,1% a menos nao atinge a meta
    assert simular_m1(r.entrada, x_HCl=0.999 * r.m1["HCl_por_L_corr5_mol"]).m1["alfa0_7"] < 0.99


@pytest.mark.parametrize("pH,ct,Q,c", CASOS)
def test_forma_fechada(pH, ct, Q, c):
    n = m1_acidificar(pH, ct, Q / 3.6e6, 0.99, c)["nHCl_mol_s"]
    assert n == pytest.approx(hcl_forma_fechada_ideal(pH, ct, Q / 3.6e6, 0.99, c), rel=1e-9)


def test_valores_da_versao_anterior():
    m = m1_acidificar(10, 100, 280 / 3.6e6)
    assert m["nHCl_mol_s"] == pytest.approx(0.010188711488953048, rel=1e-9)
    assert m["pH7"] == pytest.approx(4.354364346047474, abs=1e-9)
    m = m1_acidificar(10, 100, 280 / 3.6e6, atividade=True)
    assert m["nHCl_mol_s"] == pytest.approx(0.011848321613267036, rel=1e-9)


@pytest.mark.parametrize("modo", MODOS)
def test_meta_depois_da_degasagem(modo):
    r = simular_m1(EntradaM1(10, 100, 280, base_meta="depois", **modo))
    assert r.gas["alfa0_final"] == pytest.approx(0.99, abs=1e-8)
    assert r.m1["nHCl_mol_h"] > simular_m1(EntradaM1(10, 100, 280, **modo)).m1["nHCl_mol_h"]


def test_degasagem_comeca_na_pressao_de_bolha():
    P = simular_m1(EntradaM1(10, 100, 280)).gas["P_bolha_atm"]
    assert simular_m1(EntradaM1(10, 100, 280, P_atm=1.001 * P)).gas["recuperacao_pct"] == 0
    assert simular_m1(EntradaM1(10, 100, 280, P_atm=0.99 * P)).gas["recuperacao_pct"] > 0


def test_casos_limite():
    assert simular_m1(EntradaM1(10, 0, 280)).gas["recuperacao_pct"] == 0          # sem carbono
    assert simular_m1(EntradaM1(4.3, 100, 280, na5_molL=0.0)).m1["ja_acido"] in (True, False)
    with pytest.raises(ValueError):
        simular_m1(EntradaM1(3, 100, 280))                                         # exigiria Na+ negativo
    with pytest.raises(ValueError):
        simular_m1(EntradaM1(10, 100, 280, c_HCl_molL=1e-5))                       # HCl diluido demais


def test_constantes():
    pk1, pk2, pkw = pK_T(25)
    assert (pk1, pk2, pkw) == pytest.approx((6.35, 10.33, 14.0))
    for T_C in (5, 25, 45, 60):                                                    # Kw do phreeqc.dat (USGS)
        T = T_C + 273.15
        ref = 293.29227 + 0.1360833 * T - 10576.913 / T - 123.73158 * np.log10(T) - 6.996455e-5 * T ** 2
        assert _pkw_corr(T) == pytest.approx(-ref, abs=0.05)
    assert pressao_vapor_agua(25) == pytest.approx(0.03126, rel=0.01)
    assert sum(alfas_de_pH(8.0)) == pytest.approx(1)


def test_cenarios():
    g = grade_cenarios()
    t = avaliar_cenarios(g, EntradaM1(10, 100, 280))
    assert len(t) == 12 and (t["Aviso"] == "").all()
    ph5, ct5 = estimar_corrente5(0.1, 13.0)
    assert na_de_pH_ct(ph5, ct5 / 1000) == pytest.approx(0.1)
    for csv in (g.to_csv(index=False), g.to_csv(index=False, sep=";", decimal=",")):
        assert np.allclose(ler_cenarios_csv(csv.encode("utf-8-sig"))["pH5"], g["pH5"])
    assert len(ideal_vs_davies(EntradaM1(10, 100, 280), 13.0)) == 2
