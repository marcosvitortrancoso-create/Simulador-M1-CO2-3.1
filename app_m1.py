"""Interface Streamlit da unidade M1.   streamlit run app_m1.py

Os parametros de cada bloco (C1, correntes 5 e 6, M1, fase gasosa) sao editados dentro do proprio bloco do
fluxograma. O calculo fica em modelo_m1.simular_m1; as varreduras, em analises_m1.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

import analises_m1 as an
import componentes_m1 as ui
from componentes_m1 import fmt
from modelo_m1 import EntradaM1, simular_m1
from quimica_carbonato import especiar, na_de_pH_ct, pK_T

st.set_page_config(page_title="M1 | Tanque de acidificação", page_icon="🧪", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)
escreve = lambda alvo, h: alvo.markdown(h, unsafe_allow_html=True)

st.title("M1 · Tanque de acidificação")
st.caption("Corrente 5 (saída de C1) + corrente 6 (HCl) → corrente 7 (entrada de C2). Edite os parâmetros dentro de cada bloco.")

aba_flux, aba_cen, aba_hcl, aba_gas, aba_bal = st.tabs(
    ["Fluxograma", "Cenários de C1", "Demanda de HCl", "Fase gasosa", "Balanços e hipóteses"])

if "cenarios" not in st.session_state:
    st.session_state.cenarios = an.grade_cenarios()

# ----------------------------------------------------------------- cenarios (editados antes do calculo) ---- #
with aba_cen:
    st.subheader("Cenários: CO₂ na corrente 1 e pH na corrente 4")
    st.markdown("Cada linha precisa de **pH₅** e **CT₅**, que são a resposta do modelo do contactor. "
                "Os valores marcados como *Provisório* são uma estimativa de equilíbrio e devem ser trocados pelos do "
                "contactor: edite a tabela ou importe um CSV.")
    with st.expander("Gerar outra grade de cenários provisórios"):
        g1, g2, g3, g4 = st.columns(4)
        txt_y = g1.text_input("CO₂ na corrente 1 (%), separados por espaço", "5 10 15")
        txt_p = g2.text_input("pH da corrente 4, separados por espaço", "12 12.5 13 13.5")
        aprox = g3.number_input("Aproximação ao equilíbrio em C1", 0.05, 1.0, 0.75, 0.05,
                                help="CT₅ = aproximação × CT de equilíbrio com o gás de entrada. É um valor arbitrário, não um resultado do contactor.")
        q_grade = g4.number_input("Q₅ (L/h)", 0.001, value=280.0, step=10.0, key="q_grade")
        davies_grade = st.checkbox("Converter pH₄ em NaOH com Davies", help="Use a mesma opção escolhida no bloco M1.")
        if st.button("Gerar grade"):
            try:
                ys = [float(v.replace(",", ".")) for v in txt_y.split()]
                ps = [float(v.replace(",", ".")) for v in txt_p.split()]
                if not ys or not ps or not all(0 < y <= 100 for y in ys) or not all(7 < p <= 14 for p in ps):
                    raise ValueError("use CO₂ entre 0 e 100% e pH₄ entre 7 e 14.")
                st.session_state.cenarios = an.grade_cenarios(ys, ps, q_grade, aprox, atividade=davies_grade)
                st.session_state.pop("editor", None)
            except ValueError as exc:
                st.error(f"Não foi possível gerar a grade: {exc}")
    arq = st.file_uploader("Importar resultados do contactor (CSV com as mesmas colunas da tabela)", type="csv")
    if arq is not None and st.session_state.get("arq_lido") != arq.file_id:
        try:
            st.session_state.cenarios = an.ler_cenarios_csv(arq.getvalue())
            st.session_state.pop("editor", None)
            st.session_state.arq_lido = arq.file_id
        except (ValueError, UnicodeDecodeError, IndexError) as exc:
            st.error(f"CSV não importado: {exc}")
    cen = st.data_editor(
        st.session_state.cenarios, key="editor", num_rows="dynamic", hide_index=True, width="stretch",
        column_config={"Origem": st.column_config.SelectboxColumn(options=[an.PROVISORIO, an.CONTACTOR]),
                       "pH5": st.column_config.NumberColumn(min_value=0.0, max_value=14.0, format="%.3f"),
                       "pH4": st.column_config.NumberColumn(min_value=0.0, max_value=14.0),
                       "CT5 (mol/m³)": st.column_config.NumberColumn(min_value=0.0, format="%.2f")})
    st.download_button("Baixar tabela (CSV)", cen.to_csv(index=False).encode("utf-8-sig"), "cenarios_c1.csv", "text/csv")
    alvo_cen = st.container()

validos = cen.dropna(subset=an.COLUNAS[1:6]).reset_index(drop=True)

# ----------------------------------------------------------------- fluxograma: entradas de cada bloco ---- #
with aba_flux:
    aviso_topo = st.container()
    L = [1.15, 0.13, 1.25, 0.13, 1.15]
    b_c1, _, b_6, _, b_gas = st.columns(L)
    s1, _, s2, _, s3 = st.columns(L)
    b_5, a1, b_m1, a2, b_7 = st.columns(L)
    b_c1, b_6, b_gas = (b.container(border=True) for b in (b_c1, b_6, b_gas))
    b_5, b_m1, b_7 = (b.container(border=True) for b in (b_5, b_m1, b_7))
    escreve(s1, '<div class="seta">↓ <small>corrente 5</small></div>')
    escreve(s2, '<div class="seta">↓ <small>corrente 6</small></div>')
    escreve(s3, '<div class="seta">↑ <small>CO₂ que sairia do líquido</small></div>')
    escreve(a1, '<div class="seta h">→</div>')
    escreve(a2, '<div class="seta h">→</div>')

    # C1
    escreve(b_c1, ui.cabecalho("C1 · correntes 1 e 4", "Contactor (não simulado aqui)", "c1"))
    opcoes = list(range(len(validos))) + [-1]
    padrao = next((i for i in range(len(validos)) if validos["pH4"][i] == 13 and validos["yCO2_1 (%)"][i] == 10), 0)
    escolha = b_c1.selectbox("Cenário", opcoes, index=padrao, format_func=lambda i: "Manual (digitar corrente 5)"
                             if i < 0 or i >= len(validos) else str(validos["Cenário"][i]))
    manual = escolha < 0
    linha = None if manual else validos.iloc[escolha]
    cond_c1 = b_c1.container()

    # corrente 5
    escreve(b_5, ui.cabecalho("Corrente 5 · entrada de M1", "Solvente carregado, saída de C1"))
    usar_na = False
    na5 = None
    if manual:
        c = b_5.columns(3)
        pH5 = c[0].number_input("pH₅", 0.0, 14.0, 10.0, 0.1)
        CT5 = c[1].number_input("CT₅ (mol/m³)", 0.0, value=100.0, step=5.0)
        Q5 = c[2].number_input("Q₅ (L/h)", 0.001, value=280.0, step=10.0)
        usar_na = b_5.checkbox("Informar [Na⁺] em vez de usar pH₅")
        if usar_na:
            na5 = b_5.number_input("[Na⁺]₅ (mol/m³)", 0.0, value=130.0, step=5.0) / 1000.0
    else:
        pH5, CT5, Q5 = float(linha["pH5"]), float(linha["CT5 (mol/m³)"]), float(linha["Q5 (L/h)"])

    # corrente 6
    escreve(b_6, ui.cabecalho("Corrente 6 · entrada de M1", "Solução de HCl vinda da eletrodiálise", "acido"))
    c_HCl = b_6.number_input("Concentração de HCl (mol/L)", 0.001, 12.0, 1.0, 0.1)

    # M1
    escreve(b_m1, ui.cabecalho("M1 · equipamento", "Tanque de acidificação"))
    m = b_m1.columns(3)
    T_C = m[0].number_input("T (°C)", 0.0, 60.0, 25.0, 1.0)
    P_atm = m[1].number_input("P (atm)", 0.1, 100.0, 1.0, 0.1)
    alvo = m[2].number_input("Meta de H₂CO₃* (%)", 50.0, 99.99, 99.0, 0.1) / 100.0
    base_meta = b_m1.radio("Meta aplicada ao líquido", ["antes", "depois"], horizontal=True,
                           format_func=lambda k: f"{k} da saída de CO₂")
    atividade = b_m1.toggle("Coeficientes de atividade (Davies)", False,
                            help="Recomendado acima de cerca de 0,05 mol/L, se o pH do contactor também for de medidor (−log a_H⁺).")

    # gas
    escreve(b_gas, ui.cabecalho("Fase gasosa", "Equilíbrio líquido–gás em M1", "gas"))
    nomes = {"espontanea": "Sem gás externo (bolhas de CO₂)", "reservatorio": "Gás de composição fixa",
             "finito": "Vazão de gás definida"}
    modo = b_gas.selectbox("Contato com o gás", list(nomes), format_func=nomes.get)
    y_gas, G = 0.10, 1e-3
    if modo != "espontanea":
        k = b_gas.columns(2)
        y_gas = k[0].number_input("CO₂ no gás (%)", 0.0, 100.0, 10.0, 1.0, format="%.3f") / 100.0
        if modo == "finito":
            G = k[1].number_input("Vazão de gás (mol/h)", 0.001, value=3.6, step=0.5) / 3600.0

# ----------------------------------------------------------------- calculo ---- #
ent = EntradaM1(pH5, CT5, Q5, T_C, P_atm, alvo, base_meta, c_HCl, atividade, na5, modo, y_gas, G)
simular = st.cache_data(simular_m1, show_spinner=False, max_entries=500)
try:
    r = simular(ent)
except ValueError as exc:
    aviso_topo.error(f"Este caso não tem solução: {exc}")
    st.stop()
m1, gas = r.m1, r.gas

# ----------------------------------------------------------------- fluxograma: respostas ---- #
if manual:
    escreve(cond_c1, ui.condicoes([("Corrente 5", "valores digitados")]))
else:
    na4 = na_de_pH_ct(float(linha["pH4"]), 0.0, T_C, atividade)
    e4 = especiar(na4, 0.0, 0.0, T_C, atividade)
    escreve(cond_c1, ui.condicoes([
        ("CO₂ na corrente 1", f'{linha["yCO2_1 (%)"]:g}%'), ("pH₄", f'{linha["pH4"]:g}'),
        ("Na⁺ na corrente 4", f"{fmt(na4 * 1000)} mol/m³"), ("OH⁻ na corrente 4", f"{fmt(e4['OH'] * 1000)} mol/m³"),
        ("CO₂ captado", f"{fmt(CT5 * Q5 / 1000)} mol/h"), ("Origem de pH₅ e CT₅", str(linha["Origem"]))]))
    if linha["Origem"] != an.CONTACTOR:
        cond_c1.caption("pH₅ e CT₅ provisórios. Troque pelos do contactor na aba Cenários de C1.")
    desvio = 100 * (m1["Na5_molL"] / na4 - 1)
    if abs(desvio) > 5:
        aviso_topo.warning(f"O Na⁺ calculado de pH₅ e CT₅ difere {desvio:+.0f}% do Na⁺ da corrente 4. "
                           "Os dados do cenário não fecham o balanço de sódio, ou usam outra convenção de pH (ideal ou Davies).")
if usar_na and abs(m1["pH5"] - pH5) > 0.05:
    aviso_topo.warning(f"Com o [Na⁺] informado, o pH₅ de equilíbrio é {m1['pH5']:.2f}, não {pH5:.2f}. O cálculo usa o [Na⁺].")
if m1["ja_acido"]:
    aviso_topo.info("A corrente 5 já atende à meta. A demanda de HCl é zero.")
if atividade and m1["forca_ionica_M"] > 0.5:
    aviso_topo.warning(f"Força iônica de {m1['forca_ionica_M']:.2f} mol/L, acima da faixa de Davies (0,5 mol/L).")
if not atividade and max(m1["forca_ionica_M"], m1["Na5_molL"]) > 0.05:
    aviso_topo.info("Solução tratada como ideal com força iônica acima de 0,05 mol/L. "
                    "Compare com Davies na aba Demanda de HCl.")

escreve(b_5, ui.condicoes([("pH₅", f"{r.c5.pH:.3f}", True), ("Vazão Q₅", f"{fmt(Q5)} L/h"),
                           ("CT₅", f"{fmt(r.c5.CT)} mol/m³"), ("Temperatura", f"{T_C:g} °C")]) + ui.tabela_especies(r.c5))
escreve(b_6, ui.condicoes([("HCl necessário", f"{fmt(m1['nHCl_mol_h'])} mol/h", True),
                           ("HCl necessário", f"{fmt(m1['mHCl_kg_h'])} kg/h", True),
                           ("Vazão Q₆", f"{fmt(m1['Q6_L_h'])} L/h"), ("pH₆ (ideal)", f"{r.c6.pH + 0.0:.2f}")])
        + ui.tabela_especies(r.c6))
escreve(b_m1, ui.condicoes([
    ("H₂CO₃* na corrente 7", f"{100 * m1['alfa0_7']:.2f}%", True), ("pH de operação", f"{r.c7.pH:.3f}", True),
    ("HCl / CO₂ captado", f"{fmt(m1['HCl_por_CO2_captado'], 3)} mol/mol"),
    ("HCl / Na⁺", f"{fmt(m1['HCl_por_Na'], 3)} mol/mol"),
    ("Força iônica", f"{fmt(m1['forca_ionica_M'], 3)} mol/L"),
    ("Diluição Q₆/Q₅", f"{fmt(m1['diluicao_pct'], 3)}%"),
    ("Pressão de bolha", f"{fmt(gas['P_bolha_atm'], 3)} atm"),
    ("Aquecimento adiabático", f"{fmt(r.termico['dT_adiabatico'], 2)} °C")]))
escreve(b_7, ui.cabecalho("Corrente 7 · saída de M1", "Líquido acidificado, antes de perder CO₂")
        + ui.condicoes([("pH₇", f"{r.c7.pH:.3f}", True), ("Vazão Q₇", f"{fmt(r.c7.Q_Lh)} L/h"),
                        ("CT₇", f"{fmt(r.c7.CT)} mol/m³"), ("Temperatura", f"{T_C:g} °C")]) + ui.tabela_especies(r.c7))
itens_gas = [("CO₂ que iria para o gás", f"{gas['recuperacao_pct']:.1f}%", True),
             ("Vazão de CO₂", f"{fmt(gas['CO2_kg_h'])} kg/h", True), ("Vazão molar", f"{fmt(gas['CO2_mol_h'])} mol/h"),
             ("Volume (0 °C, 1 atm)", f"{fmt(gas['CO2_NL_h'])} L/h"), ("CT que fica no líquido", f"{fmt(r.c7_eq.CT)} mol/m³"),
             ("pH do líquido final", f"{r.c7_eq.pH:.3f}"), ("H₂CO₃* final", f"{100 * gas['alfa0_final']:.2f}%")]
if modo == "finito":
    itens_gas.append(("CO₂ no gás de saída", f"{100 * gas['y_gas_saida']:.1f}%"))
escreve(b_gas, ui.condicoes(itens_gas))
if gas["recuperacao_pct"] == 0 and CT5 > 0:
    b_gas.caption("Nessas condições a solução não está supersaturada: todo o CO₂ segue dissolvido para C2.")

with aba_flux:
    inv = pd.concat([c.tabela().assign(Corrente=c.nome, pH=c.pH, **{"Vazão (L/h)": c.Q_Lh})
                     for c in (r.c5, r.c6, r.c7, r.c7_eq)], ignore_index=True)
    st.download_button("Exportar correntes (CSV)", inv.to_csv(index=False).encode("utf-8-sig"),
                       "correntes_m1.csv", "text/csv")

# ----------------------------------------------------------------- cenarios: resultados ---- #
sinal = {"displayModeBar": False}
with alvo_cen:
    st.subheader("Resposta de M1 em cada cenário")
    st.caption("Usa as condições dos blocos M1, corrente 6 e fase gasosa.")
    tab = an.avaliar_cenarios(cen, ent)
    if "HCl (kg/h)" in tab:
        ok = tab.dropna(subset=["HCl (kg/h)"])
        g1, g2 = st.columns(2)
        g1.markdown("**HCl necessário (kg/h, escala log)**")
        g1.plotly_chart(ui.grafico_cenarios(ok, "HCl (kg/h)", "HCl (kg/h)", log=True), width="stretch", config=sinal, key="c1")
        g2.markdown("**CO₂ que iria para o gás em M1 (%)**")
        g2.plotly_chart(ui.grafico_cenarios(ok, "CO₂ para o gás (%)", "CO₂ para o gás (%)"), width="stretch", config=sinal, key="c2")
        if (ok["Origem"] == an.PROVISORIO).any():
            st.caption("Nos cenários provisórios as curvas de CO₂ quase coincidem: por equilíbrio, o Na⁺ da corrente 4 "
                       "limita a captação. O efeito real do % de CO₂ só aparece com os dados do contactor.")
    numericas = tab.select_dtypes("number").columns
    st.dataframe(tab, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4g") for c in numericas})
    st.download_button("Baixar resultados (CSV)", tab.to_csv(index=False).encode("utf-8-sig"),
                       "resultados_cenarios_m1.csv", "text/csv")

# ----------------------------------------------------------------- demanda de HCl ---- #
formato = lambda df: {c: st.column_config.NumberColumn(format="%.4g") for c in df.select_dtypes("number").columns}
mostra = lambda df: st.dataframe(df, hide_index=True, width="stretch", column_config=formato(df))
with aba_hcl:
    if m1["nHCl_mol_h"] <= 0:
        st.info("Sem demanda de HCl neste caso, não há curva de titulação.")
    else:
        st.subheader("Para onde vai o HCl")
        st.plotly_chart(ui.grafico_destino(r.destino_hcl), width="stretch", config=sinal, key="d")
        tit = an.curva_titulacao(ent)
        g1, g2 = st.columns(2)
        g1.markdown("**Curva de titulação da corrente 5**")
        g1.plotly_chart(ui.grafico_titulacao(tit, r.c7.pH), width="stretch", config=sinal, key="t1")
        g2.markdown("**Especiação do carbono na corrente 7**")
        g2.plotly_chart(ui.grafico_especies_dose(tit, alvo), width="stretch", config=sinal, key="t2")
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Erro na vazão de HCl**")
            mostra(an.erro_dosagem(ent))
            st.markdown("**Rigor da meta**")
            mostra(an.sensibilidade_meta(ent))
        with g2:
            st.markdown("**Concentração da corrente 6**")
            try:
                mostra(an.sensibilidade_hcl(ent))
            except ValueError as exc:
                st.info(str(exc))
            st.markdown("**Solução ideal × Davies**" + ("" if manual else " (Na⁺ a partir de pH₄)"))
            mostra(an.ideal_vs_davies(ent, None if manual else float(linha["pH4"])))

# ----------------------------------------------------------------- fase gasosa ---- #
with aba_gas:
    st.subheader("Quanto CO₂ sairia da corrente 7")
    st.markdown(f"O CO₂ dissolvido em M1 exerce **{fmt(gas['P_CO2_eq_atm'], 3)} atm** no equilíbrio. "
                f"Abaixo de **{fmt(gas['P_bolha_atm'], 3)} atm** de pressão total formam-se bolhas; acima disso, "
                "todo o CO₂ segue dissolvido para C2.", unsafe_allow_html=True)
    mostra(an.comparar_gases(ent))
    st.markdown("**Saída espontânea de CO₂ em função da pressão e da temperatura**")
    st.plotly_chart(ui.grafico_pressao(an.sensibilidade_pressao(replace(ent, base_meta="antes")), P_atm),
                    width="stretch", config=sinal, key="p")
    st.caption("São limites de equilíbrio. A fração que sai de fato depende de agitação, área interfacial e tempo de residência.")

# ----------------------------------------------------------------- balancos ---- #
with aba_bal:
    nomes_bal = {"carbono_5_7": "Carbono, 5 → 7 (mol/s)", "sodio_5_7": "Na⁺, 5 → 7 (mol/s)",
                 "cloreto_HCl_7": "Cl⁻, 6 → 7 (mol/s)", "eletroneutralidade_molL": "Eletroneutralidade da corrente 7 (mol/L)",
                 "soma_alfas": "Soma das frações de carbono − 1", "massa_vs_molar_g_s": "Vazão mássica × molar de HCl (g/s)",
                 "pH7_consistente": "pH₇ recalculado", "carbono_entre_fases": "Carbono líquido + gás (mol/s)",
                 "henry_finito": "Lei de Henry na saída (mol/L)", "carbono_gas": "CO₂ na fase gasosa (mol/s)",
                 "destino_HCl_mol_h": "Parcelas do HCl − total (mol/h)"}
    ruim = [k for k, v in r.conservacao.items() if not np.isfinite(v) or abs(v) > 1e-6]
    (st.error if ruim else st.success)("Há balanços que não fecham." if ruim else "Todos os balanços fecham (resíduos abaixo de 10⁻⁶).")
    st.dataframe(pd.DataFrame([{"Verificação": nomes_bal[k], "Resíduo": f"{v:.1e}"} for k, v in r.conservacao.items()]),
                 hide_index=True, width="content")
    pk1, pk2, pkw = pK_T(T_C)
    st.markdown(f"""
**Hipóteses**
- M1 é uma mistura perfeita e isotérmica, com reações ácido–base instantâneas e volumes aditivos.
- H₂CO₃* reúne CO₂(aq) e H₂CO₃. Quase todo ele é CO₂(aq), e a meta de 99% se refere a essa soma.
- Só há Na⁺ e Cl⁻ como íons fortes. A corrente 4 é tratada como NaOH sem carbono e sem NaCl residual.
- HCl totalmente dissociado; a corrente 6 não traz Na⁺ da eletrodiálise.
- Solubilidade de CO₂ sem o efeito do sal, que a reduz em cerca de 2% a cada 0,1 mol/L de força iônica.
- O gás dissolvido que vem de C1 além do CO₂ (N₂, O₂) não é considerado.
- O aquecimento considera só as reações, sem o calor de diluição do HCl.

**Constantes a {T_C:g} °C:** pK₁ = {pk1:.3f}, pK₂ = {pk2:.3f}, pKw = {pkw:.3f}. Fontes em `quimica_carbonato.py`.
""")
