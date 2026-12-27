"""Blocos do fluxograma (HTML) e graficos (Plotly) da interface de M1. Nao contem calculo de processo."""
from __future__ import annotations

import html

import numpy as np
import plotly.graph_objects as go

from modelo_m1 import Corrente

TINTA, TINTA2, GRADE = "#17324b", "#5b7083", "#e3eaf0"
ROTULOS = {"H2CO3*": "H₂CO₃*", "HCO3-": "HCO₃⁻", "CO3--": "CO₃²⁻", "Na+": "Na⁺", "Cl-": "Cl⁻",
           "H+": "H⁺", "OH-": "OH⁻"}
CORES_CARBONO = {"H2CO3*": "#257de0", "HCO3-": "#f47230", "CO3--": "#00b894"}
TONS_AZUL = ["#8cbcf0", "#257de0", "#123f78", "#0a2342"]      # ordem crescente de yCO2 ou T

CSS = """
<style>
.block-container {max-width:1500px; padding-top:2.6rem;}
.bl-tag {display:inline-block;border-radius:6px;padding:2px 9px;font-size:.74rem;font-weight:700;color:#fff;background:#1769aa;}
.bl-tag.acido {background:#9a5b00;} .bl-tag.gas {background:#5b7083;} .bl-tag.c1 {background:#0f6b5c;}
.bl-tit {font-size:1.08rem;font-weight:700;color:#17324b;margin:4px 0 2px;}
.bl-cond {display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:6px 12px;margin:8px 0;}
.bl-cond div {min-width:0;} .bl-cond span {display:block;font-size:.74rem;color:#5b7083;}
.bl-cond b {font-size:1rem;color:#17324b;font-variant-numeric:tabular-nums;}
.bl-cond .dest b {font-size:1.35rem;color:#0e4f86;}
table.bl {width:100%;border-collapse:collapse;font-size:.82rem;font-variant-numeric:tabular-nums;color:#17324b;}
table.bl th {font-weight:600;color:#5b7083;text-align:right;border-bottom:1px solid #c9d6e1;padding:3px 4px;}
table.bl td {text-align:right;padding:3px 4px;border-bottom:1px solid #edf2f6;}
table.bl th:first-child,table.bl td:first-child {text-align:left;}
.seta {text-align:center;color:#1769aa;font-size:1.7rem;line-height:1;font-weight:700;}
.seta small {font-size:.78rem;color:#5b7083;font-weight:600;vertical-align:middle;}
.seta.h {padding-top:150px;}
@media(max-width:640px){.seta.h{padding-top:0;transform:rotate(90deg);}}
</style>
"""


def fmt(v, casas: int = 4) -> str:
    """Numero com `casas` algarismos significativos; notacao 10^n so para valores muito pequenos ou grandes."""
    if v is None or not np.isfinite(v):
        return "–"
    if abs(v) < 1e-14:
        return "0"
    if abs(v) < 1e-3 or abs(v) >= 1e6:
        m, e = f"{v:.2e}".split("e")
        return f"{m}×10<sup>{int(e)}</sup>"
    dec = max(0, casas - 1 - int(np.floor(np.log10(abs(v)))))
    return f"{v:.{min(dec, 5)}f}"


def cabecalho(tag: str, titulo: str, classe: str = "") -> str:
    return f'<span class="bl-tag {classe}">{html.escape(tag)}</span><div class="bl-tit">{html.escape(titulo)}</div>'


def condicoes(itens) -> str:
    """itens: (rotulo, valor ja formatado[, destaque])."""
    return '<div class="bl-cond">' + "".join(
        f'<div class="{"dest" if len(i) > 2 and i[2] else ""}"><span>{i[0]}</span><b>{i[1]}</b></div>'
        for i in itens) + "</div>"


def tabela_especies(c: Corrente) -> str:
    linhas = "".join(
        f"<tr><td>{ROTULOS[l['Espécie']]}</td><td>{fmt(l['mol/m³'])}</td><td>{fmt(l['mol/h'])}</td>"
        f"<td>{'' if np.isnan(l['% do carbono']) else fmt(l['% do carbono'], 4)}</td></tr>"
        for l in c.tabela().to_dict("records"))
    return ('<table class="bl"><tr><th>Espécie</th><th>mol/m³</th><th>mol/h</th><th>% do C</th></tr>'
            + linhas + "</table>")


def _layout(fig, x, y, altura=380, **k):
    fig.update_layout(height=altura, margin=dict(l=10, r=20, t=30, b=10), plot_bgcolor="#fff", paper_bgcolor="#fff",
                      font=dict(color=TINTA, size=13), hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **k)
    fig.update_xaxes(title=x, gridcolor=GRADE, zeroline=False, linecolor=GRADE)
    fig.update_yaxes(title=y, gridcolor=GRADE, zeroline=False, linecolor=GRADE)
    return fig


def _vertical(fig, x, texto, posicao="top right"):
    fig.add_vline(x=x, line=dict(color=TINTA2, width=1.2, dash="dash"), annotation_text=texto,
                  annotation_position=posicao, annotation_font=dict(color=TINTA, size=12))


def grafico_titulacao(df, pH7):
    fig = go.Figure(go.Scatter(x=df["Dose (%)"], y=df["pH7"], name="pH₇", line=dict(color="#257de0", width=2),
                               customdata=df["HCl (mol/h)"],
                               hovertemplate="pH₇ %{y:.2f} · %{customdata:.3g} mol/h<extra></extra>"))
    _vertical(fig, 100, f"dose calculada, pH₇ = {pH7:.2f}", "top left")
    return _layout(fig, "HCl adicionado (% da dose calculada)", "pH da corrente 7", showlegend=False)


def grafico_especies_dose(df, meta):
    fig = go.Figure()
    for sp, cor in CORES_CARBONO.items():
        fig.add_trace(go.Scatter(x=df["Dose (%)"], y=df[sp], name=ROTULOS[sp], line=dict(color=cor, width=2),
                                 hovertemplate="%{y:.2f}%"))
    _vertical(fig, 100, f"meta {100 * meta:.1f}%", "bottom left")
    return _layout(fig, "HCl adicionado (% da dose calculada)", "Fração do carbono dissolvido (%)")


def grafico_destino(destino):
    itens = [(k, v) for k, v in destino.items()][::-1]
    fig = go.Figure(go.Bar(y=[k for k, _ in itens], x=[v for _, v in itens], orientation="h", width=0.55,
                           marker=dict(color="#257de0", cornerradius=4),
                           text=[f"{v:.3g} mol/h" for _, v in itens], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.4g} mol/h<extra></extra>"))
    _layout(fig, "HCl (mol/h)", "", altura=260, showlegend=False)
    fig.update_layout(hovermode="closest", margin=dict(r=90))
    fig.update_yaxes(showgrid=False)
    return fig


def grafico_cenarios(df, coluna, titulo_y, log=False):
    """Uma linha por yCO2 da corrente 1, contra o pH da corrente 4."""
    fig = go.Figure()
    ys = sorted(df["yCO2_1 (%)"].unique())
    for i, y in enumerate(ys):
        d = df[df["yCO2_1 (%)"] == y].sort_values("pH4")
        tom = TONS_AZUL[min(i, 3)] if len(ys) <= 4 else TONS_AZUL[round(3 * i / (len(ys) - 1))]
        fig.add_trace(go.Scatter(x=d["pH4"], y=d[coluna], name=f"{y:g}% CO₂", mode="lines+markers",
                                 line=dict(color=tom, width=2), marker=dict(size=8, line=dict(color="#fff", width=1.5)),
                                 hovertemplate="%{y:.3g}"))
    _layout(fig, "pH da corrente 4", titulo_y, altura=340, showlegend=True)
    if log:
        fig.update_yaxes(type="log", dtick=1)
    return fig


def grafico_pressao(df, P_op):
    fig = go.Figure()
    for i, (T, d) in enumerate(df.groupby("T (°C)")):
        fig.add_trace(go.Scatter(x=d["P (atm)"], y=d["CO₂ para o gás (%)"], name=f"{T:g} °C",
                                 line=dict(color=TONS_AZUL[min(i, 3)], width=2), hovertemplate="%{y:.1f}%"))
    _layout(fig, "Pressão em M1 (atm)", "CO₂ que sai do líquido (%)", showlegend=True)
    fig.update_xaxes(type="log", tickvals=[0.1, 0.2, 0.5, 1, 2, 5, 10])
    fig.add_vline(x=P_op, line=dict(color=TINTA2, width=1.2, dash="dash"))
    fig.add_annotation(x=np.log10(P_op), y=1, yref="paper", text=f"operação: {P_op:g} atm", showarrow=False,
                       xanchor="left", xshift=6, font=dict(color=TINTA, size=12))
    return fig
