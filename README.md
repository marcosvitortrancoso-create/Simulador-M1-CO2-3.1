# Simulador da unidade M1 (tanque de acidificação)

```bash
pip install -r requirements.txt
streamlit run app_m1.py
pytest test_m1.py        # opcional
```

## Arquivos
| Arquivo | Conteúdo |
|---|---|
| `quimica_carbonato.py` | Constantes (T), atividade de Davies, especiação do carbonato |
| `modelo_m1.py` | `simular_m1(EntradaM1) -> ResultadoM1`: HCl, corrente 7, fase gasosa, calor, balanços |
| `analises_m1.py` | Cenários de C1 e varreduras (dose, meta, [HCl], pressão, gás, ideal × Davies) |
| `componentes_m1.py` | Blocos do fluxograma e gráficos |
| `app_m1.py` | Interface Streamlit |
| `test_m1.py` | Testes |

As funções da versão anterior continuam com a mesma assinatura e as mesmas chaves.

## Usar os resultados do contactor
Na aba **Cenários de C1**, edite `pH5` e `CT5 (mol/m³)` ou importe um CSV com as colunas
`Cenário, yCO2_1 (%), pH4, pH5, CT5 (mol/m³), Q5 (L/h), Origem` (baixe a tabela para ter o modelo).

Enquanto a origem for `Provisório`, pH₅ e CT₅ são só uma estimativa: Na⁺ calculado de pH₄ e
CT₅ = 75% do CT de equilíbrio com o gás de entrada. O valor de 75% é arbitrário.

## Convenção de pH
No modo ideal, pH₄ = 13 equivale a 0,100 mol/L de NaOH; com Davies, a 0,131 mol/L. Use em M1 a mesma convenção do contactor.
