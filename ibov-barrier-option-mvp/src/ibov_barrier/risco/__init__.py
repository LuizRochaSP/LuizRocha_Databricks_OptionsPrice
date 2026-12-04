"""Risco por reprecificação sobre a interface de produtos (fase B do plano de COE).

- `tabelas`: o histórico da pasta de resultados em tabelas pandas (B0).
- `cenarios`: os cenários dos fatores (B1: o spot; B2: os fatores conjuntos).
- `var`: VaR e ES por reprecificação completa, a comparação com o delta-gamma (B1) e o VaR por fator (B2).
- `fatores`: séries diárias dos fatores (Ibovespa; S&P 500, câmbio e DI), a covariância EWMA e os fatores de
  premissa (B2).
- `explicacao`: a explicação diária do P&L pelas gregas e pelos fatores (B4).
"""
from ibov_barrier.risco.cenarios import CenariosFatores, CenariosSpot, cenarios_fatores, cenarios_spot
from ibov_barrier.risco.explicacao import ExplicacaoPnL, explicar_pnl, explicar_serie, resumo_explicacao
from ibov_barrier.risco.fatores import (FATORES, TIPOS, CovarianciaEWMA, com_premissa, covariancia_ewma,
                                       desvio_robusto, estados_diarios, eventos, fechamentos_spx_cambio, formas_diarias,
                                       inclinacao_no_prazo, objetos_da_execucao, series_diarias, variacoes,
                                       vol_atm_no_prazo)
from ibov_barrier.risco.tabelas import MERCADOS, Historico, diario, ler_historico
from ibov_barrier.risco.var import (ResultadoVaR, comparar, probabilidade_de_toque, valores_nos_cenarios,
                                    pnl_historico, var_contrato_referencia, var_delta_gamma, var_es,
                                    var_fatores, var_reprecificacao)

__all__ = ["FATORES", "TIPOS", "MERCADOS", "CenariosFatores", "CenariosSpot", "CovarianciaEWMA", "ExplicacaoPnL",
           "Historico", "ResultadoVaR", "cenarios_fatores", "cenarios_spot", "com_premissa", "comparar",
           "covariancia_ewma", "desvio_robusto", "diario", "estados_diarios", "eventos", "explicar_pnl",
           "explicar_serie", "fechamentos_spx_cambio", "formas_diarias", "inclinacao_no_prazo", "ler_historico", "objetos_da_execucao",
           "pnl_historico", "probabilidade_de_toque", "resumo_explicacao", "series_diarias", "valores_nos_cenarios",
           "var_contrato_referencia", "var_delta_gamma", "var_es", "var_fatores", "var_reprecificacao", "variacoes",
           "vol_atm_no_prazo"]
