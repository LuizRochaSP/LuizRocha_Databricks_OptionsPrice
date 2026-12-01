"""Risco por reprecificação sobre a interface de produtos (fase B do plano de COE).

- `tabelas`: o histórico da pasta de resultados em tabelas pandas (B0).
- `cenarios`: os cenários dos fatores (B1: o spot; os fatores conjuntos entram no B2).
- `var`: VaR e ES por reprecificação completa e a comparação com o delta-gamma (B1).
"""
from ibov_barrier.risco.cenarios import CenariosSpot, cenarios_spot
from ibov_barrier.risco.tabelas import MERCADOS, Historico, diario, ler_historico
from ibov_barrier.risco.var import (ResultadoVaR, comparar, probabilidade_de_toque, valores_nos_cenarios,
                                    var_contrato_referencia, var_delta_gamma, var_es, var_reprecificacao)

__all__ = ["MERCADOS", "CenariosSpot", "Historico", "ResultadoVaR", "cenarios_spot", "comparar", "diario",
           "ler_historico", "probabilidade_de_toque", "valores_nos_cenarios", "var_delta_gamma", "var_es",
           "var_contrato_referencia", "var_reprecificacao"]
