"""Risco por reprecificação sobre a interface de produtos (fase B do plano de COE).

- `tabelas`: o histórico da pasta de resultados em tabelas pandas (B0).
"""
from ibov_barrier.risco.tabelas import MERCADOS, Historico, diario, ler_historico

__all__ = ["MERCADOS", "Historico", "diario", "ler_historico"]
