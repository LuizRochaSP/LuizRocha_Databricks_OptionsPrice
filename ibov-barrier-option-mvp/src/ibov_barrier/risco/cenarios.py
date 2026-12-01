"""Cenários dos fatores de risco (B1 do plano de COE).

Por enquanto, o fator é o spot de um ativo: log-retorno normal no horizonte, com a vol e a deriva informadas. Os
sorteios são os mesmos do delta-gamma do notebook 03 (`risk.delta_gamma_var_es`: `default_rng(seed)`, uma normal por
cenário, nesta ordem). Assim a reprecificação completa e o delta-gamma veem exatamente os mesmos spots, e a diferença
entre os dois VaR é só a aproximação de Taylor.

Os fatores conjuntos (vol, curva DI, spread do emissor, câmbio) e a covariância EWMA entram no B2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DU_ANO = 252


@dataclass(frozen=True)
class CenariosSpot:
    """Os spots chocados de um ativo no horizonte e como foram gerados."""

    ativo: str
    spot: float
    vol: float
    horizonte_du: int
    seed: int
    deriva_anual: float
    spots: np.ndarray = field(repr=False)

    @property
    def n(self) -> int:
        return int(len(self.spots))

    @property
    def horizonte(self) -> float:
        """Horizonte em anos (DU/252)."""
        return self.horizonte_du / DU_ANO

    def descricao(self) -> str:
        return (f"{self.n:,} cenários de spot do {self.ativo}: log-retorno normal em {self.horizonte_du} DU, vol "
                f"{self.vol:.2%}, deriva {self.deriva_anual:.2%} a.a., semente {self.seed}")


def cenarios_spot(ativo: str, spot: float, vol: float, *, horizonte_du: int = 1, n: int = 100_000, seed: int = 42,
                  deriva_anual: float = 0.0) -> CenariosSpot:
    """S_h = S_0 · exp((μ − σ²/2)·h + σ·√h·z), com z de `default_rng(seed).standard_normal(n)` (a conta do 03)."""
    valores = np.asarray([spot, vol, deriva_anual], dtype=float)
    if not np.isfinite(valores).all() or spot <= 0 or vol < 0:
        raise ValueError("spot positivo, vol não negativa e todos finitos")
    if int(horizonte_du) < 1 or int(n) < 2:
        raise ValueError("horizonte de pelo menos 1 DU e pelo menos 2 cenários")
    h = int(horizonte_du) / DU_ANO
    z = np.random.default_rng(seed).standard_normal(int(n))
    spots = float(spot) * np.exp((deriva_anual - 0.5 * vol**2) * h + vol * math.sqrt(h) * z)
    return CenariosSpot(ativo=ativo, spot=float(spot), vol=float(vol), horizonte_du=int(horizonte_du), seed=int(seed),
                        deriva_anual=float(deriva_anual), spots=spots)
