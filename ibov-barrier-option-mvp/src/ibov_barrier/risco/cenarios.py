"""Cenários dos fatores de risco (B1 do plano de COE).

Por enquanto, o fator é o spot de um ativo: log-retorno normal no horizonte, com a vol e a deriva informadas. Os
sorteios são os mesmos do delta-gamma do notebook 03 (`risk.delta_gamma_var_es`: `default_rng(seed)`, uma normal por
cenário, nesta ordem). Assim a reprecificação completa e o delta-gamma veem exatamente os mesmos spots, e a diferença
entre os dois VaR é só a aproximação de Taylor.

Os fatores conjuntos (spot, vol, curva DI, câmbio, spread do emissor) e a covariância EWMA entram no B2
(`cenarios_fatores`).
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


@dataclass(frozen=True)
class CenariosFatores:
    """Choques conjuntos dos fatores no horizonte (B2): normal multivariada com a covariância EWMA.

    `choques[f]`: log-retorno do spot (`spot`) e do câmbio (`cambio`), deslocamento da vol em decimal (`vol`) e da
    taxa e do spread do emissor em bp (`taxa`, `spread`).
    """

    ativo: str
    spot: float
    horizonte_du: int
    seed: int
    fatores: tuple[str, ...]
    covariancia: np.ndarray = field(repr=False)   # no horizonte (diária × horizonte_du)
    choques: dict = field(repr=False)
    par: str | None = None          # o câmbio chocado pelo fator `cambio` (USDBRL)
    cambio: float | None = None     # o câmbio de partida

    @property
    def n(self) -> int:
        return int(len(next(iter(self.choques.values()))))

    def spots(self) -> np.ndarray:
        """S_0 · exp(x − variância/2): o spot chocado sem deriva no horizonte."""
        i = self.fatores.index("spot")
        return self.spot * np.exp(self.choques["spot"] - 0.5 * self.covariancia[i, i])

    def cambios(self) -> np.ndarray:
        """X_0 · exp(x − variância/2): o câmbio chocado sem deriva no horizonte."""
        i = self.fatores.index("cambio")
        return self.cambio * np.exp(self.choques["cambio"] - 0.5 * self.covariancia[i, i])

    def descricao(self) -> str:
        return (f"{self.n:,} cenários conjuntos de {', '.join(self.fatores)} do {self.ativo} em {self.horizonte_du} DU "
                f"(normal multivariada, covariância EWMA), semente {self.seed}")


def cenarios_fatores(ativo: str, spot: float, covariancia, *, horizonte_du: int = 1, n: int = 100_000,
                     seed: int = 42, par: str | None = None, cambio: float | None = None) -> CenariosFatores:
    """Sorteia x ~ N(0, Σ·h) com Σ a covariância diária (`CovarianciaEWMA` ou DataFrame com os fatores no índice).

    Com o fator `cambio`, informe o `par` (USDBRL) e o `cambio` de partida."""
    matriz = getattr(covariancia, "matriz", covariancia)
    fatores = tuple(str(f) for f in matriz.index)
    if "spot" not in fatores:
        raise ValueError("a covariância precisa do fator 'spot'")
    if "cambio" in fatores and (not par or cambio is None or not np.isfinite(cambio) or cambio <= 0):
        raise ValueError("com o fator 'cambio', informe o par e o câmbio de partida (positivo)")
    if not np.isfinite(spot) or spot <= 0 or int(horizonte_du) < 1 or int(n) < 2:
        raise ValueError("spot positivo, horizonte de pelo menos 1 DU e pelo menos 2 cenários")
    sigma = matriz.to_numpy(dtype=float) * int(horizonte_du)
    try:
        fator = np.linalg.cholesky(sigma)
    except np.linalg.LinAlgError:
        raise ValueError("covariância não é positiva definida") from None
    z = np.random.default_rng(seed).standard_normal((int(n), len(fatores)))
    x = z @ fator.T
    return CenariosFatores(ativo=ativo, spot=float(spot), horizonte_du=int(horizonte_du), seed=int(seed),
                           fatores=fatores, covariancia=sigma, choques={f: x[:, j] for j, f in enumerate(fatores)},
                           par=par if "cambio" in fatores else None,
                           cambio=float(cambio) if "cambio" in fatores else None)
