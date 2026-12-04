"""Ajuste conjunto do sorriso do Ibovespa (B4 do plano de COE).

**Por quê.** No prazo do COE (~107 DU), a superfície do notebook 01 tem um vencimento só, com 3 a 6 pontos fora do
dinheiro, quase todos de último negócio com 1 negócio (o boletim da B3 quase nunca traz bid e ask de fechamento). Em
61 dos 77 pregões até 01/12/2026, o cap (120%) ficou além do último strike, e a vol do cap era a da última call,
estendida plana. A vol nos strikes do produto pulava e voltava no dia seguinte (autocorrelação −0,52 no cap), e esse
ruído era metade do P&L diário do COE (B4).

**O ajuste do dia** (`ajustar_sorriso`) usa os pontos de todos os vencimentos de pelo menos `MIN_DU_AJUSTE` DU:

    vol = a(vencimento) + b·x + c·x²,   x = ln(K/F) / √T,

com a forma (b, c) comum aos vencimentos e só os pontos fora do dinheiro (quando a rodada traz o tipo). Cada ponto
pesa pelo número de negócios no mínimo quadrado (as linhas vão multiplicadas por √negócios, com pelo menos 1).
Uma segunda passada tira os pontos a mais de 3 desvios robustos do ajuste (pelo menos 3 pontos de vol). Com a
forma dada, só os níveis a(vencimento) são ajustados.

**A regra do produto** usa a forma mediana dos últimos `JANELA_FORMA` pregões (o dia e os anteriores, sem olhar o
futuro: `forma_mediana`) e o nível de cada vencimento com pelo menos `MIN_PONTOS_NIVEL` (3) pontos no dia, a mesma
exigência da superfície do dia. `superficie_ajustada` troca os pontos de cada vencimento pela grade de k do ajuste
(`GRADE_K`), dentro da faixa de x com dados no dia; fora dela, a regra de sempre da `SuperficieVol` (vol plana em
k). Os vencimentos mais curtos que `MIN_DU_AJUSTE` ficam com os pontos do dia. Um vencimento cujo nível faz a
variância total ATM (a²·T) cair mais de `TOLERANCIA_CALENDARIO` de um vencimento para o seguinte (arbitragem de
calendário) sai, começando pelo que tem menos pontos. Com o nível de 1 ponto, foi o caso do vencimento de 51 DU com
49% em 26/10/2026, entre 25% e 23% nos vizinhos; com 3 pontos, ele já fica de fora.

**Teste no histórico real** (02/12/2026, 77 pregões, COE de participação de 108 DU emitido a cada dia):

| Regra | Resíduo / P&L | Spearman | KS | Desvio da Δvol no cap | Autocorrelação | COE: diferença média |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pontos do dia (a do 01) | 49,5% | 0,850 | 0,079 | 2,25 pontos | −0,52 | — |
| Forma de 20 pregões, nível com ≥ 1 ponto | 12,2% | 0,988 | 0,053 | 1,35 ponto | −0,23 | −1.346 R$ por milhão |

A forma do dia, sem a mediana, varia demais (o b muda 0,06 por dia), e o resíduo só cai para 35%. O nível numa reta
em √T não serve: num pregão de eleição, a estrutura a termo não é uma reta, e a vol a 107 DU pulou 19 pontos.

**Nível com pelo menos 3 pontos** (03/12/2026, 78 pregões até 02/12). Com 1 ponto, o último vencimento do ajuste
tinha menos de 3 pontos em 55 pregões (em 01/12, o de 132 DU era um negócio só), e era ele que dava a vol dos prazos
mais longos. Com 3 pontos, depois do último vencimento com 3 pontos (90 DU na mediana) a vol fica plana em T:

| Nível | Δvol ATM 252 DU: desvio | Δvalor COE 252 DU: desvio | B4 108 DU: resíduo | Spearman | KS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Superfície do dia | 1,73 ponto | 9.301 R$ por milhão | — | — | — |
| ≥ 1 ponto | 1,87 ponto | 2.130 R$ por milhão | 12,2% | 0,988 | 0,052 |
| ≥ 3 pontos | 1,60 ponto | 1.529 R$ por milhão | 12,3% | 0,990 | 0,065 |

A regra híbrida (≥ 1 ponto até o último vencimento com 3, nenhum depois) deu os mesmos números nos 78 pregões.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_DU_AJUSTE = 10
"""Vencimentos mais curtos ficam fora do ajuste (e com os pontos do dia na superfície)."""
JANELA_FORMA = 20
"""Pregões da forma mediana: o dia e os 19 anteriores."""
MIN_PONTOS_NIVEL = 3
"""Pontos do dia, depois da segunda passada, para um vencimento ter nível (3 desde 03/12/2026; era 1)."""
GRADE_K = np.round(np.arange(-0.30, 0.3001, 0.02), 4)
"""Os k = ln(K/F) da superfície ajustada, em cada vencimento (dentro da faixa de x com dados no dia)."""
TOLERANCIA_CALENDARIO = 0.10
"""Queda relativa da variância total ATM, de um vencimento para o seguinte, a partir da qual um deles sai."""
_DESVIOS_FORA = 3.0
_LIMITE_FORA_MINIMO = 0.03
_VOL_MINIMA = 0.01
_COLUNAS = ["T", "tenor_bd", "log_moneyness", "implied_vol", "option_type", "trades"]


@dataclass(frozen=True)
class FormaSorriso:
    """A forma do sorriso em x = ln(K/F)/√T: vol − nível = b·x + c·x²."""

    b: float
    c: float


@dataclass(frozen=True)
class AjusteSorriso:
    """O ajuste de um dia.

    - `forma`: (b, c), ajustada no dia ou dada.
    - `niveis`, `pontos`, `du`: por T da superfície, o nível a, os pontos que ficaram e o DU do vencimento.
    - `x_min`, `x_max`: a faixa de x dos pontos que ficaram.
    - `fora`: pontos que a segunda passada tirou; `rms`: o erro quadrático médio do ajuste, pesado pelos negócios.
    """

    forma: FormaSorriso
    niveis: dict
    pontos: dict
    du: dict
    x_min: float
    x_max: float
    fora: int
    rms: float

    @property
    def total_pontos(self) -> int:
        return int(sum(self.pontos.values()))


def _fora_do_dinheiro(s: pd.DataFrame) -> pd.DataFrame:
    if "option_type" not in s.columns:
        return s
    tipo = s["option_type"].astype(str).str.strip().str.upper()
    k = s["log_moneyness"].astype(float)
    return s[((tipo == "CALL") & (k >= 0)) | ((tipo == "PUT") & (k < 0))]


def ajustar_sorriso(surface_data: pd.DataFrame, forma: FormaSorriso | None = None, *,
                    min_du: int = MIN_DU_AJUSTE) -> AjusteSorriso:
    """O ajuste conjunto de um dia (ver o docstring do módulo). `surface_data` tem as colunas do notebook 01
    (`T`, `tenor_bd`, `log_moneyness`, `implied_vol`; `option_type` e `trades`, se houver)."""
    p = _fora_do_dinheiro(surface_data.dropna(subset=["T", "tenor_bd", "log_moneyness", "implied_vol"]))
    p = p[(p["tenor_bd"].astype(float) >= min_du) & (p["implied_vol"].astype(float) > 0) & (p["T"].astype(float) > 0)]
    if len(p) < 3:
        raise ValueError(f"o ajuste do sorriso precisa de pelo menos 3 pontos com {min_du} DU ou mais; há {len(p)}")
    t = p["T"].to_numpy(dtype=float)
    x = p["log_moneyness"].to_numpy(dtype=float) / np.sqrt(t)
    v = p["implied_vol"].to_numpy(dtype=float)
    negocios = p["trades"].to_numpy(dtype=float) if "trades" in p.columns else np.ones(len(p))
    w = np.sqrt(np.maximum(np.nan_to_num(negocios, nan=0.0), 1.0))
    ts, j = np.unique(t, return_inverse=True)
    du = {float(a): int(round(float(b))) for a, b in zip(t, p["tenor_bd"].to_numpy(dtype=float))}

    nivel = np.zeros((len(v), len(ts)))
    nivel[np.arange(len(v)), j] = 1.0
    quadrado = np.column_stack([x, x * x])
    if forma is None:
        if len(np.unique(x)) < 3:
            raise ValueError("o ajuste da forma precisa de pelo menos 3 valores de x")
        y, desenho = v, np.column_stack([nivel, quadrado])
    else:
        y, desenho = v - quadrado @ np.array([forma.b, forma.c]), nivel

    def coeficientes(fica: np.ndarray) -> np.ndarray:
        return np.linalg.lstsq(desenho[fica] * w[fica, None], y[fica] * w[fica], rcond=None)[0]

    coef = coeficientes(np.ones(len(v), dtype=bool))
    residuo = y - desenho @ coef
    limite = max(_DESVIOS_FORA * 1.4826 * float(np.median(np.abs(residuo))), _LIMITE_FORA_MINIMO)
    fica = np.abs(residuo) <= limite
    coef = coeficientes(fica)
    residuo = y - desenho @ coef
    if forma is None:
        forma = FormaSorriso(float(coef[-2]), float(coef[-1]))
    pontos = {float(a): int((fica & (j == i)).sum()) for i, a in enumerate(ts)}
    niveis = {float(a): float(coef[i]) if pontos[float(a)] else float("nan") for i, a in enumerate(ts)}
    return AjusteSorriso(forma=forma, niveis=niveis, pontos=pontos, du=du, x_min=float(x[fica].min()),
                         x_max=float(x[fica].max()), fora=int((~fica).sum()),
                         rms=float(np.sqrt(np.average(residuo[fica] ** 2, weights=w[fica] ** 2))))


def forma_mediana(formas: Sequence[FormaSorriso]) -> FormaSorriso:
    """A mediana de b e de c (cada um separado)."""
    if not formas:
        raise ValueError("forma_mediana precisa de pelo menos uma forma")
    return FormaSorriso(float(np.median([f.b for f in formas])), float(np.median([f.c for f in formas])))


def _sem_arbitragem_de_calendario(ts: list, niveis: list, pontos: list, tolerancia: float) -> list:
    """Índices dos vencimentos que ficam: a variância total ATM (a²·T) não cai mais que `tolerancia` (relativa) de
    um vencimento para o seguinte. Na queda, sai o de menos pontos (no empate, o mais longo)."""
    ficam = list(range(len(ts)))
    while True:
        for i in range(len(ficam) - 1):
            a, b = ficam[i], ficam[i + 1]
            wa = max(niveis[a], _VOL_MINIMA) ** 2 * ts[a]
            wb = max(niveis[b], _VOL_MINIMA) ** 2 * ts[b]
            if wb < (1.0 - tolerancia) * wa:
                ficam.remove(a if pontos[a] < pontos[b] else b)
                break
        else:
            return ficam


def superficie_ajustada(surface_data: pd.DataFrame, ajuste: AjusteSorriso, *,
                        min_pontos_nivel: int = MIN_PONTOS_NIVEL, grade: np.ndarray = GRADE_K,
                        min_du: int = MIN_DU_AJUSTE,
                        tolerancia_calendario: float = TOLERANCIA_CALENDARIO) -> pd.DataFrame:
    """A `surface_data` com a grade do ajuste no lugar dos pontos dos vencimentos de pelo menos `min_du` DU (ver o
    docstring do módulo). Os DU dos vencimentos que saíram pela arbitragem de calendário ficam em
    `attrs["fora_do_calendario"]`."""
    curtos = surface_data[surface_data["tenor_bd"].astype(float) < min_du]
    curtos = curtos.reindex(columns=_COLUNAS)
    curtos = curtos.assign(option_type=curtos["option_type"].fillna(""), trades=curtos["trades"].fillna(0.0))
    candidatos = sorted(t for t, a in ajuste.niveis.items()
                        if ajuste.pontos[t] >= min_pontos_nivel and np.isfinite(a))
    ficam = _sem_arbitragem_de_calendario(candidatos, [ajuste.niveis[t] for t in candidatos],
                                          [ajuste.pontos[t] for t in candidatos], tolerancia_calendario)
    linhas = []
    for t in (candidatos[i] for i in ficam):
        x = np.asarray(grade, dtype=float) / np.sqrt(t)
        dentro = (x >= ajuste.x_min - 1e-12) & (x <= ajuste.x_max + 1e-12)
        k, x = np.asarray(grade, dtype=float)[dentro], x[dentro]
        vol = np.clip(ajuste.niveis[t] + ajuste.forma.b * x + ajuste.forma.c * x * x, _VOL_MINIMA, None)
        linhas += [{"T": t, "tenor_bd": float(ajuste.du[t]), "log_moneyness": float(ki), "implied_vol": float(vi),
                    "option_type": "CALL" if ki >= 0 else "PUT", "trades": 1.0} for ki, vi in zip(k, vol)]
    partes = [f for f in (curtos, pd.DataFrame(linhas, columns=_COLUNAS)) if len(f)]
    saida = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(columns=_COLUNAS)
    saida.attrs["fora_do_calendario"] = [ajuste.du[candidatos[i]] for i in range(len(candidatos)) if i not in ficam]
    return saida
