"""Fatores de risco do Ibovespa e a covariância EWMA (B2 do plano de COE, primeira parte).

Os fatores saem do próprio histórico (`tabelas.ler_historico` → `diario`): uma rodada aprovada por pregão.

| Fator | Série | Variação diária |
| :--- | :--- | :--- |
| `spot` | spot do Ibovespa do RESULTS | log-retorno |
| `vol` | vol ATM (no forward) no prazo `prazo_vol_du`, pela mesma regra da vol do COE | em pontos de vol (decimal) |
| `taxa` | taxa DI pré efetiva no prazo `prazo_taxa_du`, pela curva do RESULTS | em bp |

O mercado de cada pregão é reconstruído com `estado_ibov` a partir das tabelas do histórico: a superfície e a curva são
as que o COE usaria naquele dia.

**Buracos.** Entre dois pregões do histórico pode faltar um dia (sem rodada aprovada). A variação entre eles vale por
`n` dias úteis da B3; ela entra dividida por √n, a variação diária equivalente.

**Covariância EWMA** (RiskMetrics): Σ_t = λ·Σ_{t-1} + (1 − λ)·x_t·x_tᵀ, média zero, λ = 0,94. Começa na covariância
amostral das primeiras `inicio` variações. O peso efetivo fica nas últimas ~1/(1 − λ) ≈ 17 observações.

**Choques de evento.** As eleições de 2026 deixaram variações reais muito acima do normal (05/10: Ibovespa +7,4%,
DI −33 bp; 26/10: Ibovespa −14,9%, DI +89 bp, vol −5,6 pontos). A EWMA as mantém, como deve. Para o risco "de tempos
normais", `covariancia_ewma(..., aparar=k)` corta cada variação em ±k desvios robustos (1,4826 × mediana dos desvios
absolutos) antes da recursão e lista o que cortou; `eventos` lista os dias acima desse limite. Os choques de evento
ficam para os cenários históricos (`pnl_historico`, em `var.py`): cada variação real aplicada ao produto de hoje.

Fatores conjuntos do S&P 500 e do câmbio (séries do notebook 09) e o spread do emissor ficam para a segunda parte.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ibov_barrier.risco.tabelas import Historico

DU_ANO = 252
FATORES = ("spot", "vol", "taxa")
LAMBDA_EWMA = 0.94


def objetos_da_execucao(historico: Historico, run_id: str, mercado: str = "ibov") -> dict:
    """Os objetos de um RESULTS do Ibovespa (metadata, curve, surface_data) remontados das tabelas do histórico, no
    formato que `estado_ibov` lê."""
    if mercado != "ibov":
        raise NotImplementedError("por enquanto, só o Ibovespa (o S&P 500 entra na segunda parte do B2)")
    e = historico.execucoes
    linha = e[(e["mercado"] == mercado) & (e["run_id"] == run_id)]
    if linha.empty:
        raise KeyError(f"execução {mercado}/{run_id} não está no histórico")
    linha = linha.iloc[0]
    sup = historico.superficie
    sup = sup[(sup["mercado"] == mercado) & (sup["run_id"] == run_id)]
    curva = historico.curva
    curva = curva[(curva["mercado"] == mercado) & (curva["run_id"] == run_id)]
    superficie = pd.DataFrame({"T": sup["T"].astype(float), "tenor_bd": sup["du"].astype(float),
                               "log_moneyness": sup["k"].astype(float), "implied_vol": sup["vol"].astype(float)})
    if sup["tipo"].notna().all():
        superficie["option_type"] = sup["tipo"].to_numpy()
    if "negocios" in sup.columns and sup["negocios"].notna().all():
        superficie["trades"] = sup["negocios"].astype(float).to_numpy()
    return {"metadata": {"market_date": pd.Timestamp(linha["market_date"]).date().isoformat(),
                         "spot": float(linha["spot"]), "schema_version": linha["schema_results"]},
            "curve": pd.DataFrame({"tenor_bd": curva["du"].astype(float), "r_cont": curva["r"].astype(float),
                                   "q_cont": curva["q"].astype(float)}),
            "surface_data": superficie.reset_index(drop=True)}


def series_diarias(historico: Historico, *, prazo_vol_du: int = 63, prazo_taxa_du: int = 126) -> pd.DataFrame:
    """Uma linha por pregão (a rodada aprovada mais nova): spot, vol ATM e taxa DI pré efetiva nos prazos pedidos.

    `historico` pode ser o completo ou já o `diario(h, "ibov")`.

    Um pregão cujo mercado não se remonta (a curva das rodadas de 21 a 24/09/2026, na transição do schema, tem menos
    de 2 vértices válidos) sai da série e fica em `attrs["descartadas"]`, com o motivo: nas variações, vira buraco.
    """
    from ibov_barrier.produtos.rodada import estado_ibov
    from ibov_barrier.risco.tabelas import diario

    dia = diario(historico, "ibov")
    linhas, descartadas = [], []
    for run_id, data in zip(dia.execucoes["run_id"], dia.execucoes["market_date"]):
        try:
            estado = estado_ibov(objetos_da_execucao(dia, run_id))
        except ValueError as exc:  # dado da rodada (curva ou superfície) que não monta um mercado
            descartadas.append({"market_date": pd.Timestamp(data), "run_id": run_id, "motivo": str(exc)})
            continue
        mercado = estado.ativo("IBOV")
        prazo_vol = prazo_vol_du / DU_ANO
        superficie = mercado.vol
        vol = superficie.cotada(superficie.forward(prazo_vol), prazo_vol)[0] if callable(superficie) else superficie
        taxa = float(np.expm1(estado.curva("BRL").taxa_em(prazo_taxa_du / DU_ANO)))
        linhas.append({"market_date": pd.Timestamp(data), "run_id": run_id, "spot": float(mercado.spot),
                       "vol": float(vol), "taxa": taxa})
    serie = pd.DataFrame(linhas, columns=["market_date", "run_id", "spot", "vol", "taxa"]).set_index("market_date")
    serie.attrs.update(prazo_vol_du=int(prazo_vol_du), prazo_taxa_du=int(prazo_taxa_du), descartadas=descartadas)
    return serie


def variacoes(series: pd.DataFrame, *, dias_uteis=None) -> pd.DataFrame:
    """Variações diárias equivalentes entre pregões seguidos do histórico: log-retorno do spot, variação da vol (em
    decimal) e da taxa (em bp), divididas por √n quando os pregões distam n dias úteis da B3.

    `dias_uteis(inicio, fim)`: DU em (inicio, fim]; padrão, o calendário da B3 (`dias_uteis_b3`).

    Uma data de mercado que não é pregão da B3 (feriado, fim de semana) é dado errado: sai da série antes das
    variações e fica listada em `attrs["fora_do_calendario"]`.
    """
    from datetime import timedelta

    if dias_uteis is None:
        from ibov_barrier.produtos.rodada_spx import dias_uteis_b3 as dias_uteis
    s = series.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    pregao = [dias_uteis(d.date() - timedelta(days=1), d.date()) == 1 for d in s.index]
    fora = [d.date() for d, ok in zip(s.index, pregao) if not ok]
    s = s[pregao]
    if len(s) < 2:
        vazia = pd.DataFrame(columns=["du", *FATORES])
        vazia.attrs["fora_do_calendario"] = fora
        return vazia
    datas = [d.date() for d in s.index]
    du = np.array([dias_uteis(a, b) for a, b in zip(datas[:-1], datas[1:])], dtype=float)
    escala = 1.0 / np.sqrt(du)
    saida = pd.DataFrame({"du": du.astype(int),
                          "spot": np.diff(np.log(s["spot"].to_numpy(dtype=float))) * escala,
                          "vol": np.diff(s["vol"].to_numpy(dtype=float)) * escala,
                          "taxa": np.diff(s["taxa"].to_numpy(dtype=float)) * 1e4 * escala},
                         index=s.index[1:])
    saida.attrs["fora_do_calendario"] = fora
    return saida


@dataclass(frozen=True)
class CovarianciaEWMA:
    """Covariância diária dos fatores (EWMA) e o que a acompanha."""

    fatores: tuple[str, ...]
    matriz: pd.DataFrame          # diária, nas unidades das variações (log-retorno, decimal de vol, bp)
    lam: float
    observacoes: int
    ultima_data: pd.Timestamp | None
    aparar: float | None = None       # k desvios robustos; None = sem corte
    aparados: tuple = ()              # (data, fator, variação, valor usado) das variações cortadas

    @property
    def desvios(self) -> pd.Series:
        """Desvio diário de cada fator."""
        return pd.Series(np.sqrt(np.diag(self.matriz.to_numpy())), index=list(self.fatores))

    @property
    def correlacoes(self) -> pd.DataFrame:
        d = self.desvios.to_numpy()
        corr = self.matriz.to_numpy() / np.outer(d, d)
        return pd.DataFrame(corr, index=list(self.fatores), columns=list(self.fatores))

    def resumo(self) -> pd.DataFrame:
        """Desvio diário e anualizado (√252) por fator, nas unidades de cada um."""
        d = self.desvios
        return pd.DataFrame({"desvio_diario": d, "desvio_anual": d * math.sqrt(DU_ANO)})


def desvio_robusto(x) -> float:
    """1,4826 × mediana dos desvios absolutos: o desvio-padrão de uma normal, sem o peso dos pontos fora da curva."""
    x = np.asarray(x, dtype=float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def eventos(variacoes_diarias: pd.DataFrame, *, k: float = 5.0, fatores=FATORES) -> pd.DataFrame:
    """Os dias em que algum fator passou de k desvios robustos: as variações, quantos desvios e quais fatores."""
    v = variacoes_diarias.dropna(subset=list(fatores))
    linhas = []
    limites = {f: k * desvio_robusto(v[f]) for f in fatores}
    for data, linha in v.iterrows():
        acima = [f for f in fatores if limites[f] > 0 and abs(linha[f]) > limites[f]]
        if acima:
            linhas.append({"market_date": data, "du": linha.get("du"), **{f: linha[f] for f in fatores},
                           **{f"desvios_{f}": linha[f] / (limites[f] / k) for f in fatores},
                           "fatores": ", ".join(acima)})
    colunas = ["market_date", "du", *fatores, *[f"desvios_{f}" for f in fatores], "fatores"]
    return pd.DataFrame(linhas, columns=colunas)


def covariancia_ewma(variacoes_diarias: pd.DataFrame, *, fatores=FATORES, lam: float = LAMBDA_EWMA,
                     inicio: int = 10, aparar: float | None = None) -> CovarianciaEWMA:
    """Σ_t = λ·Σ_{t-1} + (1 − λ)·x_t·x_tᵀ (média zero), a partir da covariância amostral (média zero) das primeiras
    `inicio` variações.

    `aparar=k`: antes, corta cada variação em ±k desvios robustos do seu fator (o risco "de tempos normais", sem os
    choques de evento); o que foi cortado fica em `aparados`."""
    if not 0.0 < lam < 1.0:
        raise ValueError("lambda entre 0 e 1")
    if aparar is not None and aparar <= 0:
        raise ValueError("aparar deve ser positivo (em desvios robustos)")
    v = variacoes_diarias.dropna(subset=list(fatores))
    x = v[list(fatores)].to_numpy(dtype=float)
    if len(x) < max(inicio, 2):
        raise ValueError(f"poucas variações para a covariância: {len(x)} (mínimo {max(inicio, 2)})")
    aparados = []
    if aparar is not None:
        x = x.copy()
        for j, f in enumerate(fatores):
            limite = aparar * desvio_robusto(x[:, j])
            for i in np.flatnonzero(np.abs(x[:, j]) > limite):
                usado = float(np.sign(x[i, j]) * limite)
                aparados.append((v.index[i], f, float(x[i, j]), usado))
                x[i, j] = usado
    sigma = x[:inicio].T @ x[:inicio] / inicio
    for linha in x[inicio:]:
        sigma = lam * sigma + (1.0 - lam) * np.outer(linha, linha)
    nomes = list(fatores)
    ultima = variacoes_diarias.dropna(subset=nomes).index[-1] if len(x) else None
    return CovarianciaEWMA(fatores=tuple(nomes), matriz=pd.DataFrame(sigma, index=nomes, columns=nomes), lam=float(lam),
                           observacoes=int(len(x)), ultima_data=ultima, aparar=aparar,
                           aparados=tuple(sorted(aparados, key=lambda a: (a[0], a[1]))))
