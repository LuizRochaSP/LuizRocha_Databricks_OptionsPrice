"""Explicação diária do P&L (B4 do plano de COE).

O P&L real de um produto de ontem para hoje é V(hoje, com o tempo andado) − V(ontem), por reprecificação completa
nos dois mercados. Ele é explicado de três jeitos:

1. **Gregas (Taylor)**, as de ontem:

       ΔV ≈ δ·ΔS + ½·Γ·ΔS² + ν·Δσ + Θ + DV01·Δr + CS01·Δs + δ_X·ΔX

   O `residuo_taylor` mede o erro das gregas e os termos cruzados que a fórmula não tem.
2. **Reprecificação por fator**: cada fator sozinho, a partir de ontem. O `residuo_por_fator` são os termos cruzados
   (spot com vol, por exemplo) e a mudança de forma do mercado.
3. **Fatores juntos**: todos os deslocamentos de uma vez, a partir de ontem. O `residuo_forma` é só a mudança de
   forma da superfície e da curva, que os fatores paralelos do B2 não veem.

**Os fatores medidos entre os dois mercados** (no prazo que falta ao produto, o mesmo nos dois dias: o rolamento ao
longo do prazo fica no theta):
- ΔS: o spot;
- Δσ: a vol a strike fixo, lida no forward de ontem nas duas superfícies (a superfície do motor é sticky strike);
- Δr: a taxa da curva no prazo do produto, na convenção do `deslocar` da curva (efetiva na `CurvaDI`, que desloca os
  vértices; contínua na `CurvaPlana`), em bp;
- Δs: o spread do emissor, em bp; ΔX: o câmbio do `par`, se houver.

`explicar_serie` aplica isso a pregões seguidos do histórico, com um produto emitido em cada "ontem" (por exemplo, o
COE de participação no spot do dia), e `resumo_explicacao` mede os resíduos: é o critério do marco M5 ("resíduo
pequeno no histórico disponível").
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from ibov_barrier.produtos.base import Produto
from ibov_barrier.produtos.gregas import gregas
from ibov_barrier.produtos.mercado import CurvaPlana, EstadoMercado

DU_ANO = 252


@dataclass(frozen=True)
class ExplicacaoPnL:
    """O P&L de um dia e as três explicações (em R$, na moeda do produto)."""

    du: int
    valor_ontem: float
    valor_hoje: float
    variacoes: dict      # spot, vol (decimal), taxa (bp), spread (bp) e câmbio, se houver
    taylor: dict         # termo -> valor
    por_fator: dict      # fator -> valor
    conjunto: float      # todos os fatores juntos

    @property
    def pnl(self) -> float:
        return self.valor_hoje - self.valor_ontem

    @property
    def residuo_taylor(self) -> float:
        return self.pnl - sum(self.taylor.values())

    @property
    def residuo_por_fator(self) -> float:
        return self.pnl - sum(self.por_fator.values())

    @property
    def residuo_forma(self) -> float:
        return self.pnl - self.conjunto

    def linha(self) -> dict:
        """Achatado para uma tabela."""
        saida = {"du": self.du, **{f"d_{k}": v for k, v in self.variacoes.items()}, "valor_ontem": self.valor_ontem,
                 "pnl": self.pnl}
        saida.update({f"taylor_{k}": v for k, v in self.taylor.items()})
        saida["residuo_taylor"] = self.residuo_taylor
        saida.update({f"fator_{k}": v for k, v in self.por_fator.items()})
        saida.update({"residuo_por_fator": self.residuo_por_fator, "conjunto": self.conjunto,
                      "residuo_forma": self.residuo_forma})
        return saida


def _prazo_restante(produto: Produto, estado: EstadoMercado) -> float:
    tempos = [f.tempo for f in produto.fluxos()]
    if not tempos:
        raise ValueError("o produto não tem fluxos: não dá para saber o prazo")
    return max(tempos) - estado.tempo


def _forward(estado: EstadoMercado, ativo: str, prazo: float) -> float:
    m = estado.ativo(ativo)
    if hasattr(m.vol, "forward"):  # a superfície guarda o forward da rodada (sticky strike)
        return float(m.vol.forward(prazo))
    r = float(estado.curva(m.moeda).taxa_em(prazo))
    return float(m.spot) * math.exp((r - m.dividendos_em(prazo)) * prazo)


def _deslocamento_bp(curva_ontem, curva_hoje, prazo: float) -> float:
    """Δr no prazo, na convenção do `deslocar` da curva de ontem."""
    r0, r1 = float(curva_ontem.taxa_em(prazo)), float(curva_hoje.taxa_em(prazo))
    if isinstance(curva_ontem, CurvaPlana):
        return (r1 - r0) * 1e4
    return (math.expm1(r1) - math.expm1(r0)) * 1e4


def explicar_pnl(produto: Produto, ontem: EstadoMercado, hoje: EstadoMercado, *, ativo: str, moeda: str = "BRL",
                 par: str | None = None, dias_uteis: int = 1) -> ExplicacaoPnL:
    """O P&L do produto de `ontem` para `hoje` (com `dias_uteis` DU andados) e as três explicações.

    `hoje` é o mercado do dia, com o tempo de referência dele; o tempo andado entra aqui (`com_tempo`)."""
    if ontem.vetorial or hoje.vetorial:
        raise ValueError("os dois estados devem ser escalares")
    if int(dias_uteis) < 1:
        raise ValueError("pelo menos 1 DU entre ontem e hoje")
    dt = int(dias_uteis) / DU_ANO
    prazo = _prazo_restante(produto, ontem) - dt
    if prazo <= 0:
        raise ValueError("o produto vence antes de hoje")

    def valor(e: EstadoMercado) -> float:
        return float(produto.valor(e))

    hoje_andado = hoje.com_tempo(ontem.tempo + dt)
    v0, v1 = valor(ontem), valor(hoje_andado)
    m0, m1 = ontem.ativo(ativo), hoje.ativo(ativo)
    ds = float(m1.spot) - float(m0.spot)
    k = _forward(ontem, ativo, prazo)
    dvol = float(m1.vol_em(k, prazo)) - float(m0.vol_em(k, prazo))
    dr = _deslocamento_bp(ontem.curva(moeda), hoje.curva(moeda), prazo)
    dspread = float(hoje.spread_emissor_bp) - float(ontem.spread_emissor_bp)
    dx = float(hoje.cambio(par).spot) - float(ontem.cambio(par).spot) if par else 0.0
    variacoes = {"spot": ds, "vol": dvol, "taxa": dr, "spread": dspread}
    if par:
        variacoes["cambio"] = dx

    g = gregas(produto, ontem, dt=dt)
    taylor = {"delta": g.delta.get(ativo, 0.0) * ds, "gamma": 0.5 * g.gamma.get(ativo, 0.0) * ds * ds,
              "vega": g.vega.get(ativo, 0.0) * dvol * 100.0, "theta": g.theta, "taxa": g.dv01.get(moeda, 0.0) * dr,
              "spread": (g.cs01 or 0.0) * dspread}
    if par:
        taylor["cambio"] = g.delta_cambio.get(par, 0.0) * dx

    e_spot = ontem.com_spot(ativo, float(m1.spot))
    e_vol = ontem.com_choque_vol(ativo, float(m0.choque_vol) + dvol)
    e_taxa = ontem.com_curva(moeda, ontem.curva(moeda).deslocar(dr))
    e_spread = ontem.com_spread(float(hoje.spread_emissor_bp))
    por_fator = {"spot": valor(e_spot) - v0, "vol": valor(e_vol) - v0, "taxa": valor(e_taxa) - v0,
                 "tempo": valor(ontem.avancar(dt)) - v0, "spread": valor(e_spread) - v0}
    junto = (e_spot.com_choque_vol(ativo, float(m0.choque_vol) + dvol)
             .com_curva(moeda, ontem.curva(moeda).deslocar(dr)).com_spread(float(hoje.spread_emissor_bp)))
    if par:
        x1 = float(hoje.cambio(par).spot)
        por_fator["cambio"] = valor(ontem.com_cambio(par, x1)) - v0
        junto = junto.com_cambio(par, x1)
    conjunto = valor(junto.avancar(dt)) - v0
    return ExplicacaoPnL(du=int(dias_uteis), valor_ontem=v0, valor_hoje=v1, variacoes=variacoes, taylor=taylor,
                         por_fator=por_fator, conjunto=conjunto)


def explicar_serie(estados, fabricar, *, ativo: str, moeda: str = "BRL", par: str | None = None,
                   dias_uteis=None) -> pd.DataFrame:
    """A explicação do P&L em cada par de pregões seguidos.

    `estados`: `[(market_date, EstadoMercado)]` ou `[(market_date, run_id, EstadoMercado)]` (o `estados_diarios`),
    em ordem de data. `fabricar(estado_ontem)` devolve o produto emitido ontem (o COE no spot do dia, por exemplo).
    `dias_uteis(inicio, fim)`: DU em (inicio, fim]; padrão, o calendário da B3. Uma data que não é pregão da B3 sai
    antes (`attrs["fora_do_calendario"]`); um par que falha vai para `attrs["erros"]`, sem parar a série.
    """
    if dias_uteis is None:
        from ibov_barrier.produtos.rodada_spx import dias_uteis_b3 as dias_uteis
    pares = [(pd.Timestamp(e[0]), e[-1]) for e in estados]
    fora = [d.date() for d, _ in pares if dias_uteis(d.date() - timedelta(days=1), d.date()) != 1]
    pares = [(d, e) for d, e in pares if d.date() not in fora]
    linhas, erros = [], []
    for (d0, e0), (d1, e1) in zip(pares[:-1], pares[1:]):
        try:
            du = dias_uteis(d0.date(), d1.date())
            x = explicar_pnl(fabricar(e0), e0, e1, ativo=ativo, moeda=moeda, par=par, dias_uteis=du)
        except ValueError as exc:
            erros.append({"market_date": d1, "ontem": d0, "motivo": str(exc)})
            continue
        linhas.append({"market_date": d1, "ontem": d0, **x.linha()})
    tabela = pd.DataFrame(linhas)
    if len(tabela):
        tabela = tabela.set_index("market_date")
    tabela.attrs.update(fora_do_calendario=fora, erros=erros)
    return tabela


RESIDUOS = ("residuo_taylor", "residuo_por_fator", "residuo_forma")


def resumo_explicacao(tabela: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por resíduo: média do |resíduo|, Σ|resíduo| / Σ|P&L|, a fração da variância do P&L explicada
    (1 − Σresíduo² / Σ(P&L − média)²) e o maior |resíduo|, com a data."""
    pnl = tabela["pnl"].to_numpy(dtype=float)
    var_pnl = float(np.sum((pnl - pnl.mean()) ** 2))
    linhas = []
    for nome in RESIDUOS:
        r = tabela[nome].to_numpy(dtype=float)
        i = int(np.argmax(np.abs(r)))
        linhas.append({"residuo": nome, "media_abs": float(np.mean(np.abs(r))),
                       "fracao_do_pnl": float(np.sum(np.abs(r)) / np.sum(np.abs(pnl))),
                       "explicado": 1.0 - float(np.sum(r * r)) / var_pnl if var_pnl > 0 else float("nan"),
                       "maior": float(r[i]), "data_do_maior": tabela.index[i]})
    return pd.DataFrame(linhas).set_index("residuo")
