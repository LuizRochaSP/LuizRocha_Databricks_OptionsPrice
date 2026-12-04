"""VaR e ES por reprecificação completa (B1 do plano de COE).

P&L de cada cenário = V(estado chocado) − V(estado base), sem aproximação de Taylor. Funciona com qualquer `Produto`
ou carteira da interface (`produtos/`):

- **Fórmula fechada** (vanilla, call spread, digital, título, COE de participação, Quanto): avaliação direta e
  vetorial, todos os cenários de uma vez.
- **Monte Carlo** (barreiras, toques): o pricer roda numa grade de spots que cobre os cenários, com a mesma semente
  em todos os pontos (os mesmos números aleatórios deixam a curva V(S) lisa), e a interpolação PCHIP dá o valor em
  cada cenário. O spot base é um nó da grade, então o P&L no spot base é zero.

**Toque da barreira dentro do horizonte.** Uma barreira pode ser tocada entre hoje e o horizonte mesmo que o spot do
horizonte termine do lado de dentro. Pela ponte browniana, para uma barreira de baixa H < S_0 e S_h > H,

    P(toque | S_0, S_h) = exp(−2·ln(S_0/H)·ln(S_h/H) / (σ²·h)),

e P = 1 se S_h já passou de H (de alta, troca-se ln(S/H) por ln(H/S)). Cada cenário sorteia o toque com essa
probabilidade (semente própria: `seed + 1`). No knock-out tocado, o valor vira o rebate trazido a valor presente; no
knock-in tocado, a vanilla equivalente. Por enquanto vale para uma barreira simples sozinha; numa carteira com
barreira, levanta `NotImplementedError` (estruturas com barreira entram na fase C).

**Convenção** (a mesma do `risk.delta_gamma_var_es` do notebook 03): perdas = −P&L; VaR = quantil das perdas no nível
de confiança; ES = média das perdas a partir do VaR; os dois com piso zero.

`var_delta_gamma` dá o delta-gamma nos mesmos cenários, e `comparar` põe os dois métodos lado a lado: é a comparação
que fecha o marco M4.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ibov_barrier.produtos.adaptadores import BarreiraSimples, NoTouch, OneTouch, Vanilla, _MonteCarlo, _parametros
from ibov_barrier.produtos.base import Carteira, Produto
from ibov_barrier.produtos.mercado import EstadoMercado
from ibov_barrier.risco.cenarios import CenariosSpot

CONFIANCA = 0.99
PONTOS_GRADE = 21  # com 41, o VaR do contrato de referência muda 0,014% e o tempo dobra


@dataclass(frozen=True)
class ResultadoVaR:
    """VaR e ES de um método, com o P&L por cenário (fora do `repr` e do `como_dict`)."""

    metodo: str             # "reprecificacao" ou "delta_gamma"
    confianca: float
    var: float
    es: float
    pnl_medio: float
    pnl_desvio: float
    valor_base: float
    cenarios: int
    avaliacao: str
    toques: int = 0         # cenários em que a barreira foi tocada dentro do horizonte
    pnl: np.ndarray | None = field(default=None, repr=False)

    def como_dict(self) -> dict:
        return {"metodo": self.metodo, "confianca": self.confianca, "var": self.var, "expected_shortfall": self.es,
                "pnl_mean": self.pnl_medio, "pnl_std": self.pnl_desvio, "valor_base": self.valor_base,
                "scenarios": self.cenarios, "avaliacao": self.avaliacao, "toques_barreira": self.toques}


def var_es(pnl: np.ndarray, confianca: float = CONFIANCA) -> tuple[float, float]:
    """(VaR, ES) das perdas = −P&L, com piso zero (a conta do `risk.delta_gamma_var_es`)."""
    if not 0.0 < confianca < 1.0:
        raise ValueError("confiança entre 0 e 1")
    perdas = -np.asarray(pnl, dtype=float)
    if perdas.size < 2 or not np.isfinite(perdas).all():
        raise ValueError("P&L precisa de pelo menos 2 cenários finitos")
    var = float(np.quantile(perdas, confianca))
    cauda = perdas[perdas >= var]
    es = float(cauda.mean()) if cauda.size else var
    return max(var, 0.0), max(es, 0.0)


def _resultado(metodo: str, pnl: np.ndarray, confianca: float, valor_base: float, avaliacao: str,
               toques: int = 0) -> ResultadoVaR:
    var, es = var_es(pnl, confianca)
    return ResultadoVaR(metodo=metodo, confianca=float(confianca), var=var, es=es, pnl_medio=float(pnl.mean()),
                        pnl_desvio=float(pnl.std(ddof=1)), valor_base=float(valor_base), cenarios=int(pnl.size),
                        avaliacao=avaliacao, toques=int(toques), pnl=pnl)


# --------------------------------------------------------------------------------------------- avaliação

def _folhas(produto) -> list:
    """Os produtos sem pernas dentro de `produto` (carteiras e COEs abertos)."""
    if isinstance(produto, Carteira):
        return [f for _, p in produto.pernas for f in _folhas(p)]
    pernas = getattr(produto, "pernas", None)
    if callable(pernas):
        return _folhas(pernas())
    return [produto]


def _conferir(estado: EstadoMercado, cenarios: CenariosSpot) -> None:
    if estado.vetorial:
        raise ValueError("o estado base deve ser escalar (os cenários vêm de `cenarios`)")
    spot = float(estado.ativo(cenarios.ativo).spot)
    if not math.isclose(spot, cenarios.spot, rel_tol=1e-12):
        raise ValueError(f"os cenários partem do spot {cenarios.spot}, e o estado tem {spot}")


def _grade(cenarios: CenariosSpot, pontos: int) -> np.ndarray:
    """Spots igualmente espaçados em log entre o menor e o maior cenário (com 1% de folga), mais o spot base."""
    if pontos < 5:
        raise ValueError("a grade precisa de pelo menos 5 pontos")
    baixo, alto = float(cenarios.spots.min()), float(cenarios.spots.max())
    baixo, alto = min(baixo, cenarios.spot) * 0.99, max(alto, cenarios.spot) * 1.01
    nos = np.exp(np.linspace(math.log(baixo), math.log(alto), int(pontos)))
    return np.unique(np.append(nos, cenarios.spot))


def valores_nos_cenarios(produto: Produto, estado: EstadoMercado, cenarios: CenariosSpot, *,
                         pontos_grade: int = PONTOS_GRADE) -> tuple[np.ndarray, float, str]:
    """(valor em cada cenário, valor base, como foi avaliado)."""
    from scipy.interpolate import PchipInterpolator

    _conferir(estado, cenarios)
    ativo = cenarios.ativo
    if not any(isinstance(f, _MonteCarlo) for f in _folhas(produto)):
        base = float(produto.valor(estado))
        valores = np.asarray(produto.valor(estado.com_spot(ativo, cenarios.spots)), dtype=float)
        return valores, base, "direta (fórmula fechada, todos os cenários de uma vez)"
    grade = _grade(cenarios, pontos_grade)
    nos = np.array([float(produto.valor(estado.com_spot(ativo, float(s)))) for s in grade])
    curva = PchipInterpolator(grade, nos)
    base = float(nos[np.searchsorted(grade, cenarios.spot)])
    return (np.asarray(curva(cenarios.spots), dtype=float), base,
            f"grade de {len(grade)} spots com interpolação PCHIP (Monte Carlo com a mesma semente em todos)")


def probabilidade_de_toque(barreira: float, direcao: str, cenarios: CenariosSpot) -> np.ndarray:
    """P(toque | S_0, S_h) pela ponte browniana, com a vol e o horizonte dos cenários."""
    s0, sh, h = cenarios.spot, cenarios.spots, float(barreira)
    if direcao == "down":
        if s0 <= h:
            raise ValueError("barreira de baixa já tocada no spot base")
        passou, a, b = sh <= h, math.log(s0 / h), np.log(np.maximum(sh, h) / h)
    elif direcao == "up":
        if s0 >= h:
            raise ValueError("barreira de alta já tocada no spot base")
        passou, a, b = sh >= h, math.log(h / s0), np.log(h / np.minimum(sh, h))
    else:
        raise ValueError("direção 'down' ou 'up'")
    variancia = cenarios.vol**2 * cenarios.horizonte
    if variancia <= 0:
        return passou.astype(float)
    return np.where(passou, 1.0, np.exp(-2.0 * a * b / variancia))


def _com_toque(produto, estado: EstadoMercado, cenarios: CenariosSpot,
               valores: np.ndarray) -> tuple[np.ndarray, int]:
    folhas = _folhas(produto)
    if any(isinstance(f, (OneTouch, NoTouch)) for f in folhas):
        raise NotImplementedError("toques (one-touch, no-touch) no VaR por reprecificação: fase C")
    barreiras = [f for f in folhas if isinstance(f, BarreiraSimples)]
    if not barreiras:
        return valores, 0
    if not isinstance(produto, BarreiraSimples):
        raise NotImplementedError("toque da barreira dentro do horizonte numa carteira: fase C")
    p = probabilidade_de_toque(produto.barreira, produto.direcao, cenarios)
    tocou = np.random.default_rng(cenarios.seed + 1).random(cenarios.n) < p
    if not tocou.any():
        return valores, 0
    valores = valores.copy()
    prazo = produto.vencimento - estado.tempo
    if produto.knock == "out":
        par = _parametros(estado, produto.ativo, produto.strike, prazo, produto.quanto)
        valores[tocou] = produto.rebate * par.fator * math.exp(-float(par.taxa) * prazo)
    else:  # knock-in tocado: vira a vanilla
        vanilla = Vanilla(ativo=produto.ativo, strike=produto.strike, vencimento=produto.vencimento,
                          tipo=produto.tipo, quanto=produto.quanto)
        valores[tocou] = np.asarray(vanilla.valor(estado.com_spot(produto.ativo, cenarios.spots[tocou])), dtype=float)
    return valores, int(tocou.sum())


# --------------------------------------------------------------------------------------------- VaR

def var_reprecificacao(produto: Produto, estado: EstadoMercado, cenarios: CenariosSpot, *,
                       confianca: float = CONFIANCA, pontos_grade: int = PONTOS_GRADE) -> ResultadoVaR:
    """VaR e ES por reprecificação completa nos cenários de spot."""
    valores, base, avaliacao = valores_nos_cenarios(produto, estado, cenarios, pontos_grade=pontos_grade)
    valores, toques = _com_toque(produto, estado, cenarios, valores)
    if toques:
        avaliacao += f"; barreira tocada dentro do horizonte em {toques} cenário(s) (ponte browniana)"
    return _resultado("reprecificacao", valores - base, confianca, base, avaliacao, toques)


def var_delta_gamma(delta: float, gamma: float, cenarios: CenariosSpot, *, confianca: float = CONFIANCA,
                    valor_base: float = float("nan")) -> ResultadoVaR:
    """P&L = δ·ΔS + ½·Γ·ΔS² nos mesmos cenários (a conta do notebook 03)."""
    if not np.isfinite([delta, gamma]).all():
        raise ValueError("delta e gamma devem ser finitos")
    ds = cenarios.spots - cenarios.spot
    pnl = float(delta) * ds + 0.5 * float(gamma) * ds**2
    return _resultado("delta_gamma", pnl, confianca, valor_base, "aproximação de Taylor de 2ª ordem no spot")


def comparar(produto: Produto, estado: EstadoMercado, cenarios: CenariosSpot, *, delta: float | None = None,
             gamma: float | None = None, confianca: float = CONFIANCA,
             pontos_grade: int = PONTOS_GRADE) -> tuple[pd.DataFrame, ResultadoVaR, ResultadoVaR]:
    """Os dois métodos nos mesmos cenários. Sem delta e gamma, eles saem das `gregas` da interface (diferenças
    finitas centrais de 1% no spot)."""
    cheio = var_reprecificacao(produto, estado, cenarios, confianca=confianca, pontos_grade=pontos_grade)
    if delta is None or gamma is None:
        from ibov_barrier.produtos.gregas import gregas

        g = gregas(produto, estado)
        delta = g.delta.get(cenarios.ativo, 0.0) if delta is None else delta
        gamma = g.gamma.get(cenarios.ativo, 0.0) if gamma is None else gamma
    taylor = var_delta_gamma(delta, gamma, cenarios, confianca=confianca, valor_base=cheio.valor_base)
    linhas = []
    for r in (cheio, taylor):
        linhas.append({"metodo": r.metodo, "var": r.var, "es": r.es, "pnl_medio": r.pnl_medio,
                       "pnl_desvio": r.pnl_desvio, "toques": r.toques, "avaliacao": r.avaliacao})
    tabela = pd.DataFrame(linhas)
    tabela.attrs["diferenca_var"] = cheio.var - taylor.var
    tabela.attrs["diferenca_var_relativa"] = (cheio.var / taylor.var - 1.0) if taylor.var > 0 else float("nan")
    tabela.attrs["delta"], tabela.attrs["gamma"] = float(delta), float(gamma)
    return tabela, cheio, taylor


def var_contrato_referencia(market, contract, *, delta: float, gamma: float, paths: int, steps: int, seed: int,
                            monitoring: str, horizon_days: int = 1, confidence_level: float = CONFIANCA,
                            scenarios: int = 100_000, risk_seed: int = 42, annual_drift: float = 0.0,
                            ativo: str = "IBOV", pontos_grade: int = PONTOS_GRADE) -> tuple[dict, ResultadoVaR,
                                                                                            ResultadoVaR]:
    """O VaR da call down-and-out de referência do notebook 03 pelos dois métodos, nos mesmos cenários.

    `market` e `contract` são os `MarketData` e `BarrierContract` do 03; `delta` e `gamma`, as gregas que o 03 já
    calcula (o delta-gamma daqui repete o VaR de sempre, cenário a cenário). A reprecificação usa a `BarreiraSimples`
    com a simulação do RESULTS (caminhos, passos, semente, monitoramento) numa grade de spots.

    Devolve o bloco `var_comparacao` do RISK e os dois resultados.
    """
    from ibov_barrier.produtos.mercado import EstadoMercado
    from ibov_barrier.risco.cenarios import cenarios_spot

    estado = EstadoMercado.simples(float(market.spot), float(market.rate), float(market.volatility),
                                   float(market.dividend_yield), ativo=ativo)
    doc = BarreiraSimples(ativo=ativo, strike=float(contract.strike), barreira=float(contract.barrier),
                          vencimento=float(contract.maturity), caminhos=int(paths), passos=int(steps),
                          semente=int(seed), monitoramento=str(monitoring))
    cen = cenarios_spot(ativo, float(market.spot), float(market.volatility), horizonte_du=int(horizon_days),
                        n=int(scenarios), seed=int(risk_seed), deriva_anual=float(annual_drift))
    cheio = var_reprecificacao(doc, estado, cen, confianca=confidence_level, pontos_grade=pontos_grade)
    taylor = var_delta_gamma(delta, gamma, cen, confianca=confidence_level, valor_base=cheio.valor_base)
    bloco = {"cenarios": cen.descricao(), "delta_gamma": taylor.como_dict(), "reprecificacao": cheio.como_dict(),
             "diferenca_var": cheio.var - taylor.var,
             "diferenca_var_relativa": (cheio.var / taylor.var - 1.0) if taylor.var > 0 else None}
    return bloco, cheio, taylor


FATORES_ACEITOS = ("spot", "cambio", "vol", "taxa", "spread")


def _chocado(estado: EstadoMercado, *, ativo: str, moeda: str, par: str | None, spot=None, cambio=None, vol=None,
             taxa=None, spread=None) -> EstadoMercado:
    """O estado com os fatores informados: spot e câmbio em nível, vol (decimal), taxa e spread (bp) em deslocamento
    sobre o estado base."""
    from ibov_barrier.produtos.mercado import CurvaChocada

    e = estado
    if spot is not None:
        e = e.com_spot(ativo, spot)
    if vol is not None:
        e = e.com_choque_vol(ativo, float(estado.ativo(ativo).choque_vol) + vol)
    if taxa is not None:
        e = e.com_curva(moeda, CurvaChocada(estado.curva(moeda), taxa))
    if cambio is not None:
        e = e.com_cambio(par, cambio)
    if spread is not None:
        e = e.com_spread(float(estado.spread_emissor_bp) + spread)
    return e


def var_fatores(produto: Produto, estado: EstadoMercado, cenarios, *, confianca: float = CONFIANCA,
                moeda: str = "BRL") -> tuple[pd.DataFrame, dict]:
    """VaR e ES por reprecificação completa com os fatores conjuntos (B2): cada fator sozinho, a soma dos isolados, o
    conjunto e o efeito da diversificação (soma − conjunto).

    `cenarios`: `CenariosFatores`. O spot vai por `com_spot`, a vol por `com_choque_vol` (deslocamento paralelo da
    superfície), a taxa por `CurvaChocada` (deslocamento paralelo da taxa zero), o câmbio por `com_cambio` e o spread
    do emissor por `com_spread`. Só produtos de fórmula fechada (o COE de participação, vanilla, Quanto): Monte Carlo
    com vários fatores fica para depois. Num produto Quanto, o fator `cambio` dá zero: o câmbio é fixo no contrato.
    """
    if any(isinstance(f, _MonteCarlo) for f in _folhas(produto)):
        raise NotImplementedError("VaR de fatores conjuntos em produto de Monte Carlo: depois do B2")
    if estado.vetorial:
        raise ValueError("o estado base deve ser escalar")
    desconhecidos = [f for f in cenarios.fatores if f not in FATORES_ACEITOS]
    if desconhecidos:
        raise ValueError(f"fatores sem regra de choque: {desconhecidos}")
    ativo = cenarios.ativo
    mercado = estado.ativo(ativo)
    if not math.isclose(float(mercado.spot), cenarios.spot, rel_tol=1e-12):
        raise ValueError(f"os cenários partem do spot {cenarios.spot}, e o estado tem {float(mercado.spot)}")
    if "cambio" in cenarios.fatores:
        x0 = float(estado.cambio(cenarios.par).spot)
        if not math.isclose(x0, cenarios.cambio, rel_tol=1e-12):
            raise ValueError(f"os cenários partem do câmbio {cenarios.cambio}, e o estado tem {x0}")
    base = float(produto.valor(estado))
    zeros = np.zeros(cenarios.n)

    def reavaliar(com: set[str]) -> np.ndarray:
        choques = {f: cenarios.choques[f] for f in com if f in ("vol", "taxa", "spread")}
        if "spot" in com:
            choques["spot"] = cenarios.spots()
        if "cambio" in com:
            choques["cambio"] = cenarios.cambios()
        e = _chocado(estado, ativo=ativo, moeda=moeda, par=cenarios.par, **choques)
        valores = np.asarray(produto.valor(e), dtype=float)
        return valores if valores.shape == (cenarios.n,) else zeros + valores

    linhas, resultados = [], {}
    for fator in cenarios.fatores:
        r = _resultado(fator, reavaliar({fator}) - base, confianca, base, f"só o fator {fator}")
        resultados[fator] = r
        linhas.append({"fator": fator, "var": r.var, "es": r.es})
    soma_var = sum(r.var for r in resultados.values())
    soma_es = sum(r.es for r in resultados.values())
    conjunto = _resultado("conjunto", reavaliar(set(cenarios.fatores)) - base, confianca, base,
                          "fatores conjuntos (normal multivariada, covariância EWMA)")
    resultados["conjunto"] = conjunto
    linhas += [{"fator": "soma dos isolados", "var": soma_var, "es": soma_es},
               {"fator": "conjunto", "var": conjunto.var, "es": conjunto.es},
               {"fator": "diversificação", "var": conjunto.var - soma_var, "es": conjunto.es - soma_es}]
    tabela = pd.DataFrame(linhas)
    tabela.attrs.update(valor_base=base, cenarios=cenarios.descricao(), confianca=confianca)
    return tabela, resultados


def pnl_historico(produto: Produto, estado: EstadoMercado, variacoes_diarias: pd.DataFrame, *, ativo: str = "IBOV",
                  moeda: str = "BRL", par: str = "USDBRL", fatores=None) -> pd.DataFrame:
    """Cenários históricos (B2): cada variação diária real do histórico aplicada de uma vez ao produto de hoje, com
    reprecificação completa. O P&L de cada dia é o que a posição faria se aquele movimento se repetisse agora,
    inclusive os choques de evento (as eleições de 05/10 e 26/10/2026). Ordenado do pior para o melhor.

    `fatores`: padrão, as colunas de `variacoes_diarias` com regra de choque (spot, câmbio, vol, taxa, spread). O
    spot e o câmbio vão por X_0·exp(retorno), a vol e o spread por deslocamento e a taxa por `CurvaChocada`. Um fator
    fora de `fatores` fica como está hoje. Só fórmula fechada.
    """
    if fatores is None:
        fatores = tuple(c for c in variacoes_diarias.columns if c in FATORES_ACEITOS)
    desconhecidos = [f for f in fatores if f not in FATORES_ACEITOS]
    if desconhecidos:
        raise ValueError(f"fatores sem regra de choque: {desconhecidos}")
    if any(isinstance(f, _MonteCarlo) for f in _folhas(produto)):
        raise NotImplementedError("cenários históricos em produto de Monte Carlo: depois do B2")
    if estado.vetorial:
        raise ValueError("o estado base deve ser escalar")
    v = variacoes_diarias.dropna(subset=list(fatores))
    if v.empty:
        raise ValueError("sem variações para os cenários históricos")
    base = float(produto.valor(estado))
    x = {f: v[f].to_numpy(dtype=float) for f in fatores}
    if "spot" in x:
        x["spot"] = float(estado.ativo(ativo).spot) * np.exp(x["spot"])
    if "cambio" in x:
        x["cambio"] = float(estado.cambio(par).spot) * np.exp(x["cambio"])
    e = _chocado(estado, ativo=ativo, moeda=moeda, par=par, **x)
    valores = np.asarray(produto.valor(e), dtype=float)
    tabela = v[[c for c in ("du", *fatores) if c in v.columns]].copy()
    tabela["pnl"] = valores - base if valores.shape == (len(v),) else np.full(len(v), float(valores) - base)
    tabela = tabela.sort_values("pnl")
    tabela.attrs.update(valor_base=base)
    return tabela
