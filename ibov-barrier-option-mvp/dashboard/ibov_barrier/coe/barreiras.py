"""Estruturas de COE que já têm pricer no motor (etapa C4 do plano de COE): tubarão, cupom digital e intervalo.

Cada termsheet monta o pacote de opções com os adaptadores da etapa A1, que reproduzem os pricers originais (testes
"mesmo número" em `tests/test_coe_barreiras.py`). Todas aceitam o S&P 500 em reais (`quanto="USDBRL"`), como a
`Participacao`: os payoffs em pontos usam o câmbio fixo 1 (a quantidade já converte pontos em reais), e os
pagamentos em dinheiro (digitais, toques, cupons) já estão em reais.

**Tubarão (`Tubarao`).** Capital protegido com participação na alta até a barreira. Se o subjacente tocar a
barreira, a participação morre e o investidor recebe o rebate. Por unidade de nominal, com R = S_T / S_0 e k o
strike:

    barreira não tocada:  proteção + participação × max(R − k, 0)
    barreira tocada:      proteção + rebate

O pacote é nominal × participação / S_0 calls up-and-out (o `BarreiraSimples`) com strike k × S_0, barreira b × S_0
e rebate em pontos por opção de rebate × S_0 / participação. Observação da barreira (`observacao`):

- "diaria": fechamento de cada dia útil. Monte Carlo discreto, um passo por dia útil;
- "continua": a qualquer momento. Ponte browniana, um passo por semana (5 DU): no modelo de vol única a ponte é
  exata, e o passo só importa pelo custo;
- "vencimento": só no vencimento. Fórmula fechada, com C a call e D a digital que paga 1 acima do nível:
  q × [C(k) − C(b) − (b − k) × D(b)] + nominal × rebate × D(b).

**Cupom digital (`CupomDigital`).** Capital protegido mais um cupom fixo se o evento acontece (`direcao` "alta":
no nível ou acima; "baixa": no nível ou abaixo):

- `evento="vencimento"`: R_T do lado certo do nível. Digital europeia;
- `evento="toque"`: o subjacente toca o nível até o vencimento. One-touch;
- `evento="sem_toque"`: o subjacente nunca toca o nível. No-touch.

**Intervalo (`Intervalo`).** Capital protegido mais um cupom ligado ao túnel [inferior, superior]:

- `tipo="sem_toque"`: o cupom inteiro se o subjacente nunca sair do túnel. Dupla no-touch;
- `tipo="acumulado"`: o cupom × a fração dos dias úteis com o fechamento no túnel. Range accrual diário.

**Cupom.** Fração do nominal paga no vencimento, no prazo todo (não é taxa ao ano). `cupom_ao_ano` dá a taxa simples
equivalente, para comparar com o autocall.

**Vol.** A de cada adaptador: no strike (tubarão), na barreira (toques), no nível (digital europeia), no meio
geométrico do túnel (intervalo). No tubarão com barreira durante o prazo, um Monte Carlo só, com a vol do strike: a
morte da call e o rebate vêm do mesmo processo. A diferença para a vol na barreira e para a vol local é risco de
modelo (etapa C5).

**Solver.** Participação, rebate, cupom e proteção entram de forma afim na margem, porque a semente é a mesma em
toda avaliação: solução direta. O nível e a barreira só são parâmetros livres nas variantes com fórmula fechada (a
europeia). No Monte Carlo de toque, cada caminho que cruza o nível muda a margem aos saltos, o mesmo motivo que tira o
gatilho do autocall.

**Monte Carlo.** `caminhos` e `semente` viajam no termsheet, para o solver e as gregas usarem a mesma simulação.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil

import numpy as np

from ibov_barrier.coe.estrutura import (
    _FOLGA_PONTA,
    _PARTICIPACAO_MAX,
    _PROTECAO_MAX,
    _STRIKE_MAX,
    ParametroLivre,
    TermsheetBase,
    _fracao,
    _pct,
)
from ibov_barrier.produtos.adaptadores import (
    BarreiraSimples,
    Digital,
    DuplaNoTouch,
    NoTouch,
    OneTouch,
    RangeAccrual,
    Vanilla,
)
from ibov_barrier.produtos.base import Carteira, Observacao

_CUPOM_MAX = 2.0          # 200% do nominal no prazo: limite de sanidade e topo do solver
_REBATE_MAX = 2.0
_NIVEL_MAX = 10.0
_BARREIRA_SOLVER_MAX = 2.0  # máximo prático da barreira do tubarão no solver: 100% acima do nível inicial
_PASSO_CONTINUO_DU = 5      # ponte browniana: um passo por semana
_OBSERVACOES_TOQUE = {"diaria", "continua"}


def _sem_payoff_europeu(nome: str):
    raise TypeError(f"{nome}: o pagamento depende da trajetória, não há payoff europeu")


@dataclass(frozen=True, kw_only=True)
class _ComMonteCarlo(TermsheetBase):
    """Campos de simulação comuns às estruturas com toque. `observacao`: "diaria" ou "continua"."""

    observacao: str = "diaria"
    caminhos: int = 50_000
    semente: int = 42

    def __post_init__(self):
        super().__post_init__()
        if int(self.caminhos) != self.caminhos or self.caminhos < 2:
            raise ValueError("caminhos deve ser um inteiro >= 2")

    def _kwargs_mc(self) -> dict:
        du = max(self.dias_uteis, 1)
        if self.observacao == "diaria":
            passos, monitoramento = du, "discrete"
        else:
            passos, monitoramento = max(ceil(du / _PASSO_CONTINUO_DU), 1), "brownian_bridge"
        return dict(caminhos=int(self.caminhos), passos=passos, semente=int(self.semente),
                    monitoramento=monitoramento)

    def _tipo_observacao(self) -> str:
        return "barreira_diaria" if self.observacao == "diaria" else "barreira_continua"

    def _texto_observacao(self) -> str:
        return "observação diária" if self.observacao == "diaria" else "observação contínua"


# ---------------------------------------------------------------------------------------------- tubarão

@dataclass(frozen=True, kw_only=True)
class Tubarao(_ComMonteCarlo):
    """Tubarão: participação na alta até a barreira; tocada a barreira, o rebate (docstring do módulo).

    - `participacao`: fração da alta repassada (maior que zero);
    - `strike`: em fração do nível inicial (1 = no dinheiro);
    - `barreira`: nível de knock-out, em fração do nível inicial, acima de 100% e do strike;
    - `rebate`: fração do nominal paga se a barreira for tocada;
    - `observacao`: "diaria", "continua" ou "vencimento".
    """

    barreira: float
    participacao: float = 1.0
    strike: float = 1.0
    rebate: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if self.observacao not in _OBSERVACOES_TOQUE | {"vencimento"}:
            raise ValueError("observacao deve ser 'diaria', 'continua' ou 'vencimento'")
        _fracao("participacao", self.participacao, _FOLGA_PONTA, _PARTICIPACAO_MAX)
        _fracao("strike", self.strike, 1e-9, _STRIKE_MAX)
        _fracao("barreira", self.barreira, 1e-9, _NIVEL_MAX)
        _fracao("rebate", self.rebate, 0.0, _REBATE_MAX)
        if self.barreira <= 1.0:
            raise ValueError("a barreira do tubarão deve ficar acima do nível inicial (acima de 100%)")
        if self.barreira <= self.strike:
            raise ValueError("a barreira deve ficar acima do strike")

    @property
    def quantidade(self) -> float:
        return self.nominal * self.participacao / self.nivel_inicial

    @property
    def nivel_strike(self) -> float:
        return self.strike * self.nivel_inicial

    @property
    def nivel_barreira(self) -> float:
        return self.barreira * self.nivel_inicial

    @property
    def pagamento_maximo(self) -> float:
        """Maior pagamento no vencimento, em fração do nominal: logo abaixo da barreira, ou o rebate."""
        return self.protecao + max(self.participacao * (self.barreira - self.strike), self.rebate)

    def opcoes(self) -> Carteira:
        liq = self._liquidacao()
        q, k, h = self.quantidade, self.nivel_strike, self.nivel_barreira
        if self.observacao == "vencimento":
            digital = Digital(self.ativo, h, self.vencimento, "call", quanto=liq)
            return (q * Vanilla(self.ativo, k, self.vencimento, "call", liq)
                    - q * Vanilla(self.ativo, h, self.vencimento, "call", liq)
                    + (self.nominal * self.rebate - q * (h - k)) * digital)
        rebate_pontos = self.rebate * self.nivel_inicial / self.participacao
        uoc = BarreiraSimples(ativo=self.ativo, strike=k, barreira=h, vencimento=self.vencimento, tipo="call",
                              direcao="up", knock="out", rebate=rebate_pontos, quanto=liq, **self._kwargs_mc())
        return q * uoc

    def payoff_opcoes(self, finais: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.observacao != "vencimento":
            _sem_payoff_europeu("tubarão com barreira durante o prazo")
        retorno = np.asarray(finais[self.ativo], dtype=float) / self.nivel_inicial
        tocou = retorno >= self.barreira
        ganho = np.where(tocou, self.rebate, self.participacao * np.maximum(retorno - self.strike, 0.0))
        return self.nominal * ganho

    def nivel_observado(self) -> float:
        return self.nivel_strike

    def observacoes(self) -> tuple[Observacao, ...]:
        final = Observacao(self.vencimento, self.vencimento, "vencimento", self.nivel_strike, self.ativo)
        if self.observacao == "vencimento":
            return (final,)
        return (Observacao(0.0, self.vencimento, self._tipo_observacao(), self.nivel_barreira, self.ativo), final)

    def parametros_livres(self) -> dict[str, ParametroLivre]:
        """Participação, rebate e proteção (margem afim: solução direta); a barreira só na europeia (raiz).

        A participação começa logo acima de zero: o rebate do pricer é por opção, e sem opções não há onde pô-lo.
        """
        livres = {
            "participacao": ParametroLivre("participacao", "participação", _FOLGA_PONTA, _PARTICIPACAO_MAX,
                                           linear=True),
            "rebate": ParametroLivre("rebate", "rebate", 0.0, _REBATE_MAX, linear=True),
            "protecao": ParametroLivre("protecao", "proteção", 0.0, _PROTECAO_MAX, linear=True),
        }
        if self.observacao == "vencimento":
            piso = max(self.strike, 1.0) + _FOLGA_PONTA
            livres["barreira"] = ParametroLivre("barreira", "barreira", piso, max(_BARREIRA_SOLVER_MAX, piso + 0.5),
                                                nota_maximo=", o máximo do solver")
        return livres

    def descricao(self) -> str:
        partes = [f"COE tubarão {self._nome_ativo()}: proteção {_pct(self.protecao)}",
                  f"participação {_pct(self.participacao)} na alta"]
        if self.strike != 1.0:
            partes.append(f"strike {_pct(self.strike)}")
        quando = "no vencimento" if self.observacao == "vencimento" else self._texto_observacao()
        partes.append(f"barreira {_pct(self.barreira)} ({quando})")
        partes.append(f"rebate {_pct(self.rebate)}")
        partes.append(f"{self.dias_uteis} DU")
        return ", ".join(partes)


# ----------------------------------------------------------------------------------------- cupom digital

_EVENTOS = {"vencimento", "toque", "sem_toque"}
_DIRECOES = {"alta", "baixa"}


@dataclass(frozen=True, kw_only=True)
class CupomDigital(_ComMonteCarlo):
    """Cupom fixo se o evento acontece (docstring do módulo).

    - `cupom`: fração do nominal paga no vencimento, no prazo todo;
    - `nivel`: em fração do nível inicial;
    - `direcao`: "alta" (no nível ou acima / toque por cima) ou "baixa" (no nível ou abaixo / toque por baixo);
    - `evento`: "vencimento", "toque" ou "sem_toque";
    - `observacao`: "diaria" ou "continua", nos eventos de toque.
    """

    nivel: float
    cupom: float = 0.0
    direcao: str = "alta"
    evento: str = "vencimento"

    def __post_init__(self):
        super().__post_init__()
        if self.evento not in _EVENTOS:
            raise ValueError("evento deve ser 'vencimento', 'toque' ou 'sem_toque'")
        if self.direcao not in _DIRECOES:
            raise ValueError("direcao deve ser 'alta' ou 'baixa'")
        if self.observacao not in _OBSERVACOES_TOQUE:
            raise ValueError("observacao deve ser 'diaria' ou 'continua'")
        _fracao("nivel", self.nivel, 1e-9, _NIVEL_MAX)
        _fracao("cupom", self.cupom, 0.0, _CUPOM_MAX)
        if self.evento != "vencimento":
            if self.direcao == "alta" and self.nivel <= 1.0:
                raise ValueError("no toque de alta, o nível deve ficar acima de 100%")
            if self.direcao == "baixa" and self.nivel >= 1.0:
                raise ValueError("no toque de baixa, o nível deve ficar abaixo de 100%")

    @property
    def nivel_absoluto(self) -> float:
        return self.nivel * self.nivel_inicial

    @property
    def cupom_ao_ano(self) -> float:
        """Taxa simples ao ano (DU/252) equivalente ao cupom do prazo."""
        return self.cupom / self.vencimento

    def opcoes(self) -> Carteira:
        liq = self._liquidacao()
        valor_cupom = self.nominal * self.cupom
        if self.evento == "vencimento":
            tipo = "call" if self.direcao == "alta" else "put"
            return valor_cupom * Digital(self.ativo, self.nivel_absoluto, self.vencimento, tipo, quanto=liq)
        classe = OneTouch if self.evento == "toque" else NoTouch
        toque = classe(ativo=self.ativo, barreira=self.nivel_absoluto, vencimento=self.vencimento,
                       direcao="up" if self.direcao == "alta" else "down", quanto=liq, **self._kwargs_mc())
        return valor_cupom * toque

    def payoff_opcoes(self, finais: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.evento != "vencimento":
            _sem_payoff_europeu("cupom digital de toque")
        retorno = np.asarray(finais[self.ativo], dtype=float) / self.nivel_inicial
        acerto = retorno > self.nivel if self.direcao == "alta" else retorno < self.nivel
        return self.nominal * self.cupom * acerto.astype(float)

    def nivel_observado(self) -> float:
        return self.nivel_absoluto

    def observacoes(self) -> tuple[Observacao, ...]:
        if self.evento == "vencimento":
            return (Observacao(self.vencimento, self.vencimento, "vencimento", self.nivel_absoluto, self.ativo),)
        return (Observacao(0.0, self.vencimento, self._tipo_observacao(), self.nivel_absoluto, self.ativo),)

    def parametros_livres(self) -> dict[str, ParametroLivre]:
        """Cupom e proteção (solução direta); o nível só no evento de vencimento (raiz)."""
        livres = {
            "cupom": ParametroLivre("cupom", "cupom", 0.0, _CUPOM_MAX, linear=True),
            "protecao": ParametroLivre("protecao", "proteção", 0.0, _PROTECAO_MAX, linear=True),
        }
        if self.evento == "vencimento":
            livres["nivel"] = ParametroLivre("nivel", "nível", 0.01, _STRIKE_MAX)
        return livres

    def descricao(self) -> str:
        lado = "ou acima" if self.direcao == "alta" else "ou abaixo"
        if self.evento == "vencimento":
            condicao = f"se terminar em {_pct(self.nivel)} {lado}"
        elif self.evento == "toque":
            condicao = f"se tocar {_pct(self.nivel)} ({self._texto_observacao()})"
        else:
            condicao = f"se nunca tocar {_pct(self.nivel)} ({self._texto_observacao()})"
        return (f"COE cupom digital {self._nome_ativo()}: proteção {_pct(self.protecao)}, cupom de "
                f"{_pct(self.cupom)} {condicao}, {self.dias_uteis} DU")


# ---------------------------------------------------------------------------------------------- intervalo

_TIPOS_INTERVALO = {"sem_toque", "acumulado"}


@dataclass(frozen=True, kw_only=True)
class Intervalo(_ComMonteCarlo):
    """Cupom ligado ao túnel [inferior, superior] (docstring do módulo).

    - `cupom`: fração do nominal paga no vencimento, no prazo todo, se o subjacente ficar no túnel o tempo todo;
    - `inferior`, `superior`: limites do túnel, em fração do nível inicial;
    - `tipo`: "sem_toque" (dupla no-touch) ou "acumulado" (range accrual diário);
    - `observacao`: "diaria" ou "continua", no sem toque. O acumulado observa o fechamento de cada dia útil.
    """

    inferior: float
    superior: float
    cupom: float = 0.0
    tipo: str = "sem_toque"

    def __post_init__(self):
        super().__post_init__()
        if self.tipo not in _TIPOS_INTERVALO:
            raise ValueError("tipo deve ser 'sem_toque' ou 'acumulado'")
        if self.observacao not in _OBSERVACOES_TOQUE:
            raise ValueError("observacao deve ser 'diaria' ou 'continua'")
        _fracao("inferior", self.inferior, 1e-9, _NIVEL_MAX)
        _fracao("superior", self.superior, 1e-9, _NIVEL_MAX)
        _fracao("cupom", self.cupom, 0.0, _CUPOM_MAX)
        if self.inferior >= self.superior:
            raise ValueError("o limite inferior deve ficar abaixo do superior")
        if self.tipo == "sem_toque" and not self.inferior < 1.0 < self.superior:
            raise ValueError("no intervalo sem toque, o nível inicial deve ficar dentro do túnel")

    @property
    def cupom_ao_ano(self) -> float:
        return self.cupom / self.vencimento

    def opcoes(self) -> Carteira:
        liq = self._liquidacao()
        s0 = self.nivel_inicial
        if self.tipo == "acumulado":
            pacote = RangeAccrual(self.ativo, self.inferior * s0, self.superior * s0, self.vencimento,
                                  max(self.dias_uteis, 1), quanto=liq)
        else:
            pacote = DuplaNoTouch(ativo=self.ativo, inferior=self.inferior * s0, superior=self.superior * s0,
                                  vencimento=self.vencimento, quanto=liq, **self._kwargs_mc())
        return self.nominal * self.cupom * pacote

    def payoff_opcoes(self, finais: Mapping[str, np.ndarray]) -> np.ndarray:
        _sem_payoff_europeu("intervalo")

    def observacoes(self) -> tuple[Observacao, ...]:
        tipo = "fixing_intervalo" if self.tipo == "acumulado" else self._tipo_observacao()
        return tuple(Observacao(0.0, self.vencimento, tipo, nivel * self.nivel_inicial, self.ativo)
                     for nivel in (self.inferior, self.superior))

    def parametros_livres(self) -> dict[str, ParametroLivre]:
        """Cupom e proteção (solução direta)."""
        return {
            "cupom": ParametroLivre("cupom", "cupom", 0.0, _CUPOM_MAX, linear=True),
            "protecao": ParametroLivre("protecao", "proteção", 0.0, _PROTECAO_MAX, linear=True),
        }

    def descricao(self) -> str:
        tunel = f"entre {_pct(self.inferior)} e {_pct(self.superior)}"
        if self.tipo == "acumulado":
            regra = f"cupom de {_pct(self.cupom)} proporcional aos dias {tunel}"
        else:
            regra = f"cupom de {_pct(self.cupom)} se ficar sempre {tunel} ({self._texto_observacao()})"
        return f"COE intervalo {self._nome_ativo()}: proteção {_pct(self.protecao)}, {regra}, {self.dias_uteis} DU"
