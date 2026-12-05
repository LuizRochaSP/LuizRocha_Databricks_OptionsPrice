"""Autocall (etapa C1 do plano de COE): resgate antecipado automático, cupom condicional com memória e barreira de
proteção no vencimento.

**Termsheet (`Autocall`).** Níveis em fração do nível inicial S_0; cupom em fração do nominal.

- `tempos_observacao`: datas de observação, em anos DU/252 desde a emissão. A última é o vencimento.
- `gatilho`, `degrau`: nível de resgate na observação i (i = 1..n): gatilho − degrau × (i − 1). Com degrau positivo,
  o gatilho é decrescente.
- `cupom`: taxa simples ao ano (DU/252). O cupom da observação i vale nominal × cupom × (t_i − t_ref):
  - com memória, t_ref é a data do último cupom pago, e o cupom pago leva junto os que ficaram para trás;
  - sem memória, t_ref é a observação anterior;
  - t_0 = 0, a emissão.
- `barreira_cupom`: nível que paga o cupom sem resgatar (Phoenix). `None`: cupom só junto com o resgate.
- `protecao`, `barreira_protecao`: no vencimento, sem resgate, abaixo da barreira o investidor recebe
  nominal × max(R_T, proteção). A barreira padrão é 1 (perda a partir do nível inicial). Com a proteção de 100% da
  base, não há perda e a barreira não se aplica.

**Payoff** em cada caminho, com R_i = S(t_i) / S_0 e o produto vivo até a observação i:

    i < n:  R_i ≥ gatilho_i  →  resgate: nominal + cupom; o produto acaba
            senão, R_i ≥ barreira_cupom  →  cupom
    i = n:  cupom se R_n ≥ gatilho_n ou R_n ≥ barreira_cupom
            principal: nominal; abaixo da barreira de proteção, nominal × max(R_n, proteção)

**Decomposição (visão do estruturador).** Nota de funding mais derivativo:

- **Título:** o nominal pago na data do resgate τ (a observação que resgatou ou o vencimento), descontado na curva
  do emissor (DI pré + spread). Como τ é aleatório, o valor é a média de nominal × DF_emissor(τ) nos caminhos. O
  resgate antecipado encurta o funding: quanto mais provável o resgate, menos vale o ganho do spread do emissor.
- **Opções:** os cupons menos a perda abaixo da barreira, descontados na curva livre de risco. É o que o derivativo
  de hedge custa. A perda entra com sinal negativo: o investidor vende ao emissor uma put com barreira.

**Monte Carlo.** A observação é discreta, então só os níveis nas datas de observação importam. O log do nível anda
em passos exatos entre elas, sem erro de discretização:

    ln S(t_i) = ln S(t_{i-1}) + (A_i − A_{i-1}) − (w_i − w_{i-1}) / 2 + sqrt(w_i − w_{i-1}) Z_i

- A_i = (r_i − q_i) t_i, com r e q contínuos até o prazo t_i, os mesmos dos adaptadores;
- w_i = σ_i² t_i, com σ_i a vol implícita no nível `nivel_vol` × S_0 e no prazo t_i. A variância total não pode cair
  entre datas: vale o máximo acumulado;
- no Quanto (S&P 500 em reais), o drift ganha −ρ σ_S σ_X e o desconto é na curva em reais, como no adaptador;
- o último passo (da penúltima observação ao vencimento) não é sorteado: a perda abaixo da barreira e o cupom do
  vencimento entram pela esperança condicional, com put e digital de Black sobre o forward a partir do nível da
  penúltima observação. Assim o valor é contínuo na barreira de proteção (o solver acha a barreira exata, sem os
  saltos de um caminho que cruza a barreira) e o erro-padrão cai. Com uma observação só, o valor é a fórmula fechada;
- variáveis antitéticas; o erro-padrão vem das médias dos pares;
- a mesma semente dá os mesmos números aleatórios em todo cenário, então gregas por diferença finita e o solver não
  sofrem ruído de simulação entre avaliações.

**Vol.** Black com estrutura a termo num nível de strike só (`nivel_vol`, padrão 1 = no dinheiro). O sorriso não
entra. No Ibovespa a vol sobe para strikes baixos, então a put da barreira vale mais com a vol do nível da barreira
do que com a do dinheiro. A vol local e a diferença entre os níveis de vol são a reserva de modelo da etapa C5.

**Estado com tempo.** O valor com `estado.tempo` > 0 vale enquanto nenhuma observação passou, o que basta para o
theta. Depois disso, o valor depende do histórico (resgate, cupons em memória), e o produto levanta erro, como os
adaptadores dependentes de trajetória.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.stats import norm

from ibov_barrier.coe.estrutura import _FOLGA_PONTA, ParametroLivre, TermsheetBase, _fracao, _pct
from ibov_barrier.coe.titulo import fator_desconto_emissor
from ibov_barrier.produtos.adaptadores import _parametros
from ibov_barrier.produtos.base import Composicao, Fluxo, Observacao, por_cenario
from ibov_barrier.produtos.mercado import DU_ANO, EstadoMercado, Numero

_GATILHO_MAX = 10.0
_CUPOM_MAX = 2.0          # 200% ao ano: limite de sanidade e topo do solver
_NIVEL_VOL_MAX = 3.0
_TOL_TEMPO = 1e-9


@dataclass(frozen=True)
class ResultadoAutocall:
    """Valor do autocall num estado escalar, por perna, com erro-padrão e as probabilidades dos eventos.

    - `titulo`, `opcoes`: valor das pernas em R$ (nas convenções do módulo); `cupons` e `perda` compõem as opções:
      opcoes = cupons − perda.
    - `erro_*`: erro-padrão do Monte Carlo (médias dos pares antitéticos).
    - `prob_resgate`: probabilidade de resgate em cada observação antes do vencimento.
    - `prob_vencimento`: probabilidade de chegar ao vencimento sem resgate; `prob_perda`: de terminar abaixo da
      barreira de proteção (com perda).
    - `prazo_esperado`: E[τ], em anos desde a emissão.
    """

    titulo: float
    opcoes: float
    cupons: float
    perda: float
    erro_titulo: float
    erro_opcoes: float
    erro_valor: float
    prob_resgate: tuple[float, ...]
    prob_vencimento: float
    prob_perda: float
    prazo_esperado: float
    caminhos: int

    @property
    def valor(self) -> float:
        return self.titulo + self.opcoes


def _prob_acima(forward: np.ndarray, nivel: float, variancia: float) -> np.ndarray:
    """P(R ≥ nivel) com ln R normal, média ln(forward) − v/2 e variância v (v = 0: R = forward)."""
    if variancia <= 0:
        return (forward >= nivel).astype(float)
    return norm.cdf((np.log(forward / nivel) - 0.5 * variancia) / np.sqrt(variancia))


def _put(forward: np.ndarray, nivel: float, variancia: float) -> np.ndarray:
    """E[(nivel − R)⁺], sem desconto, com ln R normal de média ln(forward) − v/2 e variância v."""
    if variancia <= 0:
        return np.maximum(nivel - forward, 0.0)
    raiz = np.sqrt(variancia)
    d1 = (np.log(forward / nivel) + 0.5 * variancia) / raiz
    return nivel * norm.cdf(-(d1 - raiz)) - forward * norm.cdf(-d1)


def _erro_padrao(valores: np.ndarray, metade: int) -> float:
    pares = 0.5 * (valores[:metade] + valores[metade:])
    return float(np.std(pares, ddof=1) / np.sqrt(metade)) if metade > 1 else float("nan")


@dataclass(frozen=True, kw_only=True)
class Autocall(TermsheetBase):
    """COE autocall: resgate automático no gatilho, cupom condicional e barreira de proteção no vencimento.

    Campos do termsheet na docstring do módulo. Parâmetros do Monte Carlo (não são termos do produto, mas viajam com
    ele para o solver e as gregas usarem a mesma simulação):
    - `caminhos`: número de caminhos (arredondado para baixo a um número par, pelos antitéticos);
    - `semente`: semente do gerador;
    - `nivel_vol`: nível de strike, em fração de S_0, em que a vol implícita é lida.
    """

    tempos_observacao: tuple[float, ...]
    gatilho: float = 1.0
    degrau: float = 0.0
    cupom: float = 0.0
    barreira_cupom: float | None = None
    memoria: bool = True
    barreira_protecao: float | None = None
    caminhos: int = 100_000
    semente: int = 42
    nivel_vol: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        tempos = tuple(float(t) for t in self.tempos_observacao)
        object.__setattr__(self, "tempos_observacao", tempos)
        if not tempos:
            raise ValueError("informe pelo menos uma data de observação")
        if not all(np.isfinite(t) and t > 0 for t in tempos) or any(b <= a for a, b in zip(tempos, tempos[1:])):
            raise ValueError("tempos_observacao devem ser positivos e estritamente crescentes")
        if abs(tempos[-1] - self.vencimento) > _TOL_TEMPO:
            raise ValueError("a última observação deve ser o vencimento")
        _fracao("gatilho", self.gatilho, 1e-9, _GATILHO_MAX)
        _fracao("degrau", self.degrau, 0.0, _GATILHO_MAX)
        if self.gatilhos[-1] <= 0:
            raise ValueError("o degrau leva o gatilho da última observação a zero ou abaixo")
        _fracao("cupom", self.cupom, 0.0, _CUPOM_MAX)
        if self.barreira_cupom is not None:
            _fracao("barreira_cupom", self.barreira_cupom, 1e-9, _GATILHO_MAX)
            if self.barreira_cupom > min(self.gatilhos) + 1e-12:
                raise ValueError("a barreira do cupom deve ficar no gatilho ou abaixo dele em todas as observações")
        if self.protecao > 1.0:
            raise ValueError("no autocall, a proteção vai até 100% do nominal")
        if self.barreira_protecao is not None:
            if self.protecao >= 1.0:
                raise ValueError("barreira de proteção sem efeito: com proteção de 100% não há perda")
            _fracao("barreira_protecao", self.barreira_protecao, 1e-9, 1.0)
            if self.barreira_protecao <= self.protecao:
                raise ValueError("a barreira de proteção deve ficar acima da proteção")
        if not isinstance(self.memoria, bool):
            raise ValueError("memoria deve ser True ou False")
        if int(self.caminhos) != self.caminhos or self.caminhos < 4:
            raise ValueError("caminhos deve ser um inteiro >= 4")
        _fracao("nivel_vol", self.nivel_vol, 1e-9, _NIVEL_VOL_MAX)

    # ------------------------------------------------------------------------------ construção

    @classmethod
    def periodico(cls, *, vencimento: float, n_observacoes: int, **campos) -> "Autocall":
        """Observações igualmente espaçadas em dias úteis: t_i = round(i × DU / n) / 252, i = 1..n."""
        if int(n_observacoes) != n_observacoes or n_observacoes < 1:
            raise ValueError("n_observacoes deve ser um inteiro >= 1")
        du = int(round(vencimento * DU_ANO))
        if du < n_observacoes:
            raise ValueError("menos dias úteis do que observações")
        tempos = tuple(round(du * i / n_observacoes) / DU_ANO for i in range(1, n_observacoes + 1))
        return cls(vencimento=tempos[-1], tempos_observacao=tempos, **campos)

    @classmethod
    def por_datas_observacao(cls, *, data_emissao: date, datas_observacao: tuple[date, ...] | list[date],
                             **campos) -> "Autocall":
        """Observações em datas do calendário: prazos contados em dias úteis da B3 (exige `exchange_calendars`)."""
        from ibov_barrier.di_curve.conventions import business_days

        datas = sorted(datas_observacao)
        if not datas or datas[0] <= data_emissao:
            raise ValueError("as datas de observação devem ser posteriores à data de emissão")
        tempos = tuple(business_days(data_emissao, d) / DU_ANO for d in datas)
        return cls(vencimento=tempos[-1], tempos_observacao=tempos, data_emissao=data_emissao,
                   data_vencimento=datas[-1], **campos)

    # ------------------------------------------------------------------------------ termos

    @property
    def n_observacoes(self) -> int:
        return len(self.tempos_observacao)

    @property
    def gatilhos(self) -> tuple[float, ...]:
        return tuple(self.gatilho - self.degrau * i for i in range(len(self.tempos_observacao)))

    @property
    def barreira_efetiva(self) -> float | None:
        """Nível abaixo do qual há perda no vencimento; `None` com proteção de 100%."""
        if self.protecao >= 1.0:
            return None
        return 1.0 if self.barreira_protecao is None else self.barreira_protecao

    def cupom_por_observacao(self) -> tuple[float, ...]:
        """Cupom de cada período, em fração do nominal, sem memória: cupom × (t_i − t_{i-1})."""
        anteriores = (0.0, *self.tempos_observacao[:-1])
        return tuple(self.cupom * (t - a) for a, t in zip(anteriores, self.tempos_observacao))

    # ------------------------------------------------------------------------------ simulação

    def _prazos(self, estado: EstadoMercado) -> np.ndarray:
        if estado.tempo > self.tempos_observacao[0] - _TOL_TEMPO:
            raise ValueError("autocall com observação já passada: o valor depende do histórico (resgate e memória)")
        return np.array(self.tempos_observacao) - estado.tempo

    def simular(self, estado: EstadoMercado) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Os retornos R_i = S(t_i) / S_0 nos caminhos (caminhos × n), os prazos t_i − tempo, e os fatores de
        desconto de cada observação: livre de risco (moeda de liquidação) e do emissor (curva do título + spread)."""
        return self._simulacao(estado)[:4]

    def _simulacao(self, estado: EstadoMercado):
        """`simular` mais o que o último passo condicional usa: R no início, incrementos de drift e de variância."""
        if estado.vetorial:
            raise ValueError("simular pede um estado escalar")
        prazos = self._prazos(estado)
        nivel = self.nivel_vol * self.nivel_inicial
        liquidacao = self._liquidacao()
        drift, variancia, df_livre = [], [], []
        spot = None
        for prazo in prazos:
            p = _parametros(estado, self.ativo, nivel, float(prazo), liquidacao)
            spot = float(p.spot)
            taxa, dividendos, vol = float(p.taxa), float(p.dividendos), float(p.vol)
            drift.append((taxa - dividendos) * prazo)
            variancia.append(vol * vol * prazo)
            df_livre.append(np.exp(-taxa * prazo))
        variancia = np.maximum.accumulate(np.array(variancia))
        drift = np.array(drift)
        dw = np.diff(variancia, prepend=0.0)
        da = np.diff(drift, prepend=0.0)

        metade = int(self.caminhos) // 2
        z = np.random.default_rng(self.semente).standard_normal((metade, len(prazos)))
        z = np.vstack([z, -z])
        log_s = np.log(spot / self.nivel_inicial) + np.cumsum(da - 0.5 * dw + np.sqrt(dw) * z, axis=1)

        curva = estado.curva(self.moeda)
        df_emissor = np.array([float(np.asarray(fator_desconto_emissor(curva, float(p), estado.spread_emissor_bp)))
                               for p in prazos])
        inicial = spot / self.nivel_inicial
        return np.exp(log_s), prazos, np.array(df_livre), df_emissor, inicial, da, dw

    def avaliar(self, estado: EstadoMercado) -> ResultadoAutocall:
        """Valor das duas pernas, erro-padrão e probabilidades dos eventos, num estado escalar."""
        retornos, prazos, df_livre, df_emissor, inicial, da, dw = self._simulacao(estado)
        m, n = retornos.shape
        metade = m // 2
        tempos = np.array(self.tempos_observacao)
        gatilhos = self.gatilhos
        barreira = self.barreira_efetiva

        vivo = np.ones(m, dtype=bool)
        t_ref = np.zeros(m)
        cupons = np.zeros(m)
        titulo = np.zeros(m)
        perda = np.zeros(m)
        resgate_em = np.full(m, tempos[-1])
        prob_resgate = []
        for i in range(n - 1):
            r = retornos[:, i]
            resgata = vivo & (r >= gatilhos[i])
            paga_cupom = resgata if self.barreira_cupom is None else resgata | (vivo & (r >= self.barreira_cupom))
            inicio = t_ref if self.memoria else (tempos[i - 1] if i else 0.0)
            valor_cupom = self.nominal * self.cupom * (tempos[i] - inicio)
            cupons += np.where(paga_cupom, valor_cupom * df_livre[i], 0.0)
            t_ref = np.where(paga_cupom, tempos[i], t_ref)
            titulo += np.where(resgata, self.nominal * df_emissor[i], 0.0)
            resgate_em = np.where(resgata, tempos[i], resgate_em)
            prob_resgate.append(float(resgata.mean()))
            vivo &= ~resgata

        # Vencimento: esperança condicional ao nível da penúltima observação (ou ao spot, com uma observação só).
        i = n - 1
        forward = (retornos[:, i - 1] if n > 1 else np.full(m, inicial)) * np.exp(da[i])
        nivel_cupom = gatilhos[i] if self.barreira_cupom is None else min(gatilhos[i], self.barreira_cupom)
        inicio = t_ref if self.memoria else (tempos[i - 1] if i else 0.0)
        valor_cupom = self.nominal * self.cupom * (tempos[i] - inicio)
        cupons += np.where(vivo, valor_cupom * _prob_acima(forward, nivel_cupom, dw[i]) * df_livre[i], 0.0)
        titulo += np.where(vivo, self.nominal * df_emissor[i], 0.0)
        prob_perda = 0.0
        if barreira is not None:
            abaixo = 1.0 - _prob_acima(forward, barreira, dw[i])
            perda_condicional = _put(forward, barreira, dw[i]) + (1.0 - barreira) * abaixo
            if self.protecao > 0:
                perda_condicional = perda_condicional - _put(forward, self.protecao, dw[i])
            perda += np.where(vivo, self.nominal * perda_condicional * df_livre[i], 0.0)
            prob_perda = float(np.where(vivo, abaixo, 0.0).mean())
        opcoes = cupons - perda
        return ResultadoAutocall(
            titulo=float(titulo.mean()), opcoes=float(opcoes.mean()), cupons=float(cupons.mean()),
            perda=float(perda.mean()), erro_titulo=_erro_padrao(titulo, metade),
            erro_opcoes=_erro_padrao(opcoes, metade), erro_valor=_erro_padrao(titulo + opcoes, metade),
            prob_resgate=tuple(prob_resgate), prob_vencimento=float(vivo.mean()), prob_perda=prob_perda,
            prazo_esperado=float(resgate_em.mean()), caminhos=m,
        )

    # ------------------------------------------------------------------------------ interface do COE

    def titulo(self) -> "TituloAutocall":
        return TituloAutocall(self)

    def opcoes(self) -> "OpcoesAutocall":
        return OpcoesAutocall(self)

    def payoff(self, finais: Mapping[str, np.ndarray]) -> np.ndarray:
        raise TypeError("o autocall não tem payoff europeu: o pagamento depende das observações e do resgate")

    def payoff_opcoes(self, finais: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.payoff(finais)

    def nivel_observado(self) -> float:
        return self.gatilhos[-1] * self.nivel_inicial

    def fluxos(self) -> tuple[Fluxo, ...]:
        fluxos = []
        for i, (t, g) in enumerate(zip(self.tempos_observacao, self.gatilhos)):
            if i < self.n_observacoes - 1:
                fluxos.append(Fluxo(t, None, f"nominal + cupom, se o {self._nome_ativo()} estiver em {_pct(g)} do "
                                             f"nível inicial ou acima (resgate)", self.moeda))
                if self.barreira_cupom is not None:
                    fluxos.append(Fluxo(t, None, f"cupom, se estiver em {_pct(self.barreira_cupom)} ou acima",
                                        self.moeda))
            else:
                final = "nominal" if self.barreira_efetiva is None else (
                    f"nominal; abaixo de {_pct(self.barreira_efetiva)}, nominal × max(R, {_pct(self.protecao)})")
                fluxos.append(Fluxo(t, None, f"{final}; cupom se acima do gatilho ou da barreira do cupom",
                                    self.moeda))
        return tuple(fluxos)

    def observacoes(self) -> tuple[Observacao, ...]:
        saida = [Observacao(t, t, "autocall", g * self.nivel_inicial, self.ativo)
                 for t, g in zip(self.tempos_observacao[:-1], self.gatilhos[:-1])]
        saida.append(Observacao(self.vencimento, self.vencimento, "vencimento", self.nivel_observado(), self.ativo))
        return tuple(saida)

    def parametros_livres(self) -> dict[str, ParametroLivre]:
        """Cupom (margem afim: solução direta) e, com perda, a barreira de proteção (busca de raiz).

        - O cupom só escala os pagamentos de cupom; os eventos (resgate, perda) não dependem dele.
        - A barreira de proteção vai da proteção a 100%. Quanto mais baixa, menor a perda e menor a margem. O último
          passo condicional deixa a margem contínua nela.
        - O gatilho fica de fora: ele age em todas as observações, e nas anteriores ao vencimento cada caminho que o
          cruza muda a margem aos saltos. O solver não consegue conferir a margem no alvo.
        """
        livres = {"cupom": ParametroLivre("cupom", "cupom", 0.0, _CUPOM_MAX, linear=True)}
        if self.protecao < 1.0:
            livres["barreira_protecao"] = ParametroLivre("barreira_protecao", "barreira de proteção",
                                                         self.protecao + _FOLGA_PONTA, 1.0)
        return livres

    def descricao(self) -> str:
        partes = [f"COE autocall {self._nome_ativo()}: {self.n_observacoes} observações",
                  f"gatilho {_pct(self.gatilho)}" + (f" (degrau de {_pct(self.degrau)})" if self.degrau else ""),
                  f"cupom {_pct(self.cupom)} ao ano {'com' if self.memoria else 'sem'} memória"]
        if self.barreira_cupom is not None:
            partes.append(f"cupom a partir de {_pct(self.barreira_cupom)}")
        if self.barreira_efetiva is None:
            partes.append(f"proteção {_pct(self.protecao)}")
        else:
            partes.append(f"perda abaixo de {_pct(self.barreira_efetiva)} (proteção {_pct(self.protecao)})")
        partes.append(f"{self.dias_uteis} DU")
        return ", ".join(partes)


@dataclass(frozen=True)
class _PernaAutocall(Composicao):
    termsheet: Autocall

    @property
    def vencimento(self) -> float:
        return self.termsheet.vencimento

    def subjacentes(self) -> tuple[str, ...]:
        return (self.termsheet.ativo,)

    def observacoes(self) -> tuple[Observacao, ...]:
        return self.termsheet.observacoes()


@dataclass(frozen=True)
class TituloAutocall(_PernaAutocall):
    """Perna de título do autocall: o nominal na data do resgate, descontado na curva do emissor."""

    depende_do_spread = True

    def valor(self, estado: EstadoMercado) -> Numero:
        return por_cenario(lambda e: self.termsheet.avaliar(e).titulo, estado)

    def fluxos(self) -> tuple[Fluxo, ...]:
        ts = self.termsheet
        return tuple(Fluxo(t, None, "nominal, se o resgate for nesta data", ts.moeda) for t in ts.tempos_observacao)

    def taxa_emissor(self, estado: EstadoMercado) -> float:
        """Taxa efetiva anual (DU/252) do emissor no vencimento final: taxa DI pré + spread."""
        prazo = self.termsheet.vencimento - estado.tempo
        df = fator_desconto_emissor(estado.curva(self.termsheet.moeda), prazo, estado.spread_emissor_bp)
        return float(np.asarray(df) ** (-1.0 / prazo) - 1.0)


@dataclass(frozen=True)
class OpcoesAutocall(_PernaAutocall):
    """Perna de opções do autocall: cupons condicionais menos a perda abaixo da barreira, na curva livre de risco."""

    def valor(self, estado: EstadoMercado) -> Numero:
        return por_cenario(lambda e: self.termsheet.avaliar(e).opcoes, estado)

    def fluxos(self) -> tuple[Fluxo, ...]:
        ts = self.termsheet
        saida = [Fluxo(t, None, "cupom condicional", ts.moeda) for t in ts.tempos_observacao]
        if ts.barreira_efetiva is not None:
            saida.append(Fluxo(ts.vencimento, None, "menos a perda abaixo da barreira de proteção", ts.moeda))
        return tuple(saida)
