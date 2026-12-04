"""Mercado de uma rodada aprovada do pipeline (etapa A5 do plano de COE; regra da vol revista no A6).

**Rodada aprovada.** `ultima_rodada_aprovada(pasta)` escolhe a evidência `VALIDATION_<prefixo>_*.json` aprovada da
data de mercado mais recente (na mesma data, a de execução mais nova) e aplica as exigências do notebook 03:
- schema 1, FAIL = 0, aprovada para risco, decisão APROVADO ou APROVADO COM RESSALVAS;
- o RESULTS da validação existe e tem o SHA-256 registrado (um RESULTS alterado depois da validação é recusado);
- RESULTS no schema 2 do notebook 01, com a mesma data de mercado da validação.

Uma evidência não aprovada é pulada (e listada em `ignoradas` se passaria na frente da escolhida). Uma falha de
integridade (SHA-256, arquivo ausente, datas divergentes) para tudo: o estruturador precisa saber, e a rodada anterior
não entra no lugar sem aviso.

**Pela data de mercado (04/12/2026).** Até aqui valia a execução mais nova. Uma data antiga refeita depois (os
backfills de outubro, as datas de 28/10, 30/10 e 06/11 refeitas em 12/11/2026 à tarde) passava na frente da rodada do
dia até a rodada seguinte: o app e o notebook 12 precificariam com o mercado de 28/10. Uma rodada não roda antes da
data de mercado dela, então a leitura vai do carimbo mais novo para o mais antigo e para quando o carimbo chega na data
escolhida.

**Pasta.** A `pasta` pode ser um caminho local (os notebooks) ou qualquer objeto com `nomes()`, `ler(nome)` e
`caminho(nome)` (o protocolo `Pasta`). O app lê o Workspace pelo SDK com uma pasta assim (A7), e as exigências acima
são as mesmas nos dois casos.

**Estado de mercado do IBOV** (`estado_ibov`), com as regras do notebook 01:
- **Curva DI pré.** Os vértices de `curve` (`tenor_bd`, `r_cont`) voltam à taxa efetiva (e^r − 1) e viram a
  mesma `DiscountCurve` flat-forward do 01. Nos vértices e entre eles, r(T) é a do 01; depois do último vértice,
  segue o forward do último segmento.
- **Dividendos.** q(T) linear em DU sobre os vértices de `curve` (`q_cont`), a regra do Desk. O 01 interpola q
  nos vencimentos do IND, que o RESULTS não guarda; por isso o q reconstruído pode diferir um pouco do q do 01
  entre os vértices. `conferir_referencia` mostra a diferença no contrato de referência do 01.
- **Vol.** `SuperficieVol`, com os pontos (ln(K/F), T) de `surface_data`. F usa o spot, o r e o q da rodada e
  fica fixo: a superfície é "sticky strike", e o choque de spot das gregas não a move.

**Regra da vol (A6, 28/11).** O A5 usava o `griddata` linear do 01 e o vizinho mais próximo em 2D fora do casco.
No caso real, o vizinho mais próximo misturou unidades (k e T) e levou a vol de um strike de 5,5 meses para a asa
de um vencimento de 3 semanas (de 19% para 43%), o que quebrou a monotonicidade da margem no cap. A regra agora é
por vencimento, em toda a superfície (dentro e fora do casco):
- **Dentro de cada vencimento:** linear em k = ln(K/F) entre os strikes com dados, e plana além do primeiro e do
  último strike daquele vencimento.
- **Entre vencimentos:** linear na variância total w = σ²T, no mesmo k. Antes do primeiro e depois do último
  vencimento, a vol fica plana em T.
- **Vencimentos com menos de `min_pontos` pontos** (3, por padrão) ficam fora: um ou dois pontos não desenham um
  smile. Eles aparecem em `descartados` e na tabela de cobertura.
- A regra do 01 continua disponível em `regra_01`, só para a conferência com o contrato de referência.

**Limpeza dos pontos (A6, 29/11).** Na rodada de 27/11, todos os preços eram de último negócio, muitos com um
negócio só. A 91 DU, a call de strike 193 mil tinha vol de 26,9% contra 17,4% e 21,4% nos vizinhos. Com ela, a call
subia com o strike (arbitragem estática), e a margem do COE subia junto com o cap. Antes da regra, em cada
vencimento:
1. **Só opções fora do dinheiro** (quando a rodada traz o tipo): puts com K < F e calls com K ≥ F. Dentro do
   dinheiro, o preço é quase todo valor intrínseco, e um último negócio antigo vira uma vol absurda (calls de 13 DU
   com 48% a 62% em 27/11).
2. **A call não sobe com o strike.** Sai o menor conjunto de pontos possível para a call de Black no forward
   (C/F = N(d1) − e^k·N(d2), na vol de cada ponto) não subir de um strike para o seguinte. É a maior subsequência
   não crescente, por programação dinâmica; no empate, ficam os pontos com mais negócios e, depois, os mais perto
   do dinheiro.
3. **Convexidade só reportada.** A perda de convexidade (arbitragem de borboleta) entre os pontos que ficam é contada
   em `cobertura`, mas não corrigida: com estes preços, a regra tiraria metade dos pontos dos vencimentos curtos.

O mínimo de pontos vale depois da limpeza. `regra_01` usa todos os pontos, como o 01.

**Superfície ajustada (B4, 02/12).** Com `forma_sorriso`, `estado_ibov` troca os pontos do dia pelo ajuste conjunto
do sorriso (`produtos.sorriso`): o nível de cada vencimento do dia, a forma dada e uma grade de k. A limpeza e a
regra acima valem sobre a grade. A forma é a mediana dos últimos 20 pregões (por data de mercado):
`forma_recente(pasta, ate=data)` lê as rodadas aprovadas da janela para o preço (notebook 12 e app);
`risco.formas_diarias` faz a mesma conta sobre o histórico, para o risco.

**Duas bases de tempo.** O T da superfície é ACT/365 (dias corridos / 365, notebook 01). O prazo dos produtos do
IBOV é DU/252, a base da curva DI. `estado_ibov` converte o prazo pelo calendário da B3 a partir da data de mercado:
o DU vira a data da sessão de número DU, e daí os dias corridos. A vol é consultada no T ACT/365. No pricer, que
usa o prazo em DU/252 no drift e no desconto, ela entra reescalada por √(T_ACT / T_DU), para que a variância total
seja σ²·T_ACT, a mesma das opções de onde a vol saiu.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from io import BytesIO
from pathlib import Path, PurePath
from typing import Protocol, runtime_checkable

import numpy as np

from ibov_barrier.produtos.mercado import DU_ANO, CurvaDI, EstadoMercado, MercadoAtivo
from ibov_barrier.produtos.sorriso import (JANELA_FORMA, FormaSorriso, ajustar_sorriso, forma_mediana,
                                           superficie_ajustada)

DECISOES_APROVADAS = ("APROVADO", "APROVADO COM RESSALVAS")
SCHEMA_VALIDACAO = 1
SCHEMA_RESULTS_IBOV = 2
MIN_PONTOS_VENCIMENTO = 3

REGRA_INTERPOLADA = "interpolada"
REGRA_FORA_DOS_STRIKES = "fora dos strikes (vol plana em k)"
REGRA_ANTES_DO_PRIMEIRO = "antes do primeiro vencimento (vol plana em T)"
REGRA_DEPOIS_DO_ULTIMO = "depois do último vencimento (vol plana em T)"

# O RESULTS grava o T com 10 casas (138/365 vira 0,3780821918), e o T calculado pelo calendário difere disso em
# até 5e-11. Vencimentos distam pelo menos um dia (0,0027), então 1e-9 junta os dois sem confundir vencimentos.
_TOL_T = 1e-9
# Para o rótulo da regra, menos de um dia antes do primeiro ou depois do último vencimento é o próprio vencimento: o
# S&P 500 vence de manhã (AM), algumas horas antes do fim do prazo do COE na mesma data. A vol já é a do vencimento.
_TOL_ROTULO_T = 1 / 365
_TOL_K = 1e-12
_TOL_CALL = 1e-12  # em fração do forward


# ------------------------------------------------------------------------------------------- pasta

@runtime_checkable
class Pasta(Protocol):
    """Onde estão os arquivos do pipeline: uma pasta local (`PastaLocal`) ou o Workspace lido pelo SDK (o app)."""

    def nomes(self) -> list[str]:
        """Nomes dos arquivos da pasta (sem subpastas)."""

    def ler(self, nome: str) -> bytes:
        """Conteúdo do arquivo; `FileNotFoundError` se ele não existe."""

    def caminho(self, nome: str) -> PurePath:
        """Caminho do arquivo, para a proveniência e as mensagens."""


@dataclass(frozen=True)
class PastaLocal:
    """Uma pasta do sistema de arquivos (o padrão dos notebooks)."""

    raiz: Path

    def nomes(self) -> list[str]:
        return sorted(p.name for p in self.raiz.iterdir() if p.is_file()) if self.raiz.is_dir() else []

    def ler(self, nome: str) -> bytes:
        caminho = self.raiz / nome
        if not nome or not caminho.is_file():
            raise FileNotFoundError(str(caminho))
        return caminho.read_bytes()

    def caminho(self, nome: str) -> PurePath:
        return self.raiz / nome


def como_pasta(pasta: Pasta | Path | str) -> Pasta:
    """Um caminho vira `PastaLocal`; um objeto `Pasta` passa como está."""
    return pasta if isinstance(pasta, Pasta) else PastaLocal(Path(pasta))


# ------------------------------------------------------------------------------------------ rodada

@dataclass(frozen=True)
class Rodada:
    """Uma rodada aprovada: a evidência de validação, o RESULTS conferido e os objetos dele."""

    validacao_path: PurePath
    results_path: PurePath
    sha256: str
    validacao: dict
    objetos: dict
    ignoradas: tuple[str, ...] = ()

    @property
    def metadata(self) -> dict:
        return self.objetos["metadata"]

    @property
    def data_mercado(self) -> date:
        return date.fromisoformat(str(self.metadata["market_date"])[:10])

    @property
    def decisao(self) -> str:
        return str(self.validacao["decision"])

    @property
    def warn_count(self) -> int:
        return int(self.validacao.get("warn_count", 0))

    @property
    def ressalvas(self) -> list:
        return list(self.validacao.get("warnings", []))

    def proveniencia(self) -> dict:
        """Para o relatório e o JSON do notebook 12."""
        return {"validation_file": self.validacao_path.name, "results_file": self.results_path.name,
                "results_sha256": self.sha256, "market_date": self.data_mercado.isoformat(),
                "validation_decision": self.decisao, "validation_warn_count": self.warn_count}


def _carimbo(nome: str, padrao: re.Pattern) -> datetime | None:
    m = padrao.match(nome)
    return datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S") if m else None


def _motivo_reprovacao(validacao: dict) -> str | None:
    if validacao.get("schema_version") != SCHEMA_VALIDACAO:
        return f"schema_version {validacao.get('schema_version')} (esperado {SCHEMA_VALIDACAO})"
    if validacao.get("fail_count") != 0 or not validacao.get("approved_for_risk"):
        return f"não aprovada para risco (FAIL={validacao.get('fail_count')})"
    if validacao.get("decision") not in DECISOES_APROVADAS:
        return f"decisão {validacao.get('decision')!r}"
    return None


def _data_da_validacao(validacao: dict) -> date | None:
    try:
        return date.fromisoformat(str(validacao.get("market_date"))[:10])
    except ValueError:
        return None


def ultima_rodada_aprovada(pasta: Pasta | Path | str, prefixo: str = "superficieVol", *,
                           arquivo_validacao: str | None = None) -> Rodada:
    """A rodada aprovada da data de mercado mais recente em `pasta`, a de execução mais nova nessa data (ou a de
    `arquivo_validacao`, para backfill). Uma data antiga refeita depois não passa na frente (ver o docstring do módulo).

    `pasta`: caminho local ou um objeto `Pasta` (o Workspace lido pelo SDK, no app).
    """
    fonte = como_pasta(pasta)
    if arquivo_validacao:
        if arquivo_validacao not in fonte.nomes():
            raise RuntimeError(f"Validação não encontrada: {fonte.caminho(arquivo_validacao)}")
        validacao = json.loads(fonte.ler(arquivo_validacao).decode("utf-8"))
        motivo = _motivo_reprovacao(validacao)
        if motivo:
            raise RuntimeError(f"{arquivo_validacao} não está aprovada: {motivo}")
        return _rodada_conferida(fonte, arquivo_validacao, validacao, prefixo)

    padrao = re.compile(rf"^VALIDATION_{re.escape(prefixo)}_(\d{{8}})_(\d{{6}})\.json$")
    datados = sorted(((c, nome) for nome in fonte.nomes() if (c := _carimbo(nome, padrao))), reverse=True)
    if not datados:
        raise RuntimeError(f"Nenhuma validação VALIDATION_{prefixo}_*.json em {fonte.caminho('')}. "
                           "Rode o pipeline (01 e 02) antes.")
    escolhida, reprovadas = None, []  # (data, carimbo, nome, validacao); (data, carimbo, texto)
    for carimbo, nome in datados:
        if escolhida is not None and carimbo.date() <= escolhida[0]:
            break  # executada na data escolhida ou antes: a data de mercado dela não é mais recente
        validacao = json.loads(fonte.ler(nome).decode("utf-8"))
        data = _data_da_validacao(validacao)
        motivo = _motivo_reprovacao(validacao) or (None if data else "market_date ausente ou inválida")
        if motivo:
            reprovadas.append((data, carimbo, f"{nome}: {motivo}"))
        elif escolhida is None or data > escolhida[0]:
            escolhida = (data, carimbo, nome, validacao)
    if escolhida is None:
        raise RuntimeError("Nenhuma validação aprovada: " + "; ".join(texto for _, _, texto in reprovadas))
    data, carimbo, nome, validacao = escolhida
    # As reprovadas que passariam na frente: data mais recente, ou a mesma data executada depois.
    ignoradas = tuple(texto for d, c, texto in reprovadas if d is None or (d, c) > (data, carimbo))
    return _rodada_conferida(fonte, nome, validacao, prefixo, ignoradas)


def _rodada_conferida(fonte: Pasta, nome: str, validacao: dict, prefixo: str, ignoradas: tuple = ()) -> Rodada:
    """A rodada de uma validação aprovada, com o RESULTS conferido (existe, SHA-256, schema, data de mercado);
    `RuntimeError` com o motivo se não confere."""
    from ibov_barrier.results_bundle import read_bundle

    results = str(validacao.get("results_file", ""))
    try:
        dados = fonte.ler(results)
    except FileNotFoundError:
        raise RuntimeError(f"RESULTS aprovado não encontrado: {fonte.caminho(results)}") from None
    sha = hashlib.sha256(dados).hexdigest()
    if sha != validacao.get("results_sha256"):
        raise RuntimeError(f"{results} foi alterado depois da validação (SHA-256 divergente).")
    objetos = read_bundle(BytesIO(dados))
    meta = objetos.get("metadata", {})
    if prefixo == "superficieVol" and meta.get("schema_version") != SCHEMA_RESULTS_IBOV:
        raise RuntimeError(f"{results}: RESULTS do IBOV com schema_version {meta.get('schema_version')} "
                           f"(esperado {SCHEMA_RESULTS_IBOV}).")
    if validacao.get("market_date") != meta.get("market_date"):
        raise RuntimeError("Data de mercado divergente entre RESULTS e VALIDATION.")
    return Rodada(fonte.caminho(nome), fonte.caminho(results), sha, validacao, objetos, tuple(ignoradas))


def _rodadas_por_execucao(fonte: Pasta, prefixo: str, limite: date | None, parar=None):
    """As rodadas aprovadas de `fonte`, uma por data de mercado (a validação aprovada mais nova da data), até `limite`
    (inclusive), na ordem dos arquivos: do carimbo de execução mais novo para o mais antigo. Gerador de
    `(carimbo, data, rodada, motivo)`, que lê cada arquivo só quando chega nele e termina antes de ler o primeiro
    carimbo em que `parar(carimbo)` é verdadeiro.

    Uma validação não aprovada, ilegível ou cujo RESULTS não confere (ausente, alterado, de outro schema ou ilegível)
    vem com `rodada = None` e o motivo (`data = None` se a própria validação é ilegível), e a data fica para uma
    validação mais antiga: a mesma escolha de `risco.diario` sobre o histórico.
    """
    padrao = re.compile(rf"^VALIDATION_{re.escape(prefixo)}_(\d{{8}})_(\d{{6}})\.json$")
    datados = sorted(((c, nome) for nome in fonte.nomes() if (c := _carimbo(nome, padrao))), reverse=True)
    vistas = set()
    for carimbo, nome in datados:
        if parar is not None and parar(carimbo):
            return
        try:
            validacao = json.loads(fonte.ler(nome).decode("utf-8"))
            data = date.fromisoformat(str(validacao.get("market_date"))[:10])
        except Exception as exc:  # uma evidência ilegível não derruba a janela
            yield carimbo, None, None, f"{nome}: {type(exc).__name__}: {exc}"
            continue
        if (limite is not None and data > limite) or data in vistas:
            continue
        motivo = _motivo_reprovacao(validacao)
        if motivo:
            yield carimbo, data, None, f"{nome}: {motivo}"
            continue
        try:
            rodada = _rodada_conferida(fonte, nome, validacao, prefixo)
        except RuntimeError as exc:
            yield carimbo, data, None, f"{nome}: {exc}"
            continue
        except Exception as exc:  # RESULTS ilegível: fica de fora, como em `risco.ler_historico`
            yield carimbo, data, None, f"{nome}: {type(exc).__name__}: {exc}"
            continue
        vistas.add(data)
        yield carimbo, data, rodada, ""


def rodadas_aprovadas(pasta: Pasta | Path | str, prefixo: str = "superficieVol", *, ate: date | None = None):
    """As rodadas aprovadas, uma por data de mercado (a validação aprovada mais nova da data), até `ate` (inclusive).
    Gerador de `(rodada, motivo)`: lê cada RESULTS só quando chega nele.

    A ordem é a dos arquivos, do carimbo de execução mais novo para o mais antigo. Normalmente é a das datas de
    mercado, mas uma rodada refeita depois (o backfill de uma data antiga) vem na posição do carimbo dela.

    Uma validação não aprovada, ilegível ou cujo RESULTS não confere vem com `rodada = None` e o motivo, e a data fica
    para uma validação mais antiga. Diferente de `ultima_rodada_aprovada`, uma falha de integridade não para tudo:
    aqui a rodada é uma entre várias (a forma do sorriso de `forma_recente`).
    """
    limite = None if ate is None else date.fromisoformat(str(ate)[:10])
    for _, _, rodada, motivo in _rodadas_por_execucao(como_pasta(pasta), prefixo, limite):
        yield rodada, motivo


def forma_recente(pasta: Pasta | Path | str, *, ate: date, janela: int = JANELA_FORMA) -> tuple[FormaSorriso, dict]:
    """A forma do sorriso da superfície ajustada (`produtos.sorriso`) para a rodada de `ate`: a mediana da forma
    ajustada nos últimos `janela` pregões do IBOV com ajuste, `ate` incluído, sem olhar o futuro. É a mesma conta de
    `risco.formas_diarias`, lendo só as rodadas da janela.

    Um pregão entra se a rodada é aprovada, o mercado se monta (`estado_ibov`) e o ajuste do dia sai. A janela são as
    `janela` datas de mercado mais recentes com ajuste, e não as últimas execuções: uma data antiga refeita depois
    tem um carimbo novo, mas só entra se for uma dessas datas. A leitura para quando o carimbo de execução fica antes
    da data mais antiga da janela: uma rodada não roda antes da data de mercado dela, então as mais antigas não entram.

    Devolve a forma e a proveniência (b, c, pregões, primeira e última data, os pulados da janela). `ValueError` se
    nenhum pregão entra.
    """
    if int(janela) < 1:
        raise ValueError("a janela da forma deve ter pelo menos 1 pregão")
    janela = int(janela)
    limite = date.fromisoformat(str(ate)[:10])
    formas, puladas = {}, []  # data de mercado -> forma do dia; (data, motivo)

    def parar(carimbo) -> bool:  # executada antes da data mais antiga da janela: as datas dela também são
        return len(formas) >= janela and carimbo.date() < sorted(formas)[-janela]

    for _, data, rodada, motivo in _rodadas_por_execucao(como_pasta(pasta), "superficieVol", limite, parar):
        if rodada is None:
            puladas.append((data, motivo))
            continue
        try:
            estado_ibov(rodada)
            ajuste = ajustar_sorriso(rodada.objetos["surface_data"])
        except ValueError as exc:
            puladas.append((data, f"{data}: {exc}"))
            continue
        formas[data] = ajuste.forma
    if not formas:
        raise ValueError(f"nenhum pregão aprovado do IBOV com ajuste do sorriso até {ate}: "
                         + "; ".join(m for _, m in puladas))
    datas = sorted(formas)[-janela:]
    forma = forma_mediana([formas[d] for d in datas])
    return forma, {"superficie": "ajustada", "forma_b": forma.b, "forma_c": forma.c, "forma_pregoes": len(datas),
                   "forma_janela": janela, "forma_de": datas[0].isoformat(), "forma_ate": datas[-1].isoformat(),
                   "forma_pulados": [m for d, m in puladas if d is None or d >= datas[0]]}


# ----------------------------------------------------------------------------------- bases de tempo

def tempo_act365_b3(data_mercado: date, *, calendario=None, origem: date | None = None) -> Callable[[float], float]:
    """Conversão do prazo DU/252 para o T ACT/365 da superfície, pelo calendário da B3 (exige `exchange_calendars`).

    DU inteiro: dias corridos entre `data_mercado` e a sessão de número DU depois dela, sobre 365. É a conta do 01
    para um vencimento que cai numa sessão: `tenor_bd = business_days(data, vencimento)` e
    `T = (vencimento − data) / 365`. DU fracionário (o theta anda um pedaço de DU): linear entre os dois inteiros.
    Além do último dia do calendário, projeta dias de semana, como `business_days`.

    - `calendario`: o calendário da B3. Padrão: o da `di_curve`, que vai até hoje + 1 ano. O S&P 500 em reais passa
      o calendário estendido de `rodada_spx`, porque o COE dele passa de um ano.
    - `origem`: a data de onde os dias corridos contam (padrão: `data_mercado`). No S&P 500, a data de mercado do
      SPX, a base do T da superfície dele.
    """
    if calendario is None:
        from ibov_barrier.di_curve.conventions import bvmf_calendar

        calendario = bvmf_calendar()
    cal = calendario
    origem = data_mercado if origem is None else origem
    fim = cal.last_session.date()
    sessoes: list[date] = []
    if data_mercado < fim:
        sessoes = [s.date() for s in cal.sessions_in_range((data_mercado + timedelta(days=1)).isoformat(),
                                                          fim.isoformat())]
    base = fim if data_mercado < fim else data_mercado
    cache: dict[int, int] = {}

    def dias(n: int) -> int:
        if n <= 0:
            return (data_mercado - origem).days
        if n not in cache:
            if n <= len(sessoes):
                d = sessoes[n - 1]
            else:
                d = np.busday_offset(np.datetime64(base + timedelta(days=1)), n - len(sessoes) - 1,
                                     roll="forward").astype("datetime64[D]").item()
            cache[n] = (d - origem).days
        return cache[n]

    def converter(prazo: float) -> float:
        du = max(float(prazo), 0.0) * DU_ANO
        inteiro = math.floor(du + 1e-9)
        fracao = du - inteiro
        if abs(fracao) < 1e-9:
            return dias(inteiro) / 365.0
        return ((1.0 - fracao) * dias(inteiro) + fracao * dias(inteiro + 1)) / 365.0

    return converter


# -------------------------------------------------------------------------------------- superfície

def call_no_forward(k, vol, t: float) -> np.ndarray:
    """Call de Black em fração do forward, sem desconto: N(d1) − e^k·N(d2), com k = ln(K/F)."""
    from scipy.stats import norm

    k, vol = np.asarray(k, dtype=float), np.asarray(vol, dtype=float)
    s = vol * math.sqrt(float(t))
    d1 = (-k + 0.5 * s * s) / s
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - s)


def _sem_subida_da_call(k: np.ndarray, vols: np.ndarray, t: float, negocios: np.ndarray) -> list[int]:
    """Índices (em ordem de k) do maior conjunto de pontos em que a call não sobe com o strike: a maior
    subsequência não crescente de `call_no_forward`. Empate: mais negócios, depois mais perto do dinheiro."""
    c = call_no_forward(k, vols, t)
    n = len(k)
    melhor = [(1, float(negocios[j]), -abs(float(k[j]))) for j in range(n)]
    anterior = [-1] * n
    for j in range(n):
        for i in range(j):
            if c[j] <= c[i] + _TOL_CALL:
                candidato = (melhor[i][0] + 1, melhor[i][1] + float(negocios[j]), melhor[i][2] - abs(float(k[j])))
                if candidato > melhor[j]:
                    melhor[j], anterior[j] = candidato, i
    j = max(range(n), key=lambda x: melhor[x])
    ficam = []
    while j != -1:
        ficam.append(j)
        j = anterior[j]
    return sorted(ficam)


def _perdas_de_convexidade(k: np.ndarray, vols: np.ndarray, t: float) -> int:
    """Quantos trechos entre pontos vizinhos têm a inclinação da call (em K/F) menor que a do trecho anterior."""
    if len(k) < 3:
        return 0
    c = call_no_forward(k, vols, t)
    inclinacao = np.diff(c) / np.diff(np.exp(k))
    return int((np.diff(inclinacao) < -_TOL_CALL).sum())


@dataclass(frozen=True, eq=False)
class Vencimento:
    """Um vencimento da superfície: os pontos (k, vol) que entram na regra, em ordem crescente de k.

    - `pontos_dados`: os pontos da rodada nesse vencimento, antes da limpeza.
    - `dentro_do_dinheiro`: quantos saíram por estarem dentro do dinheiro (call com K < F, put com K ≥ F).
    - `removidos`: os que saíram porque a call subia com o strike, como (k, vol, tipo).
    - `convexidade`: trechos em que a call perde a convexidade entre os pontos que ficam (só reportado).
    """

    t: float                  # T da superfície (ACT/365 no IBOV)
    du: int | None            # DU do vencimento (o `tenor_bd` do 01), quando a rodada traz
    k: np.ndarray
    vols: np.ndarray
    pontos_dados: int | None = None
    dentro_do_dinheiro: int = 0
    removidos: tuple[tuple[float, float, str], ...] = ()
    convexidade: int = 0

    @property
    def pontos(self) -> int:
        return len(self.k)

    @property
    def prazo(self) -> float:
        """Prazo na convenção do ativo (DU/252); sem o DU, o próprio T."""
        return self.du / DU_ANO if self.du is not None else self.t

    @property
    def dias_uteis(self) -> int:
        return self.du if self.du is not None else int(round(self.t * DU_ANO))

    def vol(self, k: float) -> float:
        """Linear em k entre os strikes com dados; plana além deles."""
        return float(np.interp(k, self.k, self.vols))

    def cobre(self, k: float) -> bool:
        return self.pontos > 0 and self.k[0] - _TOL_K <= k <= self.k[-1] + _TOL_K


@dataclass(frozen=True, eq=False)
class SuperficieVol:
    """Vol implícita do notebook 01 como função `vol(strike, prazo)` para o `MercadoAtivo`.

    - `pontos`: (ln(K/F), T) de cada observação, com T na base da superfície; `vols`: a vol implícita.
    - `curva` e `dividendos`: o r e o q do forward, no prazo do ativo, fixos na rodada.
    - `du`: o DU de cada ponto (o `tenor_bd` do 01), opcional; dá o prazo de cada vencimento na base do ativo.
    - `prazo_superficie`: converte o prazo do ativo (DU/252) no T da superfície (ACT/365); `None` = mesma base.
    - `min_pontos`: mínimo de pontos para um vencimento entrar na regra (depois da limpeza).
    - `avisos`: observações da montagem (por exemplo, T do 01 diferente da conversão pelo calendário).
    - `tipos`: "CALL" ou "PUT" de cada ponto, opcional; com ele, só os pontos fora do dinheiro entram.
    - `negocios`: negócios de cada ponto, opcional; desempata a limpeza.
    - `limpeza`: tira os pontos em que a call sobe com o strike (padrão). `False` só para comparação.
    - `forward_superficie`: F em função do T da superfície. Com ele, `curva` e `dividendos` não entram no forward:
      é o caso do S&P 500, em que o k de cada ponto vem do forward da paridade do vencimento.

    `__call__` e `com_regra` dão a vol do pricer (reescalada para a base do ativo); `cotada` dá a vol da superfície.
    """

    spot: float
    curva: object
    dividendos: object
    pontos: np.ndarray
    vols: np.ndarray
    du: np.ndarray | None = None
    prazo_superficie: Callable[[float], float] | None = None
    min_pontos: int = MIN_PONTOS_VENCIMENTO
    avisos: tuple[str, ...] = ()
    tipos: np.ndarray | None = None
    negocios: np.ndarray | None = None
    limpeza: bool = True
    forward_superficie: Callable[[float], float] | None = None
    _vencimentos: tuple = field(default=(), init=False, repr=False)
    _descartados: tuple = field(default=(), init=False, repr=False)
    _linear: object = field(default=None, init=False, repr=False)
    _vizinho: object = field(default=None, init=False, repr=False)

    def __post_init__(self):
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

        pontos = np.asarray(self.pontos, dtype=float)
        vols = np.asarray(self.vols, dtype=float)
        if pontos.ndim != 2 or pontos.shape[1] != 2 or len(pontos) != len(vols):
            raise ValueError("pontos deve ser (n, 2) com (ln(K/F), T), e vols ter n valores")
        if len(pontos) < 3 or len(np.unique(pontos[:, 1])) < 2:
            raise ValueError("a superfície precisa de pelo menos 3 pontos em 2 vencimentos")
        if not (np.all(np.isfinite(pontos)) and np.all(np.isfinite(vols)) and np.all(vols > 0)):
            raise ValueError("pontos e vols devem ser finitos, e as vols positivas")
        if np.any(pontos[:, 1] <= 0):
            raise ValueError("os vencimentos da superfície devem ter T positivo")
        du = None if self.du is None else np.asarray(self.du, dtype=float)
        if du is not None and du.shape != (len(pontos),):
            raise ValueError("du deve ter um valor por ponto")
        if int(self.min_pontos) < 1:
            raise ValueError("min_pontos deve ser pelo menos 1")
        tipos = None if self.tipos is None else np.array([str(x).strip().upper() for x in self.tipos])
        if tipos is not None and tipos.shape != (len(pontos),):
            raise ValueError("tipos deve ter um valor por ponto")
        negocios = (np.zeros(len(pontos)) if self.negocios is None
                    else np.nan_to_num(np.asarray(self.negocios, dtype=float), nan=0.0))
        if negocios.shape != (len(pontos),):
            raise ValueError("negocios deve ter um valor por ponto")

        usados, descartados = [], []
        for t in np.unique(pontos[:, 1]):
            dentro = pontos[:, 1] == t
            k, v, n = pontos[dentro, 0], vols[dentro], negocios[dentro]
            tp = tipos[dentro] if tipos is not None else np.full(len(k), "")
            itm = ((tp == "CALL") & (k < 0)) | ((tp == "PUT") & (k >= 0))
            k, v, n, tp = k[~itm], v[~itm], n[~itm], tp[~itm]
            ks = np.unique(k)
            vs = np.array([v[k == x].mean() for x in ks])
            ns = np.array([n[k == x].sum() for x in ks])
            tps = np.array(["/".join(sorted(set(tp[k == x]) - {""})) for x in ks])
            removidos = ()
            if self.limpeza and len(ks) >= 2:
                ficam = _sem_subida_da_call(ks, vs, float(t), ns)
                removidos = tuple((float(ks[i]), float(vs[i]), str(tps[i])) for i in range(len(ks)) if i not in ficam)
                ks, vs = ks[ficam], vs[ficam]
            du_t = None
            if du is not None:
                valores = np.unique(du[dentro])
                if len(valores) != 1:
                    raise ValueError(f"o vencimento T = {t:g} tem mais de um DU: {valores.tolist()}")
                du_t = int(round(float(valores[0])))
            fatia = Vencimento(float(t), du_t, ks, vs, pontos_dados=int(dentro.sum()),
                               dentro_do_dinheiro=int(itm.sum()), removidos=removidos,
                               convexidade=_perdas_de_convexidade(ks, vs, float(t)))
            (usados if fatia.pontos >= int(self.min_pontos) else descartados).append(fatia)
        if not usados:
            raise ValueError(f"nenhum vencimento tem pelo menos {self.min_pontos} pontos depois da limpeza")

        object.__setattr__(self, "pontos", pontos)
        object.__setattr__(self, "vols", vols)
        object.__setattr__(self, "du", du)
        object.__setattr__(self, "avisos", tuple(self.avisos))
        object.__setattr__(self, "tipos", tipos)
        object.__setattr__(self, "negocios", negocios)
        object.__setattr__(self, "_vencimentos", tuple(usados))
        object.__setattr__(self, "_descartados", tuple(descartados))
        object.__setattr__(self, "_linear", LinearNDInterpolator(pontos, vols))
        object.__setattr__(self, "_vizinho", NearestNDInterpolator(pontos, vols))

    # ------------------------------------------------------------------------------ tempo e forward

    def tempo_superficie(self, prazo: float) -> float:
        """T da superfície (ACT/365 no IBOV) para um prazo na base do ativo (DU/252)."""
        return float(prazo) if self.prazo_superficie is None else float(self.prazo_superficie(prazo))

    def forward(self, prazo: float, t_sup: float | None = None) -> float:
        """F pela conta do 01: spot · e^((r − q)·T), com r e q no prazo do ativo e T o da superfície. Com
        `forward_superficie`, F(T) vem dele."""
        t = self.tempo_superficie(prazo) if t_sup is None else float(t_sup)
        if self.forward_superficie is not None:
            return float(self.forward_superficie(t))
        r = float(self.curva.taxa_em(prazo))
        q = float(self.dividendos(prazo))
        return self.spot * math.exp((r - q) * t)

    def moneyness(self, strike: float, prazo: float, t_sup: float | None = None) -> float:
        return math.log(float(strike) / self.forward(prazo, t_sup))

    # ------------------------------------------------------------------------------------- regra

    def vencimentos_usados(self, t: float) -> list[Vencimento]:
        """O vencimento (ou os dois vizinhos) de onde sai a vol no T da superfície `t`."""
        vs = self._vencimentos
        if t <= vs[0].t + _TOL_T:
            return [vs[0]]
        if t >= vs[-1].t - _TOL_T:
            return [vs[-1]]
        i = int(np.searchsorted([v.t for v in vs], t))  # vs[i - 1].t < t <= vs[i].t
        return [vs[i]] if abs(t - vs[i].t) <= _TOL_T else [vs[i - 1], vs[i]]

    def _por_vencimento(self, k: float, t: float) -> tuple[float, str]:
        vs = self._vencimentos
        usados = self.vencimentos_usados(t)
        notas = []
        if t < vs[0].t - _TOL_ROTULO_T:
            notas.append(REGRA_ANTES_DO_PRIMEIRO)
        elif t > vs[-1].t + _TOL_ROTULO_T:
            notas.append(REGRA_DEPOIS_DO_ULTIMO)
        if len(usados) == 1:
            vol = usados[0].vol(k)
        else:
            a, b = usados
            wa, wb = a.vol(k) ** 2 * a.t, b.vol(k) ** 2 * b.t
            w = wa + (wb - wa) * (t - a.t) / (b.t - a.t)
            vol = math.sqrt(w / t)
        if any(not v.cobre(k) for v in usados):
            notas.insert(0, REGRA_FORA_DOS_STRIKES)
        return float(vol), "; ".join(notas) or REGRA_INTERPOLADA

    def cotada(self, strike: float, prazo: float, *, t_sup: float | None = None) -> tuple[float, str]:
        """(vol da superfície, por ano da base da superfície; regra) no strike e no prazo do ativo."""
        t = self.tempo_superficie(prazo) if t_sup is None else float(t_sup)
        return self._por_vencimento(self.moneyness(strike, prazo, t), t)

    def com_regra(self, strike: float, prazo: float) -> tuple[float, str]:
        """(vol do pricer, regra). A vol cotada vem reescalada por √(T_sup / prazo): a variância total no pricer,
        que usa o prazo do ativo, fica σ²·T_sup."""
        t = self.tempo_superficie(prazo)
        vol, regra = self.cotada(strike, prazo, t_sup=t)
        if prazo > 0 and t > 0:
            vol *= math.sqrt(t / float(prazo))
        return vol, regra

    def __call__(self, strike: float, prazo: float) -> float:
        return self.com_regra(strike, prazo)[0]

    def regra_01(self, strike: float, prazo: float, *, t_sup: float | None = None) -> tuple[float, str]:
        """A regra do notebook 01 (griddata linear em (ln(K/F), T), vizinho mais próximo fora do casco).

        Fica só para a conferência com o contrato de referência do 01; os produtos usam a regra por vencimento.
        """
        t = self.tempo_superficie(prazo) if t_sup is None else float(t_sup)
        k = self.moneyness(strike, prazo, t)
        v = float(np.asarray(self._linear(k, t)).ravel()[0])
        if np.isfinite(v):
            return v, "linear"
        return float(np.asarray(self._vizinho(k, t)).ravel()[0]), "vizinho mais próximo"

    # --------------------------------------------------------------------------------- leitura

    @property
    def vencimentos(self) -> tuple[Vencimento, ...]:
        """Os vencimentos que entram na regra (com pelo menos `min_pontos` pontos), do mais curto ao mais longo."""
        return self._vencimentos

    @property
    def descartados(self) -> tuple[Vencimento, ...]:
        """Os vencimentos com menos de `min_pontos` pontos, fora da regra."""
        return self._descartados

    def com_choque_no_vencimento(self, indice: int, choque: float) -> "SuperficieVol":
        """Cópia com as vols do vencimento `indice` (em `vencimentos`) deslocadas de `choque` (0,01 = 1 ponto).

        É o choque da vega por vencimento (B3): os outros vencimentos e a limpeza ficam como estão. Pelo índice, não
        pelo DU, porque dois vencimentos podem ter o mesmo DU (o S&P 500 em 23/12 e 24/12).
        """
        from copy import copy
        from dataclasses import replace as substituir

        if not 0 <= int(indice) < len(self._vencimentos):
            raise IndexError(f"vencimento {indice} fora da regra (0 a {len(self._vencimentos) - 1})")
        fatias = list(self._vencimentos)
        fatia = fatias[int(indice)]
        vols = fatia.vols + float(choque)
        if np.any(vols <= 0):
            raise ValueError("vol chocada ficou negativa ou zero")
        fatias[int(indice)] = substituir(fatia, vols=vols)
        nova = copy(self)
        object.__setattr__(nova, "_vencimentos", tuple(fatias))
        return nova

    @property
    def prazo_maximo(self) -> float:
        """Prazo (base do ativo) do último vencimento da regra."""
        return self._vencimentos[-1].prazo

    @property
    def prazo_minimo(self) -> float:
        return self._vencimentos[0].prazo

    def cobertura(self, niveis: Mapping[str, float] | None = None) -> list[dict]:
        """Por vencimento (os da regra e os descartados, do mais curto ao mais longo): DU, T, pontos (os que ficam
        e os da rodada), o que a limpeza tirou, a faixa de strikes com dados (em pontos e em fração do spot) e,
        para cada nível, se ela o cobre. Sem pontos depois da limpeza, a faixa fica `None`."""
        niveis = dict(niveis or {})
        linhas = []
        for v in sorted(self._vencimentos + self._descartados, key=lambda x: x.t):
            f = self.forward(v.prazo, v.t)
            baixo, alto = (f * math.exp(v.k[0]), f * math.exp(v.k[-1])) if v.pontos else (None, None)
            linha = {"du": v.dias_uteis, "t": v.t, "pontos": v.pontos, "pontos_dados": v.pontos_dados,
                     "dentro_do_dinheiro": v.dentro_do_dinheiro, "call_subia": len(v.removidos),
                     "strikes_call_subia": [f * math.exp(k) for k, _, _ in v.removidos],
                     "perdas_de_convexidade": v.convexidade, "entra": v.pontos >= int(self.min_pontos),
                     "strike_min": baixo, "strike_max": alto,
                     "strike_min_pct": None if baixo is None else baixo / self.spot,
                     "strike_max_pct": None if alto is None else alto / self.spot}
            for nome, nivel in niveis.items():
                linha[f"cobre_{nome}"] = bool(v.cobre(math.log(float(nivel) / f)))
            linhas.append(linha)
        return linhas


def prazo_por_cobertura(superficie: SuperficieVol, niveis: Sequence[float], *,
                        prazo_minimo_du: int = 0) -> int | None:
    """DU do vencimento mais longo da regra (pelo menos `min_pontos` pontos) cujos strikes com dados cobrem todos os
    `niveis` (strike, cap...). `None` se nenhum vencimento a partir de `prazo_minimo_du` cobre."""
    nomes = {f"n{i}": float(n) for i, n in enumerate(niveis)}
    for linha in reversed(superficie.cobertura(nomes)):
        if linha["entra"] and linha["du"] >= prazo_minimo_du and all(linha[f"cobre_{n}"] for n in nomes):
            return int(linha["du"])
    return None


# --------------------------------------------------------------------------------------------- estado

def _q_linear_em_du(tenores_du: np.ndarray, q: np.ndarray):
    def dividendos(prazo: float) -> float:
        return float(np.interp(float(prazo) * DU_ANO, tenores_du, q))
    return dividendos


def estado_ibov(rodada: Rodada | dict, *, spread_emissor_bp: float = 0.0, ativo: str = "IBOV",
                min_pontos: int = MIN_PONTOS_VENCIMENTO, forma_sorriso: FormaSorriso | None = None) -> EstadoMercado:
    """`EstadoMercado` do IBOV a partir de uma `Rodada` (ou dos objetos de um RESULTS do notebook 01).

    Com `forma_sorriso`, a superfície é a do ajuste conjunto do sorriso (`produtos.sorriso`): os níveis do dia com
    essa forma, numa grade de k. Sem ela, os pontos do dia, como o 01 gravou.
    """
    from ibov_barrier.di_curve.curve import DiscountCurve

    objetos = rodada.objetos if isinstance(rodada, Rodada) else rodada
    for nome in ("metadata", "curve", "surface_data"):
        if nome not in objetos:
            raise ValueError(f"RESULTS sem o objeto {nome!r}")
    meta = objetos["metadata"]
    curva_df = objetos["curve"].dropna(subset=["tenor_bd", "r_cont", "q_cont"]).sort_values("tenor_bd")
    if len(curva_df) < 2:
        raise ValueError("a curva do RESULTS precisa de pelo menos 2 vértices")
    tenores = curva_df["tenor_bd"].to_numpy(dtype=float)
    curva = CurvaDI(DiscountCurve.from_di1(tenores, np.expm1(curva_df["r_cont"].to_numpy(dtype=float))))
    dividendos = _q_linear_em_du(tenores, curva_df["q_cont"].to_numpy(dtype=float))

    sup = objetos["surface_data"]
    avisos = []
    if forma_sorriso is not None:
        ajuste = ajustar_sorriso(sup, forma_sorriso)
        sup = superficie_ajustada(sup, ajuste)
        fora = sup.attrs["fora_do_calendario"]
        avisos.append(f"Superfície ajustada: forma b = {ajuste.forma.b:+.4f}, c = {ajuste.forma.c:+.4f}; "
                      f"{ajuste.total_pontos} pontos no ajuste, {ajuste.fora} fora"
                      + (f"; vencimentos fora pela arbitragem de calendário (DU): {fora}" if fora else "") + ".")
    sup = sup.dropna(subset=["log_moneyness", "T", "implied_vol"])
    sup = sup.drop_duplicates(["T", "log_moneyness"])
    spot = float(meta["spot"])
    data = date.fromisoformat(str(meta["market_date"])[:10]) if meta.get("market_date") else None
    conversao = tempo_act365_b3(data) if data is not None else None
    du = sup["tenor_bd"].to_numpy(dtype=float) if "tenor_bd" in sup.columns else None
    tipos = sup["option_type"].to_numpy() if "option_type" in sup.columns else None
    negocios = sup["trades"].to_numpy(dtype=float) if "trades" in sup.columns else None

    if conversao is None:
        avisos.append("RESULTS sem data de mercado: a vol é consultada no prazo DU/252, sem a conversão para "
                      "ACT/365.")
    elif du is not None:
        for t, d in sorted({(float(t), float(d)) for t, d in zip(sup["T"], du)}):
            diferenca = (conversao(d / DU_ANO) - t) * 365.0
            if abs(diferenca) > 1e-6:
                avisos.append(f"Vencimento de {int(round(d))} DU: o T do 01 (ACT/365) difere da conversão pelo "
                              f"calendário da B3 em {diferenca:+.1f} dia(s) corrido(s).")

    superficie = SuperficieVol(spot=spot, curva=curva, dividendos=dividendos,
                               pontos=sup[["log_moneyness", "T"]].to_numpy(dtype=float),
                               vols=sup["implied_vol"].to_numpy(dtype=float), du=du, prazo_superficie=conversao,
                               min_pontos=min_pontos, avisos=tuple(avisos), tipos=tipos, negocios=negocios)
    return EstadoMercado(ativos={ativo: MercadoAtivo(spot=spot, vol=superficie, dividendos=dividendos)},
                         curvas={"BRL": curva}, spread_emissor_bp=spread_emissor_bp, data=data)


def conferir_referencia(estado: EstadoMercado, metadata: dict, ativo: str = "IBOV") -> list[dict]:
    """r, q e vol do estado no contrato de referência do notebook 01 (target_strike, target_maturity), lado a
    lado com os números que o 01 gravou.

    O 01 usa `target_maturity` como DU/252 no r e no q e como T da superfície na vol; a conferência faz igual.
    - "vol no strike (regra do 01)": a mesma regra do 01 (`griddata`); a diferença confere a reconstrução.
    - "vol no strike (regra do COE)": a regra por vencimento, a que os produtos usam; a diferença é de modelo.
    A diferença do q vem da interpolação (ver o docstring do módulo).
    """
    prazo = float(metadata["target_maturity"])
    strike = float(metadata["target_strike"])
    mercado = estado.ativo(ativo)
    r = float(estado.curva("BRL").taxa_em(prazo))
    q = mercado.dividendos_em(prazo)
    grandezas = [("r(T)", metadata.get("target_r"), r), ("q(T)", metadata.get("target_q"), q)]
    superficie = mercado.vol
    if isinstance(superficie, SuperficieVol):
        grandezas += [("vol no strike (regra do 01)", metadata.get("target_iv"),
                       superficie.regra_01(strike, prazo, t_sup=prazo)[0]),
                      ("vol no strike (regra do COE)", metadata.get("target_iv"),
                       superficie.cotada(strike, prazo, t_sup=prazo)[0])]
    else:
        grandezas.append(("vol no strike", metadata.get("target_iv"), float(mercado.vol_em(strike, prazo))))
    linhas = []
    for grandeza, rodada, reconstruido in grandezas:
        rodada = None if rodada is None else float(rodada)
        linhas.append({"grandeza": grandeza, "notebook_01": rodada, "reconstruido": float(reconstruido),
                       "diferenca": None if rodada is None else float(reconstruido) - rodada})
    return linhas
