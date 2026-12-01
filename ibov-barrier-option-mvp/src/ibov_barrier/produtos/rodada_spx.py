"""Mercado do S&P 500 em reais (Quanto) a partir das rodadas do pipeline (A6 do plano de COE, segundo caso).

    rodada = ultima_rodada_aprovada(pasta, "spx_superficie")              # notebooks 07 e 11
    quanto = insumos_quanto(pasta, rodada.data_mercado)                     # notebook 09
    data_b3, sprd = sprd_mais_recente(pasta_dados, rodada.data_mercado)    # notebook 00
    estado = estado_spx_brl(rodada, quanto, curva_di_longa(sprd, data_b3), data_b3=data_b3,
                            spread_emissor_bp=100.0)

**Fontes.**
- **SPX:** o `RESULTS_spx_superficie_*` aprovado pelo notebook 11 (`VALIDATION_spx_superficie_*`, com o SHA-256
  conferido, como no notebook 03): spot, forward e r de cada vencimento (paridade do 07) e os pontos da superfície,
  que o 07 já deixa só fora do dinheiro e sem arbitragem de spread vertical.
- **Câmbio:** o `RESULTS_quanto_*` mais recente do notebook 09 com a mesma data de mercado: PTAX, vol do câmbio e
  correlação entre o SPX e o câmbio (retornos semanais, na janela escolhida no 09).
- **Juros em reais:** a curva DI1 inteira do SPRD da B3 (notebook 00). A curva do RESULTS do 01 para em cerca de um
  ano: o calendário da B3 da `exchange_calendars` vai, por padrão, até hoje + 1 ano, e o leitor do DI1 descarta os
  contratos depois dele. Aqui o calendário vai até 2045. Os feriados da B3 são regras (datas fixas e as móveis da
  Páscoa), e a biblioteca os gera para qualquer ano. Nos vértices de até um ano, a curva é a mesma do 01
  (`conferir_curva_di`).

**Payoff Quanto.** O COE paga em reais o retorno do SPX, sem câmbio: nominal × participação ×
min(max(S_T/S_0 − k, 0), ...). Na medida do real, o drift do SPX ganha −ρ·σ_S·σ_X, e o desconto é na curva DI. O
pacote de opções usa o adaptador `Quanto` com câmbio fixo 1: a quantidade, nominal × participação / S_0, já
converte pontos do SPX em reais.

**Dois relógios.** O COE é brasileiro: o título está na curva DI, e o prazo é em DU/252, contado da data da B3. O SPX
vive em ACT/365, contado da data de mercado dele. O prazo em DU vira data pela B3 (calendário estendido), e
T = (data − data do SPX) / 365. Tudo o que é do SPX entra no prazo do COE (τ) com o mesmo total no T dele:
- r USD e q: r'(τ) = r(T)·T/τ e q'(τ) = q(T)·T/τ, e o forward fica o mesmo;
- vols do SPX e do câmbio: σ' = σ·√(T/τ), e a variância total fica a mesma;
- o ajuste Quanto fica −ρ·σ_S·σ_X·T, a covariância no tempo corrido, em que as duas vols foram medidas.

**Forward entre vencimentos.** ln(F/S) é linear em T entre os vencimentos do 07. Antes do primeiro e depois do
último, a taxa ln(F/S)/T fica a do vencimento da ponta. O r USD é linear em T entre os vencimentos e plano fora
deles; q = r − ln(F/S)/T.

**Superfície.** A mesma `SuperficieVol` e a mesma regra do IBOV: por vencimento, linear em k = ln(K/F) entre os
strikes e plana além deles; variância total linear em T entre vencimentos. A limpeza também roda: nos dados do 07 ela
não deve tirar nada, e o que tirar aparece na cobertura. O k de cada ponto vem do forward da paridade do vencimento
(`forward_superficie`). O DU de cada vencimento é contado da data da B3, para a cobertura falar a língua do COE.
"""
from __future__ import annotations

import functools
import hashlib
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from io import BytesIO
from pathlib import Path, PurePath
from typing import BinaryIO

import numpy as np
import pandas as pd

from ibov_barrier.produtos.mercado import DU_ANO, CurvaDI, EstadoMercado, MercadoAtivo, MercadoCambio
from ibov_barrier.produtos.rodada import (MIN_PONTOS_VENCIMENTO, Pasta, Rodada, SuperficieVol, como_pasta,
                                          tempo_act365_b3)

ATIVO_SPX = "SPX"
PAR_QUANTO = "USDBRL"
INICIO_CALENDARIO_B3 = date(2015, 1, 1)
FIM_CALENDARIO_B3 = date(2045, 12, 31)

_TICKER_DI1 = re.compile(r"^DI1([FGHJKMNQUVXZ])(\d{2})$")
_MESES = {"F": 1, "G": 2, "H": 3, "J": 4, "K": 5, "M": 6, "N": 7, "Q": 8, "U": 9, "V": 10, "X": 11, "Z": 12}


# ------------------------------------------------------------------------------- calendário da B3 longo

@functools.lru_cache(maxsize=1)
def calendario_b3_longo():
    """O calendário da B3 (`exchange_calendars`, BVMF) de 2015 a 2045."""
    import exchange_calendars as xc

    from ibov_barrier.di_curve.conventions import CALENDAR_NAME

    return xc.get_calendar(CALENDAR_NAME, start=INICIO_CALENDARIO_B3.isoformat(), end=FIM_CALENDARIO_B3.isoformat())


@functools.lru_cache(maxsize=1)
def _sessoes() -> np.ndarray:
    return np.asarray(calendario_b3_longo().sessions.values).astype("datetime64[D]")


def _dentro(d: date) -> np.datetime64:
    if not INICIO_CALENDARIO_B3 <= d <= FIM_CALENDARIO_B3:
        raise ValueError(f"{d} fora do calendário da B3 estendido ({INICIO_CALENDARIO_B3} a {FIM_CALENDARIO_B3})")
    return np.datetime64(d, "D")


def dias_uteis_b3(inicio: date, fim: date) -> int:
    """Sessões da B3 em (inicio, fim], no calendário estendido. A convenção do DI1 e de `business_days`."""
    if fim < inicio:
        raise ValueError(f"fim ({fim}) antes do início ({inicio})")
    s = _sessoes()
    return int(np.searchsorted(s, _dentro(fim), "right") - np.searchsorted(s, _dentro(inicio), "right"))


def primeira_sessao_do_mes(ano: int, mes: int) -> date:
    """O primeiro dia útil da B3 no mês: o vencimento do DI1."""
    s = _sessoes()
    i = int(np.searchsorted(s, _dentro(date(ano, mes, 1)), "left"))
    d = s[i].astype(object)
    if (d.year, d.month) != (ano, mes):
        raise ValueError(f"sem sessão da B3 em {ano}-{mes:02d}")
    return d


# ------------------------------------------------------------------------------------------- curva DI

def _nome_do_arquivo(fonte) -> str:
    """Nome para as mensagens: o do caminho, ou o atributo `name` de um arquivo em memória."""
    if isinstance(fonte, (str, PurePath)):
        return PurePath(fonte).name
    return str(getattr(fonte, "name", None) or "SPRD em memória")


def di1_do_sprd(sprd_zip: Path | str | BinaryIO, data: date) -> pd.DataFrame:
    """Os contratos DI1 do SPRD: ticker, vencimento (primeiro dia útil do mês), DU desde `data` e a taxa efetiva
    (AdjstdQtTax / 100). Todos os vencimentos, sem o corte de um ano do leitor da `di_curve`.

    `sprd_zip`: o caminho do zip ou o zip em memória (o app baixa o arquivo pelo SDK).
    """
    from zipfile import ZipFile

    from lxml import etree

    linhas = []
    with ZipFile(sprd_zip) as arquivo:
        membros = [m for m in arquivo.infolist() if m.filename.lower().endswith(".xml")]
        if not membros:
            raise ValueError(f"{_nome_do_arquivo(sprd_zip)} sem XML")
        with arquivo.open(max(membros, key=lambda m: m.date_time)) as f:
            for _, el in etree.iterparse(f, events=("end",), tag="{*}PricRpt", huge_tree=True):
                ticker = el.findtext("{*}SctyId/{*}TckrSymb", default="").strip()
                if _TICKER_DI1.match(ticker):
                    taxa = None
                    for filho in el.iter():
                        if etree.QName(filho).localname == "AdjstdQtTax":
                            taxa = (filho.text or "").strip()
                    linhas.append({"ticker": ticker, "taxa": taxa})
                el.clear()
                while el.getprevious() is not None:
                    del el.getparent()[0]
    di = pd.DataFrame(linhas, columns=["ticker", "taxa"]).drop_duplicates("ticker")
    di["taxa"] = pd.to_numeric(di["taxa"], errors="coerce") / 100.0
    di = di.dropna(subset=["taxa"])

    def vencimento(ticker: str) -> date:
        m = _TICKER_DI1.match(ticker)
        return primeira_sessao_do_mes(2000 + int(m.group(2)), _MESES[m.group(1)])

    di["vencimento"] = di["ticker"].map(vencimento)
    di = di[di["vencimento"] > data].copy()
    di["du"] = [dias_uteis_b3(data, v) for v in di["vencimento"]]
    di = di[di["du"] > 0].sort_values("du").reset_index(drop=True)
    return di[["ticker", "vencimento", "du", "taxa"]]


def curva_di_longa(sprd_zip: Path | str | BinaryIO, data: date) -> CurvaDI:
    """A curva DI pré inteira do SPRD (flat forward em log-DF, como a do 01), com os DU do calendário estendido."""
    from ibov_barrier.di_curve.curve import DiscountCurve

    di = di1_do_sprd(sprd_zip, data)
    if len(di) < 2:
        raise ValueError(f"{_nome_do_arquivo(sprd_zip)}: menos de 2 contratos DI1 com taxa")
    return CurvaDI(DiscountCurve.from_di1(di["du"].to_numpy(dtype=float), di["taxa"].to_numpy(dtype=float)))


def sprd_mais_recente(pasta_dados: Path | str, ate: date, *, dias: int = 10) -> tuple[date, Path]:
    """O SPRD mais recente em `pasta_dados/<AAAA-MM-DD>/SPRD<aammdd>.zip` com data até `ate` (o do notebook 00)."""
    from ibov_barrier.markets.fx_inputs import latest_sprd

    return latest_sprd(Path(pasta_dados), ate, lookback_days=dias)


def conferir_curva_di(curva: CurvaDI, objetos_ibov: dict) -> dict:
    """A curva longa nos vértices da curva do RESULTS do 01 (mesma data): a maior diferença de r contínua.

    Nos vértices de até um ano as duas saem dos mesmos contratos DI1, com o mesmo calendário, e devem ser iguais.
    """
    curve = objetos_ibov["curve"].dropna(subset=["tenor_bd", "r_cont"]).sort_values("tenor_bd")
    du = curve["tenor_bd"].to_numpy(dtype=float)
    r01 = curve["r_cont"].to_numpy(dtype=float)
    longa = np.array([curva.taxa_em(d / DU_ANO) for d in du])
    i = int(np.argmax(np.abs(longa - r01)))
    return {"vertices_01": len(du), "ultimo_du_01": int(du[-1]), "ultimo_du_longa": int(max(curva.vertices)),
            "max_diferenca": float(longa[i] - r01[i]), "du_max_diferenca": int(du[i])}


# ---------------------------------------------------------------------------- forward, r e q do SPX

@dataclass(frozen=True)
class TermoSPX:
    """Forward, r USD e q do SPX em função do T (ACT/365), a partir dos vencimentos do notebook 07."""

    spot: float
    t: np.ndarray
    r: np.ndarray
    log_forward: np.ndarray   # ln(F/S) em cada vencimento

    @classmethod
    def da_rodada(cls, forwards: pd.DataFrame, spot: float) -> "TermoSPX":
        f = forwards.dropna(subset=["T", "forward", "r"])
        f = f[(f["T"] > 0) & (f["forward"] > 0)].sort_values("T").drop_duplicates("T")
        if f.empty:
            raise ValueError("RESULTS do SPX sem forwards")
        return cls(spot=float(spot), t=f["T"].to_numpy(dtype=float), r=f["r"].to_numpy(dtype=float),
                   log_forward=np.log(f["forward"].to_numpy(dtype=float) / float(spot)))

    def deriva(self, t: float) -> float:
        """ln(F/S) no T: linear entre os vencimentos; fora deles, a taxa ln(F/S)/T da ponta."""
        t = float(t)
        if t <= self.t[0]:
            return float(self.log_forward[0] * t / self.t[0])
        if t >= self.t[-1]:
            return float(self.log_forward[-1] * t / self.t[-1])
        return float(np.interp(t, self.t, self.log_forward))

    def forward(self, t: float) -> float:
        return self.spot * math.exp(self.deriva(t))

    def taxa(self, t: float) -> float:
        """r USD contínua: linear em T entre os vencimentos, plana fora deles."""
        return float(np.interp(float(t), self.t, self.r))

    def dividendos(self, t: float) -> float:
        t = float(t)
        taxa_deriva = self.log_forward[0] / self.t[0] if t <= 0 else self.deriva(t) / t
        return self.taxa(t) - float(taxa_deriva)


# ------------------------------------------------------------------------------- no prazo do COE (DU)

@dataclass(frozen=True)
class CurvaNoPrazoDU:
    """Taxa contínua da base do SPX (T, ACT/365) lida no prazo do COE (τ, DU/252): r'(τ) = r(T)·T/τ, com T a
    conversão de τ. O fator de desconto fica e^(−r(T)·T). `deslocar(bp)` soma bp à taxa na base T (DV01 em USD)."""

    taxa_t: Callable[[float], float]
    conversao: Callable[[float], float]
    choque: float = 0.0

    def _total(self, prazo: float) -> float:
        t = float(self.conversao(prazo))
        return (float(self.taxa_t(t)) + self.choque) * t

    def taxa_em(self, prazo: float) -> float:
        prazo = float(prazo)
        if prazo <= 0:
            return float(self.taxa_t(0.0)) + self.choque
        return self._total(prazo) / prazo

    def fator_desconto(self, prazo: float) -> float:
        return 1.0 if prazo <= 0 else math.exp(-self._total(prazo))

    def deslocar(self, bp: float) -> "CurvaNoPrazoDU":
        return replace(self, choque=self.choque + bp * 1e-4)


@dataclass(frozen=True)
class DividendosNoPrazoDU:
    """q da base do SPX lido no prazo do COE: q'(τ) = q(T)·T/τ."""

    q_t: Callable[[float], float]
    conversao: Callable[[float], float]

    def __call__(self, prazo: float) -> float:
        prazo = float(prazo)
        t = float(self.conversao(prazo))
        if prazo <= 0 or t <= 0:
            return float(self.q_t(max(t, 0.0)))
        return float(self.q_t(t)) * t / prazo


@dataclass(frozen=True)
class VolNoPrazoDU:
    """Vol por ano corrido lida no prazo do COE: σ·√(T/τ), a mesma variância total (a vol do câmbio)."""

    vol_anual: float
    conversao: Callable[[float], float]

    def __call__(self, prazo: float) -> float:
        prazo = float(prazo)
        if prazo <= 0:
            return float(self.vol_anual)
        return float(self.vol_anual) * math.sqrt(max(float(self.conversao(prazo)), 0.0) / prazo)


# ------------------------------------------------------------------------------------ insumos do 09

@dataclass(frozen=True)
class InsumosQuanto:
    """Câmbio, vol do câmbio e correlação SPX x câmbio de um `RESULTS_quanto_*` do notebook 09."""

    arquivo: PurePath
    sha256: str
    data_mercado: date
    cambio: float          # BRL por USD (PTAX)
    vol_cambio: float      # por ano
    correlacao: float      # entre os log-retornos do SPX e do câmbio
    janela: str
    fonte_cambio: str | None = None

    def proveniencia(self) -> dict:
        return {"quanto_file": self.arquivo.name, "quanto_sha256": self.sha256,
                "quanto_market_date": self.data_mercado.isoformat(), "cambio": self.cambio,
                "vol_cambio": self.vol_cambio, "correlacao": self.correlacao, "janela": self.janela,
                "fonte_cambio": self.fonte_cambio}


_RESULTS_QUANTO = re.compile(r"^RESULTS_quanto_(\d{8})_(\d{6})\.csv$")


def insumos_quanto(pasta: Pasta | Path | str, data_mercado: date, *, arquivo: str | None = None) -> InsumosQuanto:
    """O `RESULTS_quanto_*` mais recente da `pasta` com a data de mercado `data_mercado` (ou o `arquivo` dado).

    `pasta`: caminho local ou um objeto `Pasta` (o Workspace lido pelo SDK, no app).
    """
    from ibov_barrier.results_bundle import read_bundle

    fonte = como_pasta(pasta)
    if arquivo:
        candidatos = [arquivo]
    else:
        datados = [(m.group(1) + m.group(2), nome) for nome in fonte.nomes() if (m := _RESULTS_QUANTO.match(nome))]
        candidatos = [nome for _, nome in sorted(datados, reverse=True)]
    vistos = []
    for nome in candidatos:
        try:
            dados = fonte.ler(nome)
        except FileNotFoundError:
            raise RuntimeError(f"RESULTS do Quanto não encontrado: {fonte.caminho(nome)}") from None
        meta = read_bundle(BytesIO(dados))["metadata"]
        data = str(meta.get("market_date"))[:10]
        if data != data_mercado.isoformat():
            vistos.append(f"{nome} ({data})")
            if arquivo:
                raise RuntimeError(f"{nome} é de {data}, e o SPX é de {data_mercado}")
            continue
        valores = {chave: meta.get(chave) for chave in ("X0", "vol_fx", "rho")}
        if any(v is None or not np.isfinite(float(v)) for v in valores.values()):
            raise RuntimeError(f"{nome} sem câmbio, vol do câmbio ou correlação: {valores}")
        return InsumosQuanto(arquivo=fonte.caminho(nome), sha256=hashlib.sha256(dados).hexdigest(),
                             data_mercado=data_mercado, cambio=float(meta["X0"]), vol_cambio=float(meta["vol_fx"]),
                             correlacao=float(meta["rho"]), janela=str(meta.get("janela_rho", "")),
                             fonte_cambio=meta.get("ptax_source"))
    raise RuntimeError(f"Nenhum RESULTS_quanto_*.csv de {data_mercado} em {fonte.caminho('')} (rode o notebook 09). "
                       f"Vistos: {', '.join(vistos[:5]) or 'nenhum'}")


# --------------------------------------------------------------------------------------------- estado

def _datas(serie: pd.Series) -> list[date]:
    return [pd.Timestamp(x).date() for x in serie]


def estado_spx_brl(rodada: Rodada | dict, quanto: InsumosQuanto, curva_brl: CurvaDI, *, data_b3: date,
                   spread_emissor_bp: float = 0.0, min_pontos: int = MIN_PONTOS_VENCIMENTO, ativo: str = ATIVO_SPX,
                   par: str = PAR_QUANTO) -> EstadoMercado:
    """`EstadoMercado` do S&P 500 em reais: o SPX (em USD) com a superfície do 07, a curva DI em BRL, a curva de r
    USD do 07 e o câmbio do 09, tudo no prazo do COE (DU/252 desde `data_b3`)."""
    objetos = rodada.objetos if isinstance(rodada, Rodada) else rodada
    for nome in ("metadata", "forwards", "options"):
        if nome not in objetos:
            raise ValueError(f"RESULTS do SPX sem o objeto {nome!r}")
    meta = objetos["metadata"]
    spot = float(meta["spot"])
    data_spx = date.fromisoformat(str(meta["market_date"])[:10])
    if data_spx > data_b3:
        raise ValueError(f"a data do SPX ({data_spx}) é posterior à da B3 ({data_b3})")
    if quanto.data_mercado != data_spx:
        raise ValueError(f"o Quanto é de {quanto.data_mercado}, e o SPX de {data_spx}")

    termo = TermoSPX.da_rodada(objetos["forwards"], spot)
    conversao = tempo_act365_b3(data_b3, calendario=calendario_b3_longo(), origem=data_spx)
    curva_usd = CurvaNoPrazoDU(termo.taxa, conversao)
    dividendos = DividendosNoPrazoDU(termo.dividendos, conversao)

    opcoes = objetos["options"].dropna(subset=["log_moneyness", "T", "implied_vol", "expiration"])
    opcoes = opcoes[(opcoes["T"] > 0) & (opcoes["implied_vol"] > 0)]
    vencimentos = _datas(opcoes["expiration"])
    du_por_data = {d: (dias_uteis_b3(data_b3, d) if d > data_b3 else 0) for d in set(vencimentos)}
    tipos = opcoes["option_type"].to_numpy() if "option_type" in opcoes.columns else None
    superficie = SuperficieVol(spot=spot, curva=curva_usd, dividendos=dividendos,
                               pontos=opcoes[["log_moneyness", "T"]].to_numpy(dtype=float),
                               vols=opcoes["implied_vol"].to_numpy(dtype=float),
                               du=np.array([du_por_data[d] for d in vencimentos], dtype=float),
                               prazo_superficie=conversao, min_pontos=min_pontos, tipos=tipos,
                               forward_superficie=termo.forward)
    return EstadoMercado(
        ativos={ativo: MercadoAtivo(spot=spot, vol=superficie, dividendos=dividendos, moeda="USD")},
        curvas={"BRL": curva_brl, "USD": curva_usd},
        cambios={par: MercadoCambio(spot=quanto.cambio, vol=VolNoPrazoDU(quanto.vol_cambio, conversao),
                                    base="USD", cotacao="BRL")},
        correlacoes={(ativo, par): quanto.correlacao},
        spread_emissor_bp=spread_emissor_bp, data=data_b3)


def data_do_spx(rodada: Rodada | dict) -> date:
    objetos = rodada.objetos if isinstance(rodada, Rodada) else rodada
    return date.fromisoformat(str(objetos["metadata"]["market_date"])[:10])
