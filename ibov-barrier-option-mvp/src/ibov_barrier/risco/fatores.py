"""Fatores de risco, a covariância EWMA e os choques de evento (B2 do plano de COE).

**Ibovespa.** Os fatores saem do próprio histórico (`tabelas.ler_historico` → `diario`): uma rodada aprovada por
pregão.

| Fator | Série | Variação diária |
| :--- | :--- | :--- |
| `spot` | spot do Ibovespa do RESULTS | log-retorno |
| `vol` | vol ATM (no forward) no prazo `prazo_vol_du`, pela mesma regra da vol do COE | em pontos de vol (decimal) |
| `taxa` | taxa DI pré efetiva no prazo `prazo_taxa_du`, pela curva do RESULTS | em bp |

**S&P 500 em reais** (segunda parte):

| Fator | Série | Variação diária |
| :--- | :--- | :--- |
| `spot` | fechamentos do S&P 500 (`spx_fechamentos.parquet` do notebook 09) | log-retorno |
| `cambio` | PTAX venda (`ptax.parquet` do notebook 09) | log-retorno |
| `vol` | vol ATM do S&P 500 a 63 DU (`vol_atm_no_prazo`: painel do notebook 08 e histórico do 07) | decimal |
| `taxa` | a mesma taxa DI do Ibovespa | em bp |

As séries se juntam nas datas que todas têm. O fechamento do S&P 500 (17h ou 18h de Brasília) e a PTAX (13h) não são
simultâneos: a correlação diária entre eles sai menor, em módulo, que a semanal (a do notebook 09).

**Fatores de premissa.** Um fator sem histórico entra na covariância por `com_premissa`, com desvio diário e
correlação com um fator que tem histórico: y = β·x + ε, β = ρ·σ_y/σ_x. É o caso do spread do emissor (sem série de
mercado) e da vol de um ativo enquanto o histórico for curto.

**Vol a strike fixo.** A superfície do motor é "sticky strike": o choque de spot não move a vol nos strikes do
produto, e só o fator vol a desloca. A variação da vol ATM mistura duas coisas:

    ATM_t − ATM_{t−1} = [σ_t(F_{t−1}) − σ_{t−1}(F_{t−1})] + [σ_t(F_t) − σ_t(F_{t−1})],

a mudança da vol num strike fixo e o rolamento do skew (o ATM anda pela curva do sorriso junto com o spot), que é
≈ s_t·ln(F_t/F_{t−1}), com s_t = ∂σ/∂ln K no ATM. Aplicar a variação ATM inteira como deslocamento paralelo conta o
rolamento duas vezes: com skew negativo, a vol "sobe" além do que subiu nos strikes do produto quando o spot cai, e
a correlação spot x vol sai mais negativa do que a do produto. Quando a série tem a coluna `inclinacao` (s_t),
`variacoes` usa a primeira parte: Δvol = ΔATM − s·Δln S.

Por padrão, s é a mediana da série (skew constante). Na pasta real (02/12), a inclinação diária do Ibovespa a 63 DU
foi de −1,52 a +0,87 (mediana −0,13): a superfície é rala nesse prazo e o ±2% cai entre poucos strikes. Num dia de
choque, o termo linear s_t·Δln S ainda amplifica o erro: em 26/11 (+5,9%), s_t = −1,52 deu um rolamento de 9 pontos.
No S&P 500, a inclinação ficou entre −0,62 e −0,71 em 5 pregões, e a mediana e a diária quase coincidem.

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

Choques de vol e de curva por prazo (ou PCA) ficam para a terceira parte.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ibov_barrier.risco.tabelas import Historico

DU_ANO = 252
H_INCLINACAO = 0.02  # ±2% em ln K em volta do forward para a inclinação do sorriso no ATM
FATORES = ("spot", "vol", "taxa")
# Como cada fator varia: log-retorno, diferença do nível (decimal) ou diferença em bp de uma taxa em decimal.
TIPOS = {"spot": "log", "cambio": "log", "vol": "nivel", "taxa": "bp", "spread": "bp"}
LAMBDA_EWMA = 0.94


def _fatores_de(colunas, fatores=None) -> tuple[str, ...]:
    """Os fatores pedidos, ou as colunas que são fatores conhecidos, na ordem das colunas."""
    if fatores is None:
        return tuple(c for c in colunas if c in TIPOS)
    fatores = tuple(fatores)
    desconhecidos = [f for f in fatores if f not in TIPOS]
    if desconhecidos:
        raise ValueError(f"fatores desconhecidos: {desconhecidos} (conhecidos: {list(TIPOS)})")
    return fatores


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


def _inclinacao(superficie, prazo: float) -> float:
    """∂σ/∂ln K no forward, por diferença central de ±`H_INCLINACAO`, pela regra da vol do COE."""
    f = superficie.forward(prazo)
    cima = superficie.cotada(f * math.exp(H_INCLINACAO), prazo)[0]
    baixo = superficie.cotada(f * math.exp(-H_INCLINACAO), prazo)[0]
    return (cima - baixo) / (2.0 * H_INCLINACAO)


def formas_diarias(historico: Historico, *, janela: int | None = None) -> pd.DataFrame:
    """Uma linha por pregão do Ibovespa (a rodada aprovada mais nova), em ordem de data: a forma do sorriso ajustada
    no dia (`b`, `c`, com `pontos`, `fora`, `rms` e `vencimentos` do ajuste; `produtos.sorriso`) e a forma mediana
    dos últimos `janela` pregões com ajuste, o dia incluído (`forma_b`, `forma_c`): a da superfície ajustada.

    Um pregão sem ajuste fica com `b` e `c` vazios, a mediana dos anteriores e o motivo em `motivo`. É o caso de um
    pregão cujo mercado não se remonta (`estados_diarios`): a vol implícita dele saiu de uma curva com problema.
    """
    from ibov_barrier.produtos.rodada import estado_ibov
    from ibov_barrier.produtos.sorriso import JANELA_FORMA, ajustar_sorriso, forma_mediana
    from ibov_barrier.risco.tabelas import diario

    janela = JANELA_FORMA if janela is None else int(janela)
    if janela < 1:
        raise ValueError("a janela da forma deve ter pelo menos 1 pregão")
    dia = diario(historico, "ibov")
    linhas, formas = [], []
    for run_id, data in zip(dia.execucoes["run_id"], dia.execucoes["market_date"]):
        linha = {"market_date": pd.Timestamp(data), "run_id": run_id, "b": np.nan, "c": np.nan, "pontos": 0,
                 "fora": 0, "rms": np.nan, "vencimentos": 0, "motivo": ""}
        try:
            objetos = objetos_da_execucao(dia, run_id)
            estado_ibov(objetos)
            ajuste = ajustar_sorriso(objetos["surface_data"])
        except ValueError as exc:
            linha["motivo"] = str(exc)
        else:
            formas.append(ajuste.forma)
            linha.update(b=ajuste.forma.b, c=ajuste.forma.c, pontos=ajuste.total_pontos, fora=ajuste.fora,
                         rms=ajuste.rms, vencimentos=sum(1 for n in ajuste.pontos.values() if n))
        mediana = forma_mediana(formas[-janela:]) if formas else None
        linha["forma_b"] = mediana.b if mediana else np.nan
        linha["forma_c"] = mediana.c if mediana else np.nan
        linhas.append(linha)
    return pd.DataFrame(linhas, columns=["market_date", "run_id", "b", "c", "pontos", "fora", "rms", "vencimentos",
                                         "forma_b", "forma_c", "motivo"])


def estados_diarios(historico: Historico, *, spread_emissor_bp: float = 0.0, superficie: str = "rodada",
                    janela_forma: int | None = None) -> tuple[list, list]:
    """O mercado do Ibovespa de cada pregão (a rodada aprovada mais nova), remontado por `estado_ibov`.

    Devolve `(estados, descartadas)`: `estados` é uma lista de `(market_date, run_id, EstadoMercado)` em ordem de
    data; um pregão cujo mercado não se remonta (a curva das rodadas de 21 a 24/09/2026, na transição do schema, tem
    menos de 2 vértices válidos) vai para `descartadas`, com o motivo.

    `superficie`: "rodada" (os pontos do dia, como o 01 gravou) ou "ajustada" (o ajuste conjunto do sorriso, com a
    forma mediana de `janela_forma` pregões, de `formas_diarias`; sem olhar o futuro).
    """
    from ibov_barrier.produtos.rodada import estado_ibov
    from ibov_barrier.produtos.sorriso import FormaSorriso
    from ibov_barrier.risco.tabelas import diario

    if superficie not in ("rodada", "ajustada"):
        raise ValueError(f"superficie deve ser 'rodada' ou 'ajustada', não {superficie!r}")
    dia = diario(historico, "ibov")
    formas = {}
    if superficie == "ajustada":
        tabela = formas_diarias(dia, janela=janela_forma)
        formas = {r: None if np.isnan(b) else FormaSorriso(float(b), float(c))
                  for r, b, c in zip(tabela["run_id"], tabela["forma_b"], tabela["forma_c"])}
    estados, descartadas = [], []
    for run_id, data in zip(dia.execucoes["run_id"], dia.execucoes["market_date"]):
        try:
            if superficie == "ajustada" and formas[run_id] is None:
                raise ValueError("sem forma do sorriso: nenhum pregão até este tem ajuste")
            estado = estado_ibov(objetos_da_execucao(dia, run_id), spread_emissor_bp=spread_emissor_bp,
                                 forma_sorriso=formas.get(run_id))
        except ValueError as exc:  # dado da rodada (curva ou superfície) que não monta um mercado
            descartadas.append({"market_date": pd.Timestamp(data), "run_id": run_id, "motivo": str(exc)})
            continue
        estados.append((pd.Timestamp(data), run_id, estado))
    return estados, descartadas


def series_diarias(historico: Historico, *, prazo_vol_du: int = 63, prazo_taxa_du: int = 126) -> pd.DataFrame:
    """Uma linha por pregão (a rodada aprovada mais nova): spot, vol ATM, a inclinação do sorriso no ATM
    (`inclinacao`, para a vol a strike fixo) e a taxa DI pré efetiva nos prazos pedidos.

    `historico` pode ser o completo ou já o `diario(h, "ibov")`.

    Um pregão cujo mercado não se remonta sai da série e fica em `attrs["descartadas"]`, com o motivo
    (`estados_diarios`): nas variações, vira buraco.
    """
    estados, descartadas = estados_diarios(historico)
    linhas = []
    for data, run_id, estado in estados:
        mercado = estado.ativo("IBOV")
        prazo_vol = prazo_vol_du / DU_ANO
        superficie = mercado.vol
        if callable(superficie):
            vol = superficie.cotada(superficie.forward(prazo_vol), prazo_vol)[0]
            inclinacao = _inclinacao(superficie, prazo_vol)
        else:
            vol, inclinacao = superficie, 0.0
        taxa = float(np.expm1(estado.curva("BRL").taxa_em(prazo_taxa_du / DU_ANO)))
        linhas.append({"market_date": data, "run_id": run_id, "spot": float(mercado.spot),
                       "vol": float(vol), "inclinacao": float(inclinacao), "taxa": taxa})
    colunas = ["market_date", "run_id", "spot", "vol", "inclinacao", "taxa"]
    serie = pd.DataFrame(linhas, columns=colunas).set_index("market_date")
    serie.attrs.update(prazo_vol_du=int(prazo_vol_du), prazo_taxa_du=int(prazo_taxa_du), descartadas=descartadas)
    return serie


def variacoes(series: pd.DataFrame, *, dias_uteis=None, fatores=None, inclinacao: str | None = "mediana"
              ) -> pd.DataFrame:
    """Variações diárias equivalentes entre pregões seguidos do histórico: log-retorno do spot e do câmbio, variação
    da vol (em decimal) e da taxa (em bp), divididas por √n quando os pregões distam n dias úteis da B3.

    `fatores`: as colunas a variar (padrão: as colunas de `series` que estão em `TIPOS`).
    `dias_uteis(inicio, fim)`: DU em (inicio, fim]; padrão, o calendário da B3 (`dias_uteis_b3`).

    Com as colunas `inclinacao` e `spot`, a vol varia a strike fixo: ΔATM − s·Δln S (ver o início do módulo).
    `inclinacao`: "mediana" (padrão; s constante, a mediana da coluna, que pode ter buracos), "diaria" (s de cada
    pregão; a coluna não pode ter buracos) ou None (a vol fica ATM). `attrs["vol"]` diz qual ("strike fixo" ou
    "ATM"), e `attrs["inclinacao"]`, o s usado (número na mediana, "diária" ou None).

    Uma data de mercado que não é pregão da B3 (feriado, fim de semana) é dado errado: sai da série antes das
    variações e fica listada em `attrs["fora_do_calendario"]`.
    """
    from datetime import timedelta

    if dias_uteis is None:
        from ibov_barrier.produtos.rodada_spx import dias_uteis_b3 as dias_uteis
    fatores = _fatores_de(series.columns, fatores)
    s = series.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    pregao = [dias_uteis(d.date() - timedelta(days=1), d.date()) == 1 for d in s.index]
    fora = [d.date() for d, ok in zip(s.index, pregao) if not ok]
    s = s[pregao]
    if len(s) < 2:
        vazia = pd.DataFrame(columns=["du", *fatores])
        vazia.attrs["fora_do_calendario"] = fora
        return vazia
    datas = [d.date() for d in s.index]
    du = np.array([dias_uteis(a, b) for a, b in zip(datas[:-1], datas[1:])], dtype=float)
    escala = 1.0 / np.sqrt(du)
    colunas = {"du": du.astype(int)}
    for f in fatores:
        x = s[f].to_numpy(dtype=float)
        tipo = TIPOS[f]
        colunas[f] = (np.diff(np.log(x)) if tipo == "log" else np.diff(x) * (1e4 if tipo == "bp" else 1.0)) * escala
    if inclinacao not in ("mediana", "diaria", None):
        raise ValueError("inclinacao deve ser 'mediana', 'diaria' ou None")
    strike_fixo = inclinacao is not None and "vol" in fatores and "inclinacao" in s.columns and "spot" in s.columns
    usada = None
    if strike_fixo:
        diaria = s["inclinacao"].to_numpy(dtype=float)
        if inclinacao == "diaria":
            if not np.isfinite(diaria).all():
                raise ValueError("a inclinação diária tem buracos: use a mediana ou preencha a coluna")
            s_usada, usada = diaria[1:], "diária"
        else:
            validas = diaria[np.isfinite(diaria)]
            if not len(validas):
                raise ValueError("a coluna inclinacao não tem nenhum valor")
            usada = float(np.median(validas))
            s_usada = usada
        rolamento = s_usada * np.diff(np.log(s["spot"].to_numpy(dtype=float)))
        colunas["vol"] = colunas["vol"] - rolamento * escala
    saida = pd.DataFrame(colunas, index=s.index[1:])
    saida.attrs["fora_do_calendario"] = fora
    saida.attrs["vol"] = "strike fixo" if strike_fixo else "ATM"
    saida.attrs["inclinacao"] = usada
    return saida


# ------------------------------------------------------------------------------- S&P 500 e câmbio

def _tabela(fonte) -> pd.DataFrame:
    return fonte.copy() if isinstance(fonte, pd.DataFrame) else pd.read_parquet(fonte)


def _serie_por_data(df: pd.DataFrame, coluna: str, nome: str) -> pd.Series:
    if not {"data", coluna} <= set(df.columns):
        raise ValueError(f"a tabela {nome} precisa das colunas 'data' e {coluna!r}")
    s = pd.Series(pd.to_numeric(df[coluna], errors="coerce").to_numpy(dtype=float),
                  index=pd.DatetimeIndex(pd.to_datetime(df["data"])).normalize())
    s = s[~s.index.duplicated(keep="last")]
    return s[np.isfinite(s) & (s > 0)]


def fechamentos_spx_cambio(spx, ptax) -> pd.DataFrame:
    """Os fechamentos do S&P 500 e a PTAX venda do notebook 09, nas datas que os dois têm.

    `spx`: `spx_fechamentos.parquet` (colunas `data`, `spx`) ou o DataFrame; `ptax`: `ptax.parquet` (`data`,
    `ptax`). Saída: colunas `spot` e `cambio`, índice `market_date`. Feriado nos EUA (sem fechamento do S&P 500) ou no
    Brasil (sem PTAX) fica de fora; nas variações, vira buraco.
    """
    s = _serie_por_data(_tabela(spx), "spx", "spx_fechamentos")
    x = _serie_por_data(_tabela(ptax), "ptax", "ptax")
    saida = pd.concat({"spot": s, "cambio": x}, axis=1, join="inner").sort_index()
    saida.index.name = "market_date"
    return saida


def vol_atm_no_prazo(superficie: pd.DataFrame, prazo_du: int = 63) -> pd.Series:
    """Vol ATM por pregão num prazo fixo (`prazo_du`/252 anos), a partir das vols por vencimento.

    `superficie`: colunas `market_date`, `T` (anos) e `vol`, e `k` (log-moneyness). Com `k`, cada vencimento fica com
    o ponto mais perto do dinheiro (a superfície do 07 no histórico, `Historico.superficie` do "spx"). Sem `k`, cada
    linha já é a vol ATM de um vencimento (o painel do notebook 08, com `vol ATM novo` renomeada para `vol`).

    No prazo, a variância total σ²T é linear em T entre os vencimentos vizinhos; antes do primeiro e depois do último,
    a vol fica plana.
    """
    s = superficie.dropna(subset=["market_date", "T", "vol"])
    s = s[(s["T"].astype(float) > 0) & (s["vol"].astype(float) > 0)]
    if "k" in s.columns:
        s = s.dropna(subset=["k"])
        s = (s.assign(_distancia=s["k"].astype(float).abs()).sort_values("_distancia")
             .groupby(["market_date", "T"], as_index=False).first())
    alvo = prazo_du / DU_ANO
    vols = {}
    for data, g in s.groupby("market_date"):
        g = g.sort_values("T")
        t = g["T"].to_numpy(dtype=float)
        v = g["vol"].to_numpy(dtype=float)
        if alvo <= t[0]:
            vols[pd.Timestamp(data)] = float(v[0])
        elif alvo >= t[-1]:
            vols[pd.Timestamp(data)] = float(v[-1])
        else:
            vols[pd.Timestamp(data)] = math.sqrt(float(np.interp(alvo, t, v * v * t)) / alvo)
    serie = pd.Series(vols, name="vol", dtype=float).sort_index()
    serie.index.name = "market_date"
    serie.attrs["prazo_du"] = int(prazo_du)
    return serie


def inclinacao_no_prazo(superficie: pd.DataFrame, prazo_du: int = 63, *, faixa: float = H_INCLINACAO) -> pd.Series:
    """∂σ/∂ln K no ATM por pregão, num prazo fixo: em cada vencimento, a reta de mínimos quadrados da vol contra
    k = ln(K/F) nos pontos com |k| ≤ `faixa`; no prazo, linear em T entre os vencimentos vizinhos (plana fora deles).

    `superficie`: colunas `market_date`, `T`, `k` e `vol` (a superfície do 07 no histórico). Um vencimento com menos
    de 2 valores de k na faixa não entra. Serve à vol a strike fixo do S&P 500 (`variacoes` com `inclinacao`).
    """
    s = superficie.dropna(subset=["market_date", "T", "k", "vol"])
    s = s[(s["T"].astype(float) > 0) & (s["vol"].astype(float) > 0) & (s["k"].astype(float).abs() <= faixa)]
    alvo = prazo_du / DU_ANO
    saida = {}
    for data, g in s.groupby("market_date"):
        ts, inclinacoes = [], []
        for t, fatia in g.groupby("T"):
            k = fatia["k"].to_numpy(dtype=float)
            if len(np.unique(k)) >= 2:
                ts.append(float(t))
                inclinacoes.append(float(np.polyfit(k, fatia["vol"].to_numpy(dtype=float), 1)[0]))
        if ts:
            saida[pd.Timestamp(data)] = float(np.interp(alvo, ts, inclinacoes))
    serie = pd.Series(saida, name="inclinacao", dtype=float).sort_index()
    serie.index.name = "market_date"
    return serie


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
    premissas: tuple = ()             # (fator, desvio diário, correlação, com qual fator) dos fatores sem histórico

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


def eventos(variacoes_diarias: pd.DataFrame, *, k: float = 5.0, fatores=None) -> pd.DataFrame:
    """Os dias em que algum fator passou de k desvios robustos: as variações, quantos desvios e quais fatores."""
    fatores = _fatores_de(variacoes_diarias.columns, fatores)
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


def covariancia_ewma(variacoes_diarias: pd.DataFrame, *, fatores=None, lam: float = LAMBDA_EWMA,
                     inicio: int = 10, aparar: float | None = None) -> CovarianciaEWMA:
    """Σ_t = λ·Σ_{t-1} + (1 − λ)·x_t·x_tᵀ (média zero), a partir da covariância amostral (média zero) das primeiras
    `inicio` variações.

    `fatores`: padrão, as colunas de `variacoes_diarias` que estão em `TIPOS`.
    `aparar=k`: antes, corta cada variação em ±k desvios robustos do seu fator (o risco "de tempos normais", sem os
    choques de evento); o que foi cortado fica em `aparados`."""
    fatores = _fatores_de(variacoes_diarias.columns, fatores)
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


def com_premissa(covariancia: CovarianciaEWMA, fator: str, *, desvio: float, correlacao: float = 0.0,
                 com: str = "spot") -> CovarianciaEWMA:
    """Acrescenta à covariância um fator sem histórico, com desvio diário `desvio` (nas unidades de `TIPOS`) e
    correlação `correlacao` com o fator `com`.

    y = β·x_com + ε, com β = ρ·desvio/σ_com e ε independente de tudo: var(y) = desvio², a correlação de y com `com` é
    ρ, e com os outros fatores sai pela de `com` (cov(y, x_j) = β·cov(x_com, x_j)). A matriz continua positiva
    definida para |ρ| < 1. É o "beta da vol contra o spot" do plano, e o spread do emissor com ρ = 0.
    """
    if fator not in TIPOS:
        raise ValueError(f"fator desconhecido: {fator!r}")
    if fator in covariancia.fatores:
        raise ValueError(f"o fator {fator!r} já está na covariância")
    if not (np.isfinite(desvio) and desvio > 0) or not -1.0 < correlacao < 1.0:
        raise ValueError("desvio positivo e correlação em (-1, 1)")
    m = covariancia.matriz.to_numpy(dtype=float)
    nomes = list(covariancia.fatores)
    cruz = np.zeros(len(nomes))
    if correlacao != 0.0:
        if com not in nomes:
            raise ValueError(f"o fator {com!r} não está na covariância")
        j = nomes.index(com)
        cruz = correlacao * desvio / math.sqrt(m[j, j]) * m[j, :]
    nova = np.block([[m, cruz[:, None]], [cruz[None, :], np.array([[desvio * desvio]])]])
    nomes.append(fator)
    return replace(covariancia, fatores=tuple(nomes), matriz=pd.DataFrame(nova, index=nomes, columns=nomes),
                   premissas=covariancia.premissas + ((fator, float(desvio), float(correlacao), com),))
