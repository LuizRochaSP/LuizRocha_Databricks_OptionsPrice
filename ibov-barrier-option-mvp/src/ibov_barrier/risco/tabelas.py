"""Leitor do histórico (B0 do plano de COE): as rodadas da pasta de resultados em tabelas pandas.

A pasta de resultados guarda, por rodada:

- **Ibovespa:** `RESULTS_superficieVol_<carimbo>.csv` (notebook 01), `VALIDATION_` (02) e `RISK_` (03);
- **S&P 500:** `RESULTS_spx_superficie_<carimbo>.csv` (07), `VALIDATION_` (11) e `RISK_` (03 com ativo=spx);
- **Quanto:** `RESULTS_quanto_<carimbo>.csv` (09): câmbio, vol do câmbio e correlação do dia.

`ler_historico` lê tudo pelo protocolo `Pasta` (local nos notebooks, pelo SDK no app) e devolve quatro tabelas.
Todas têm as chaves `run_id` (o carimbo AAAAMMDD_HHMMSS do RESULTS), `mercado` ("ibov", "spx" ou "quanto") e
`market_date`:

- `execucoes`: uma linha por RESULTS, com a validação (decisão, contagens, SHA-256 conferido, aprovada ou não e o
  motivo) e o risco do notebook 03 (VaR, ES e gregas), quando existem;
- `superficie`: os pontos da superfície de vol (T, DU ou vencimento, k = ln(K/F), vol, tipo, strike, forward);
- `curva`: r e q por vértice (Ibovespa: a `curve` do 01, em DU; S&P 500: os `forwards` do 07, por vencimento);
- `quanto`: câmbio, vol do câmbio e correlação.

A validação e o risco se ligam ao RESULTS pelo campo `results_file` deles. As regras de aprovação são as do
`ultima_rodada_aprovada` (FAIL = 0, aprovada para risco, decisão aprovada, SHA-256 igual, mesma data de mercado e,
no Ibovespa, o schema 2 do RESULTS). O Quanto não tem validação própria: entra junto com a rodada aprovada do S&P 500
da mesma data, então conta como aprovado.

`diario` escolhe uma rodada por data de mercado: a aprovada mais recente (a esteira das 21h e o job das 08h repetem o
mesmo pregão). É a série que calibra os fatores do B2.

Um arquivo ilegível não derruba a leitura: ele vai para `erros`, com o motivo. Nada é gravado; na fase F, as tabelas
Delta só gravam o que este módulo já monta.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from ibov_barrier.produtos.rodada import SCHEMA_RESULTS_IBOV, Pasta, _motivo_reprovacao, como_pasta

MERCADOS = {"ibov": "superficieVol", "spx": "spx_superficie", "quanto": "quanto"}
_MERCADO_DO_PREFIXO = {prefixo: mercado for mercado, prefixo in MERCADOS.items()}
_ARQUIVO = re.compile(r"^(RESULTS|VALIDATION|RISK)_(superficieVol|spx_superficie|quanto)_(\d{8}_\d{6})\.(csv|json)$")
_EXTENSAO = {"RESULTS": "csv", "VALIDATION": "json", "RISK": "json"}

CHAVES = ["run_id", "mercado", "market_date"]
# Do metadata do RESULTS: o spot e o contrato de referência do 01 (no 07, o mesmo contrato sobre a superfície do SPX).
_METADATA = ("spot", "target_strike", "target_maturity", "target_r", "target_q", "target_iv")
# Do RISK do notebook 03 (asdict de RiskResult).
_RISCO = ("price", "delta", "gamma", "vega_1pct", "theta_1day", "rho_1pct", "dv01", "rate_convexity_1bp", "var",
          "expected_shortfall", "pnl_mean", "pnl_std", "horizon_days", "confidence_level", "scenarios")
COLUNAS_EXECUCOES = (CHAVES + ["executado_em", "results_file", "results_sha256", "schema_results", "validation_file",
                               "decisao", "pass_count", "warn_count", "fail_count", "sha_confere", "aprovada",
                               "motivo", "risk_file"]
                     + [f"risco_{k}" for k in _RISCO] + list(_METADATA) + ["pontos_superficie", "vencimentos"])
COLUNAS_SUPERFICIE = CHAVES + ["T", "du", "vencimento", "k", "vol", "tipo", "strike", "forward", "negocios"]
COLUNAS_CURVA = CHAVES + ["T", "du", "vencimento", "r", "q", "forward"]
COLUNAS_QUANTO = CHAVES + ["cambio", "vol_cambio", "correlacao", "janela", "fonte_ptax"]


@dataclass(frozen=True)
class Historico:
    """As tabelas do histórico e os arquivos que não puderam ser lidos."""

    execucoes: pd.DataFrame
    superficie: pd.DataFrame
    curva: pd.DataFrame
    quanto: pd.DataFrame
    erros: tuple[str, ...] = ()

    def resumo(self) -> pd.DataFrame:
        """Por mercado: execuções, aprovadas, datas de mercado distintas (aprovadas), a primeira e a última."""
        linhas = []
        for mercado, e in self.execucoes.groupby("mercado", sort=True):
            aprovadas = e.loc[e["aprovada"].astype(bool)]
            datas = aprovadas["market_date"].dropna()
            linhas.append({"mercado": mercado, "execucoes": len(e), "aprovadas": len(aprovadas),
                           "datas_de_mercado": datas.nunique(),
                           "primeira": datas.min() if len(datas) else pd.NaT,
                           "ultima": datas.max() if len(datas) else pd.NaT})
        return pd.DataFrame(linhas, columns=["mercado", "execucoes", "aprovadas", "datas_de_mercado", "primeira",
                                             "ultima"])

    def so(self, chaves: set[tuple[str, str]]) -> "Historico":
        """O histórico restrito aos pares (mercado, run_id)."""
        def filtra(df: pd.DataFrame) -> pd.DataFrame:
            if df.empty:
                return df
            dentro = [(m, r) in chaves for m, r in zip(df["mercado"], df["run_id"])]
            return df[dentro].reset_index(drop=True)
        return Historico(filtra(self.execucoes), filtra(self.superficie), filtra(self.curva), filtra(self.quanto),
                         self.erros)


# --------------------------------------------------------------------------------------------- leitura

def _data(valor) -> pd.Timestamp | None:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)) or valor is pd.NaT:
        return None
    return pd.Timestamp(str(valor)[:10])


def _numero(valor):
    if valor is None or isinstance(valor, bool):
        return valor
    try:
        return float(valor)
    except (TypeError, ValueError):
        return None


def _carimbo(run_id: str) -> pd.Timestamp:
    return pd.Timestamp(datetime.strptime(run_id, "%Y%m%d_%H%M%S"))


def _validacao(mercado: str, evidencia, sha: str, data_mercado, schema) -> dict:
    vazio = {"validation_file": None, "decisao": None, "pass_count": None, "warn_count": None, "fail_count": None,
             "sha_confere": None}
    if mercado == "quanto":
        return {**vazio, "aprovada": True, "motivo": None}
    if evidencia is None:
        return {**vazio, "aprovada": False, "motivo": "sem validação"}
    _, nome, v = evidencia
    sha_confere = v.get("results_sha256") == sha
    motivo = _motivo_reprovacao(v)
    if motivo is None and not sha_confere:
        motivo = "SHA-256 divergente: o RESULTS mudou depois da validação"
    if motivo is None and _data(v.get("market_date")) != data_mercado:
        motivo = "data de mercado divergente entre RESULTS e VALIDATION"
    if motivo is None and mercado == "ibov" and schema != SCHEMA_RESULTS_IBOV:
        motivo = f"RESULTS do Ibovespa com schema_version {schema} (esperado {SCHEMA_RESULTS_IBOV})"
    return {"validation_file": nome, "decisao": v.get("decision"), "pass_count": v.get("pass_count"),
            "warn_count": v.get("warn_count"), "fail_count": v.get("fail_count"), "sha_confere": sha_confere,
            "aprovada": motivo is None, "motivo": motivo}


def _risco(evidencia) -> dict:
    metricas = evidencia[2].get("metrics", {}) if evidencia else {}
    return {"risk_file": evidencia[1] if evidencia else None,
            **{f"risco_{k}": _numero(metricas.get(k)) for k in _RISCO}}


def _colunas(df: pd.DataFrame | None, mapa: dict[str, str]) -> pd.DataFrame:
    """As colunas de `mapa` (origem -> destino) que existem em `df`; as que faltam ficam vazias."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(columns=list(mapa.values()))
    saida = pd.DataFrame(index=df.index)
    for origem, destino in mapa.items():
        saida[destino] = df[origem] if origem in df.columns else None
    return saida.reset_index(drop=True)


def _superficie(mercado: str, objetos: dict) -> pd.DataFrame:
    if mercado == "ibov":
        df = _colunas(objetos.get("surface_data"), {"T": "T", "tenor_bd": "du", "maturity": "vencimento",
                                                    "log_moneyness": "k", "implied_vol": "vol",
                                                    "option_type": "tipo", "strike": "strike", "forward": "forward",
                                                    "trades": "negocios"})
    elif mercado == "spx":
        df = _colunas(objetos.get("options"), {"T": "T", "tenor_bd": "du", "expiration": "vencimento",
                                               "log_moneyness": "k", "implied_vol": "vol", "option_type": "tipo",
                                               "strike": "strike", "forward": "forward", "trades": "negocios"})
    else:
        return pd.DataFrame(columns=COLUNAS_SUPERFICIE[len(CHAVES):])
    df["vencimento"] = [_data(v) for v in df["vencimento"]]
    return df


def _curva(mercado: str, objetos: dict) -> pd.DataFrame:
    if mercado == "ibov":
        df = _colunas(objetos.get("curve"), {"T": "T", "tenor_bd": "du", "vencimento": "vencimento", "r_cont": "r",
                                             "q_cont": "q", "forward": "forward"})
    elif mercado == "spx":
        df = _colunas(objetos.get("forwards"), {"T": "T", "du": "du", "vencimento": "vencimento", "r": "r", "q": "q",
                                                "forward": "forward"})
    else:
        return pd.DataFrame(columns=COLUNAS_CURVA[len(CHAVES):])
    df["vencimento"] = [_data(v) for v in df["vencimento"]]
    return df


def _com_chaves(df: pd.DataFrame, run_id: str, mercado: str, data_mercado, colunas: list[str]) -> pd.DataFrame:
    df = df.copy()
    df.insert(0, "market_date", data_mercado)
    df.insert(0, "mercado", mercado)
    df.insert(0, "run_id", run_id)
    return df.reindex(columns=colunas)


def _junta(partes: list[pd.DataFrame], colunas: list[str]) -> pd.DataFrame:
    # Sem as colunas inteiramente vazias de cada parte (o pandas avisa que vai mudar o tipo delas na concatenação);
    # o reindex as devolve vazias no fim.
    partes = [p.dropna(axis=1, how="all") for p in partes if not p.empty]
    if not partes:
        return pd.DataFrame(columns=colunas)
    return pd.concat(partes, ignore_index=True).reindex(columns=colunas)


def ler_historico(pasta: Pasta | Path | str, *, mercados=("ibov", "spx", "quanto"),
                  desde: date | str | None = None) -> Historico:
    """As tabelas do histórico em `pasta`. `desde`: só as datas de mercado a partir dela."""
    from ibov_barrier.results_bundle import read_bundle

    desconhecidos = set(mercados) - set(MERCADOS)
    if desconhecidos:
        raise ValueError(f"mercados desconhecidos: {sorted(desconhecidos)} (use {sorted(MERCADOS)})")
    fonte = como_pasta(pasta)
    desde = None if desde is None else pd.Timestamp(str(desde)[:10])

    results, evidencias, erros = [], {"VALIDATION": {}, "RISK": {}}, []
    for nome in sorted(fonte.nomes()):
        m = _ARQUIVO.match(nome)
        if not m:
            continue
        tipo, prefixo, run_id, extensao = m.groups()
        mercado = _MERCADO_DO_PREFIXO[prefixo]
        if mercado not in mercados or extensao != _EXTENSAO[tipo]:
            continue
        if tipo == "RESULTS":
            results.append((mercado, run_id, nome))
            continue
        try:
            dados = json.loads(fonte.ler(nome).decode("utf-8"))
        except Exception as exc:  # um JSON ilegível não derruba o histórico
            erros.append(f"{nome}: {type(exc).__name__}: {exc}")
            continue
        alvo = str(dados.get("results_file", ""))
        anterior = evidencias[tipo].get(alvo)
        if anterior is None or run_id > anterior[0]:  # revalidação: vale a evidência mais nova
            evidencias[tipo][alvo] = (run_id, nome, dados)

    nomes_results = {nome for _, _, nome in results}
    for tipo, por_results in evidencias.items():
        for alvo, (run_id, nome, _) in sorted(por_results.items()):
            if alvo not in nomes_results and (desde is None or _carimbo(run_id).normalize() >= desde):
                erros.append(f"{nome}: aponta para {alvo or '(sem results_file)'}, que não está na pasta")

    execucoes, superficies, curvas, quantos = [], [], [], []
    for mercado, run_id, nome in results:
        executado_em = _carimbo(run_id)
        if desde is not None and executado_em.normalize() < desde:  # executado antes de `desde`: mercado também
            continue
        try:
            dados = fonte.ler(nome)
            objetos = read_bundle(BytesIO(dados))
            if not isinstance(objetos.get("metadata"), dict):
                raise ValueError("RESULTS sem o objeto metadata")
        except Exception as exc:  # um RESULTS truncado ou ilegível fica de fora, com o motivo
            erros.append(f"{nome}: {type(exc).__name__}: {exc}")
            continue
        meta = objetos.get("metadata") or {}
        validacao = evidencias["VALIDATION"].get(nome)
        data_mercado = _data(meta.get("market_date") or (validacao[2].get("market_date") if validacao else None))
        if desde is not None and (data_mercado is None or data_mercado < desde):
            continue
        sha = hashlib.sha256(dados).hexdigest()
        schema = meta.get("schema_version")
        sup = _superficie(mercado, objetos)
        linha = {"run_id": run_id, "mercado": mercado, "market_date": data_mercado, "executado_em": executado_em,
                 "results_file": nome, "results_sha256": sha, "schema_results": schema,
                 **_validacao(mercado, validacao, sha, data_mercado, schema),
                 **_risco(evidencias["RISK"].get(nome)),
                 **{k: _numero(meta.get(k)) for k in _METADATA},
                 "pontos_superficie": len(sup), "vencimentos": int(sup["T"].nunique()) if len(sup) else 0}
        execucoes.append(linha)
        superficies.append(_com_chaves(sup, run_id, mercado, data_mercado, COLUNAS_SUPERFICIE))
        curvas.append(_com_chaves(_curva(mercado, objetos), run_id, mercado, data_mercado, COLUNAS_CURVA))
        if mercado == "quanto":
            quantos.append({"run_id": run_id, "mercado": mercado, "market_date": data_mercado,
                            "cambio": _numero(meta.get("X0")), "vol_cambio": _numero(meta.get("vol_fx")),
                            "correlacao": _numero(meta.get("rho")), "janela": meta.get("janela_rho"),
                            "fonte_ptax": meta.get("ptax_source")})

    tabela = pd.DataFrame(execucoes, columns=COLUNAS_EXECUCOES)
    if not tabela.empty:
        tabela["aprovada"] = tabela["aprovada"].astype(bool)
        tabela = tabela.sort_values(["mercado", "market_date", "run_id"], na_position="first").reset_index(drop=True)
    return Historico(execucoes=tabela, superficie=_junta(superficies, COLUNAS_SUPERFICIE),
                     curva=_junta(curvas, COLUNAS_CURVA), quanto=pd.DataFrame(quantos, columns=COLUNAS_QUANTO),
                     erros=tuple(erros))


def diario(historico: Historico, mercado: str, *, so_aprovadas: bool = True) -> Historico:
    """Uma rodada por data de mercado: a mais recente (aprovada, por padrão). As quatro tabelas ficam restritas a
    ela."""
    if mercado not in MERCADOS:
        raise ValueError(f"mercado desconhecido: {mercado!r} (use {sorted(MERCADOS)})")
    e = historico.execucoes
    e = e.loc[(e["mercado"] == mercado) & e["market_date"].notna()]
    if so_aprovadas:  # .loc com a máscara em bool: numa tabela vazia, e[série vazia] escolheria colunas
        e = e.loc[e["aprovada"].astype(bool)]
    escolhidas = e.sort_values(["market_date", "run_id"]).groupby("market_date").tail(1)
    restrito = historico.so({(mercado, r) for r in escolhidas["run_id"]})
    return Historico(restrito.execucoes.sort_values("market_date").reset_index(drop=True), restrito.superficie,
                     restrito.curva, restrito.quanto, historico.erros)
