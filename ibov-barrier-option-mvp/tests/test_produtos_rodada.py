"""Testes do leitor da rodada aprovada e do estado de mercado do IBOV (etapa A5 do plano).

- A rodada: a validação aprovada mais recente, com as exigências do notebook 03 (schema, FAIL = 0, decisão,
  SHA-256 do RESULTS, data de mercado igual nos dois arquivos); evidências não aprovadas são puladas, e falhas
  de integridade param.
- O estado: r(T) flat-forward nos vértices da curva DI, q(T) linear em DU, superfície sticky strike.
- A superfície (regra do A6): o fixture imita o 01, com vencimentos em sessões da B3, `tenor_bd` em DU e T em
  ACT/365. A conversão DU -> ACT/365 pelo calendário reproduz o T de cada vencimento; a vol por vencimento (linear
  em k, plana além dos strikes, variância total linear em T) bate com a conta à mão; a vol do pricer tem a
  variância total do ACT/365; a regra do 01 (`regra_01`) continua igual ao `griddata`.
- Cobertura e prazo pela cobertura; vencimentos com poucos pontos ficam fora.
- Regressão do A6: numa superfície com a forma da rodada de 24/11, a regra do 01 deixa a margem não monotônica no
  cap, e a regra nova não.
- De ponta a ponta: o call spread do COE sobre o estado bate com Black-Scholes escrito no teste, com a vol de
  cada strike calculada à mão.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in ("scipy", "exchange_calendars"))

if HAS_DEPS:
    from scipy.interpolate import griddata
    from scipy.stats import norm

    from ibov_barrier.coe import COE, Participacao, resolver
    from ibov_barrier.di_curve.conventions import add_business_days, business_days
    from ibov_barrier.produtos import CurvaPlana, EstadoMercado, MercadoAtivo, gregas
    from ibov_barrier.produtos.rodada import (
        REGRA_ANTES_DO_PRIMEIRO,
        REGRA_DEPOIS_DO_ULTIMO,
        REGRA_FORA_DOS_STRIKES,
        REGRA_INTERPOLADA,
        SuperficieVol,
        call_no_forward,
        conferir_referencia,
        estado_ibov,
        prazo_por_cobertura,
        tempo_act365_b3,
        ultima_rodada_aprovada,
    )
    from ibov_barrier.results_bundle import write_bundle

SPOT = 160_000.0
DATA_MERCADO = date(2025, 11, 24)  # +252 DU fica dentro do calendário publicado da B3 (vai até hoje + 1 ano)
TENORES = np.array([21.0, 63.0, 126.0, 252.0, 504.0])
R_CONT = np.array([0.1420, 0.1400, 0.1370, 0.1330, 0.1300])
Q_CONT = np.array([0.030, 0.025, 0.022, 0.020, 0.019])
DU_SUP = [25, 63, 126, 252]
K_SUP = np.linspace(-0.35, 0.25, 13)


def _r_flat_forward(du: float) -> float:
    """r contínua com r·DU linear entre vértices e o forward do último segmento depois dele (conta à mão)."""
    i = 0 if du <= TENORES[0] else len(TENORES) - 2 if du >= TENORES[-1] else int(np.searchsorted(TENORES, du) - 1)
    a, b = TENORES[i], TENORES[i + 1]
    ra, rb = R_CONT[i] * a, R_CONT[i + 1] * b
    return (ra + (rb - ra) * (du - a) / (b - a)) / du


def _q(du: float) -> float:
    return float(np.interp(du, TENORES, Q_CONT))


def _vol_fixture(k: float, t: float) -> float:
    return 0.21 - 0.20 * k + 0.10 * k * k + 0.01 * t


def _vencimentos() -> list[tuple[int, float]]:
    """(DU, T ACT/365) de cada vencimento do fixture: a sessão de número DU depois da data de mercado, como no 01."""
    saida = []
    for du in DU_SUP:
        d = add_business_days(DATA_MERCADO, du)
        assert business_days(DATA_MERCADO, d) == du
        saida.append((du, (d - DATA_MERCADO).days / 365.0))
    return saida


def _superficie() -> pd.DataFrame:
    """surface_data como o 01 grava: T em ACT/365, tenor_bd em DU, F com r e q no DU e o T ACT/365."""
    linhas = []
    for du, t in _vencimentos():
        f = SPOT * math.exp((_r_flat_forward(du) - _q(du)) * t)
        for k in K_SUP:
            linhas.append({"T": t, "tenor_bd": du, "log_moneyness": k, "strike": f * math.exp(k),
                           "forward": f, "implied_vol": _vol_fixture(k, t)})
    return pd.DataFrame(linhas)


def _vol_01(strike: float, t: float) -> float:
    """A regra do notebook 01 no contrato de referência: griddata linear em (ln(K/F), T) e nearest fora do casco,
    com t usado como DU/252 no r e no q e como T da superfície."""
    sup = _superficie()
    pts, vals = sup[["log_moneyness", "T"]].to_numpy(), sup["implied_vol"].to_numpy()
    k = math.log(strike / (SPOT * math.exp((_r_flat_forward(t * 252) - _q(t * 252)) * t)))
    v = griddata(pts, vals, np.array([[k, t]]), method="linear")[0]
    return float(v if np.isfinite(v) else griddata(pts, vals, np.array([[k, t]]), method="nearest")[0])


def _vol_a_mao(strike: float, prazo: float) -> tuple[float, float]:
    """(vol cotada, T ACT/365) pela regra por vencimento, escrita à mão sobre o fixture (prazo dentro da superfície)."""
    venc = _vencimentos()
    du = prazo * 252
    t = tempo_act365_b3(DATA_MERCADO)(prazo)
    k = math.log(strike / (SPOT * math.exp((_r_flat_forward(du) - _q(du)) * t)))
    i = next(j for j in range(1, len(venc)) if venc[j][1] >= t)
    (_, ta), (_, tb) = venc[i - 1], venc[i]
    sa = float(np.interp(k, K_SUP, [_vol_fixture(x, ta) for x in K_SUP]))
    sb = float(np.interp(k, K_SUP, [_vol_fixture(x, tb) for x in K_SUP]))
    w = sa * sa * ta + (sb * sb * tb - sa * sa * ta) * (t - ta) / (tb - ta)
    return math.sqrt(w / t), t


def _metadata(market_date=DATA_MERCADO.isoformat(), schema=2) -> dict:
    t, k = 0.5, 0.95 * SPOT
    return {"schema_version": schema, "market_date": market_date, "spot": SPOT, "target_strike": k,
            "target_maturity": t, "target_r": _r_flat_forward(126.0), "target_q": _q(126.0),
            "target_iv": _vol_01(k, t)}


def _curva() -> pd.DataFrame:
    return pd.DataFrame({"tenor_bd": TENORES, "r_cont": R_CONT, "q_cont": Q_CONT})


def _gravar_rodada(pasta: Path, carimbo: str, *, decisao="APROVADO", fail=0, schema=2, data_validacao=None,
                   market_date=DATA_MERCADO.isoformat(), sha=None) -> Path:
    results = pasta / f"RESULTS_superficieVol_{carimbo}.csv"
    write_bundle(results, {"metadata": _metadata(market_date, schema), "curve": _curva(),
                           "surface_data": _superficie()})
    validacao = {"schema_version": 1, "decision": decisao, "approved_for_risk": fail == 0, "fail_count": fail,
                 "warn_count": 2, "results_file": results.name, "market_date": data_validacao or market_date,
                 "results_sha256": sha or hashlib.sha256(results.read_bytes()).hexdigest(),
                 "warnings": [{"check": "liquidez", "status": "WARN"}]}
    caminho = pasta / f"VALIDATION_superficieVol_{carimbo}.json"
    caminho.write_text(json.dumps(validacao), encoding="utf-8")
    return caminho


def _bs_call(s, k, t, r, q, vol) -> float:
    d1 = (math.log(s / k) + (r - q + 0.5 * vol * vol) * t) / (vol * math.sqrt(t))
    return s * math.exp(-q * t) * norm.cdf(d1) - k * math.exp(-r * t) * norm.cdf(d1 - vol * math.sqrt(t))


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestRodadaAprovada(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.pasta = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_mais_recente_aprovada(self):
        _gravar_rodada(self.pasta, "20261124_190000")
        _gravar_rodada(self.pasta, "20261125_190000", decisao="APROVADO COM RESSALVAS")
        rodada = ultima_rodada_aprovada(self.pasta)
        self.assertEqual(rodada.validacao_path.name, "VALIDATION_superficieVol_20261125_190000.json")
        self.assertEqual(rodada.results_path.name, "RESULTS_superficieVol_20261125_190000.csv")
        self.assertEqual(rodada.decisao, "APROVADO COM RESSALVAS")
        self.assertEqual(rodada.warn_count, 2)
        self.assertEqual(len(rodada.ressalvas), 1)
        self.assertEqual(rodada.data_mercado.isoformat(), "2025-11-24")
        self.assertEqual(rodada.sha256, hashlib.sha256(rodada.results_path.read_bytes()).hexdigest())
        self.assertEqual(set(rodada.proveniencia()), {"validation_file", "results_file", "results_sha256",
                                                      "market_date", "validation_decision",
                                                      "validation_warn_count"})

    def test_evidencia_nao_aprovada_e_pulada(self):
        _gravar_rodada(self.pasta, "20261124_190000")
        _gravar_rodada(self.pasta, "20261125_190000", decisao="REPROVADO", fail=1)
        rodada = ultima_rodada_aprovada(self.pasta)
        self.assertEqual(rodada.validacao_path.name, "VALIDATION_superficieVol_20261124_190000.json")
        self.assertEqual(len(rodada.ignoradas), 1)
        self.assertIn("20261125_190000", rodada.ignoradas[0])

    def test_data_antiga_refeita_depois_nao_passa_na_frente(self):
        # 21/11 e 24/11 rodaram na manhã seguinte; 21/11 foi refeita em 25/11 à tarde, depois da rodada de 24/11.
        _gravar_rodada(self.pasta, "20251122_080000", market_date="2025-11-21")
        _gravar_rodada(self.pasta, "20251125_080000", market_date="2025-11-24")
        _gravar_rodada(self.pasta, "20251125_150000", market_date="2025-11-21")
        rodada = ultima_rodada_aprovada(self.pasta)
        self.assertEqual(rodada.validacao_path.name, "VALIDATION_superficieVol_20251125_080000.json")
        self.assertEqual(rodada.data_mercado.isoformat(), "2025-11-24")
        self.assertEqual(rodada.ignoradas, ())
        # Uma data mais nova reprovada entra em `ignoradas`; uma data antiga reprovada, não.
        _gravar_rodada(self.pasta, "20251126_080000", market_date="2025-11-25", decisao="REPROVADO", fail=1)
        _gravar_rodada(self.pasta, "20251126_120000", market_date="2025-11-20", decisao="REPROVADO", fail=1)
        # Executada na data escolhida: a leitura para antes dela (um JSON ilegível nem é aberto).
        (self.pasta / "VALIDATION_superficieVol_20251124_080000.json").write_text("{", encoding="utf-8")
        rodada = ultima_rodada_aprovada(self.pasta)
        self.assertEqual(rodada.validacao_path.name, "VALIDATION_superficieVol_20251125_080000.json")
        self.assertEqual(len(rodada.ignoradas), 1)
        self.assertIn("20251126_080000", rodada.ignoradas[0])

    def test_outro_prefixo_nao_entra(self):
        _gravar_rodada(self.pasta, "20261124_190000")
        (self.pasta / "VALIDATION_spx_superficie_20261126_100000.json").write_text("{}", encoding="utf-8")
        self.assertEqual(ultima_rodada_aprovada(self.pasta).validacao_path.name,
                         "VALIDATION_superficieVol_20261124_190000.json")

    def test_backfill_por_arquivo(self):
        _gravar_rodada(self.pasta, "20261124_190000")
        _gravar_rodada(self.pasta, "20261125_190000", decisao="REPROVADO", fail=1)
        rodada = ultima_rodada_aprovada(self.pasta, arquivo_validacao="VALIDATION_superficieVol_20261124_190000.json")
        self.assertEqual(rodada.results_path.name, "RESULTS_superficieVol_20261124_190000.csv")
        with self.assertRaisesRegex(RuntimeError, "não está aprovada"):
            ultima_rodada_aprovada(self.pasta, arquivo_validacao="VALIDATION_superficieVol_20261125_190000.json")

    def test_falhas_de_integridade_param(self):
        casos = {
            "SHA-256": dict(sha="0" * 64),
            # A validação diz 25/11 (a data mais recente, então a escolhida) e o RESULTS diz 24/11.
            "Data de mercado divergente": dict(data_validacao="2025-11-25"),
            "schema_version": dict(schema=1),
        }
        for mensagem, campos in casos.items():
            with self.subTest(mensagem), tempfile.TemporaryDirectory() as tmp:
                _gravar_rodada(Path(tmp), "20261124_190000")
                _gravar_rodada(Path(tmp), "20261125_190000", **campos)
                with self.assertRaisesRegex(RuntimeError, mensagem):
                    ultima_rodada_aprovada(tmp)

    def test_results_ausente_e_pasta_vazia(self):
        _gravar_rodada(self.pasta, "20261124_190000").parent.joinpath(
            "RESULTS_superficieVol_20261124_190000.csv").unlink()
        with self.assertRaisesRegex(RuntimeError, "não encontrado"):
            ultima_rodada_aprovada(self.pasta)
        with tempfile.TemporaryDirectory() as vazia, self.assertRaisesRegex(RuntimeError, "Nenhuma validação"):
            ultima_rodada_aprovada(vazia)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestEstadoIbov(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        _gravar_rodada(Path(cls._tmp.name), "20261124_190000")
        cls.rodada = ultima_rodada_aprovada(cls._tmp.name)
        cls.e = estado_ibov(cls.rodada, spread_emissor_bp=120.0)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_curva_flat_forward_da_rodada(self):
        curva = self.e.curva("BRL")
        for du, r in zip(TENORES, R_CONT):
            self.assertAlmostEqual(curva.taxa_em(du / 252), r, places=12)
        for du in (40.0, 100.0, 300.0, 756.0):  # entre vértices e depois do último
            self.assertAlmostEqual(curva.taxa_em(du / 252), _r_flat_forward(du), places=12)
        self.assertEqual(curva.vertices, tuple(TENORES))

    def test_dividendos_lineares_em_du(self):
        for du in (10.0, 100.0, 400.0, 900.0):
            self.assertAlmostEqual(self.e.ativo("IBOV").dividendos_em(du / 252), _q(du), places=14)

    def test_conversao_act365_pelo_calendario_da_b3(self):
        superficie = self.e.ativo("IBOV").vol
        self.assertIsInstance(superficie, SuperficieVol)
        for du, t in _vencimentos():  # o T de cada vencimento do 01, exato
            self.assertAlmostEqual(superficie.tempo_superficie(du / 252), t, places=14)
        converter = tempo_act365_b3(DATA_MERCADO)
        for du in (1, 21, 100, 300, 600):  # 600 DU passa do fim do calendário publicado: dias de semana
            d = DATA_MERCADO + timedelta(days=round(converter(du / 252) * 365))
            self.assertEqual(business_days(DATA_MERCADO, d), du)
            self.assertLess(d.weekday(), 5)
        self.assertAlmostEqual(converter(100.5 / 252), 0.5 * (converter(100 / 252) + converter(101 / 252)), places=14)
        self.assertEqual(converter(0.0), 0.0)
        self.assertEqual(superficie.avisos, ())
        self.assertEqual([v.dias_uteis for v in superficie.vencimentos], DU_SUP)
        self.assertEqual((superficie.prazo_minimo, superficie.prazo_maximo), (25 / 252, 1.0))

    def test_vol_por_vencimento(self):
        # 9 casas: o bundle grava T e vol com 10 algarismos (to_json), como no RESULTS real.
        superficie = self.e.ativo("IBOV").vol
        venc = _vencimentos()
        du, t = venc[1]
        prazo = du / 252
        f = superficie.forward(prazo)
        self.assertAlmostEqual(f, SPOT * math.exp((_r_flat_forward(du) - _q(du)) * t), places=8)
        # Num vencimento: o ponto com dado e a interpolação linear em k entre dois strikes.
        for k, esperado in ((K_SUP[4], _vol_fixture(K_SUP[4], t)),
                            (0.5 * (K_SUP[4] + K_SUP[5]), 0.5 * (_vol_fixture(K_SUP[4], t) + _vol_fixture(K_SUP[5], t)))):
            vol, regra = superficie.cotada(f * math.exp(k), prazo)
            self.assertAlmostEqual(vol, esperado, places=9)
            self.assertEqual(regra, REGRA_INTERPOLADA)
        # Além dos strikes: plana no último strike do vencimento.
        vol, regra = superficie.cotada(f * math.exp(0.6), prazo)
        self.assertAlmostEqual(vol, _vol_fixture(K_SUP[-1], t), places=9)
        self.assertEqual(regra, REGRA_FORA_DOS_STRIKES)
        # Entre vencimentos: variância total linear em T (conta à mão).
        for strike, prazo in ((150_000.0, 0.75), (185_000.0, 0.3), (160_000.0, 150 / 252)):
            with self.subTest(strike=strike, prazo=prazo):
                esperado, _ = _vol_a_mao(strike, prazo)
                vol, regra = superficie.cotada(strike, prazo)
                self.assertAlmostEqual(vol, esperado, places=9)
                self.assertEqual(regra, REGRA_INTERPOLADA)
        # Antes do primeiro e depois do último vencimento: plana em T.
        _, regra = superficie.cotada(SPOT, 5 / 252)
        self.assertEqual(regra, REGRA_ANTES_DO_PRIMEIRO)
        vol, regra = superficie.cotada(SPOT, 2.0)
        t_longo = superficie.tempo_superficie(2.0)
        k = math.log(SPOT / superficie.forward(2.0))
        self.assertAlmostEqual(vol, float(np.interp(k, K_SUP, [_vol_fixture(x, venc[-1][1]) for x in K_SUP])),
                               places=9)
        self.assertGreater(t_longo, venc[-1][1])
        self.assertEqual(regra, REGRA_DEPOIS_DO_ULTIMO)
        _, regra = superficie.cotada(0.3 * SPOT, 2.0)
        self.assertEqual(regra, f"{REGRA_FORA_DOS_STRIKES}; {REGRA_DEPOIS_DO_ULTIMO}")
        # Menos de um dia depois do último vencimento é o próprio vencimento (o S&P 500 vence de manhã, horas antes
        # do fim do prazo do COE): o rótulo não diz "depois do último". A partir de um dia, diz.
        for dias, esperado in ((0.27, REGRA_INTERPOLADA), (2.0, REGRA_DEPOIS_DO_ULTIMO)):
            _, regra = superficie.cotada(SPOT, 2.0, t_sup=venc[-1][1] + dias / 365)
            self.assertEqual(regra, esperado)

    def test_vol_do_pricer_tem_a_variancia_total_act365(self):
        mercado = self.e.ativo("IBOV")
        for strike, prazo in ((150_000.0, 0.75), (200_000.0, 0.4), (SPOT, 2.0)):
            with self.subTest(strike=strike, prazo=prazo):
                cotada, _ = mercado.vol.cotada(strike, prazo)
                t = mercado.vol.tempo_superficie(prazo)
                pricer = float(mercado.vol_em(strike, prazo))
                self.assertAlmostEqual(pricer * pricer * prazo, cotada * cotada * t, places=14)
                self.assertNotAlmostEqual(pricer, cotada, places=6)

    def test_regra_01_continua_igual_ao_griddata(self):
        superficie = self.e.ativo("IBOV").vol
        for strike, t, regra in ((150_000.0, 0.3, "linear"), (180_000.0, 0.8, "linear"),
                                 (90_000.0, 0.5, "vizinho mais próximo"), (165_000.0, 1.5, "vizinho mais próximo")):
            with self.subTest(strike=strike, t=t):
                vol, obtida = superficie.regra_01(strike, t, t_sup=t)
                # 9 casas: o bundle grava os números com 10 algarismos (to_json), como no RESULTS real.
                self.assertAlmostEqual(vol, _vol_01(strike, t), places=9)
                self.assertEqual(obtida, regra)

    def test_sticky_strike(self):
        chocado = self.e.com_spot("IBOV", 1.05 * SPOT)
        self.assertEqual(chocado.ativo("IBOV").vol_em(160_000.0, 0.5), self.e.ativo("IBOV").vol_em(160_000.0, 0.5))

    def test_conferencia_com_o_01(self):
        linhas = {l["grandeza"]: l for l in conferir_referencia(self.e, self.rodada.metadata)}
        self.assertEqual(set(linhas), {"r(T)", "q(T)", "vol no strike (regra do 01)", "vol no strike (regra do COE)"})
        for grandeza in ("r(T)", "q(T)", "vol no strike (regra do 01)"):
            self.assertAlmostEqual(linhas[grandeza]["diferenca"], 0.0, places=9)
        coe = linhas["vol no strike (regra do COE)"]
        superficie = self.e.ativo("IBOV").vol
        self.assertAlmostEqual(coe["reconstruido"], superficie.cotada(0.95 * SPOT, 0.5, t_sup=0.5)[0], places=14)
        self.assertAlmostEqual(coe["diferenca"], coe["reconstruido"] - linhas["vol no strike (regra do 01)"]["notebook_01"],
                               places=14)

    def test_spread_e_data(self):
        self.assertEqual(float(self.e.spread_emissor_bp), 120.0)
        self.assertEqual(self.e.data.isoformat(), "2025-11-24")

    def test_call_spread_do_coe_com_a_vol_de_cada_strike(self):
        ts = Participacao(ativo="IBOV", nivel_inicial=SPOT, vencimento=0.75, nominal=1_000_000.0,
                          participacao=1.0, cap=0.2)
        coe = COE(ts)
        t = 0.75
        r, q = _r_flat_forward(t * 252), _q(t * 252)
        k1, k2 = SPOT, 1.2 * SPOT

        def vol_pricer(strike):
            cotada, t_act = _vol_a_mao(strike, t)
            return cotada * math.sqrt(t_act / t)

        esperado = ts.quantidade * (_bs_call(SPOT, k1, t, r, q, vol_pricer(k1))
                                    - _bs_call(SPOT, k2, t, r, q, vol_pricer(k2)))
        self.assertAlmostEqual(float(coe.opcoes().valor(self.e)), esperado, delta=1e-6)
        d = coe.decompor(self.e, custo_distribuicao=0.03)
        self.assertAlmostEqual(d.opcoes, esperado, delta=1e-6)
        g = gregas(coe, self.e)
        self.assertIsNotNone(g.cs01)
        self.assertGreater(g.delta["IBOV"], 0.0)

    def test_objeto_ausente(self):
        objetos = dict(self.rodada.objetos)
        del objetos["surface_data"]
        with self.assertRaisesRegex(ValueError, "surface_data"):
            estado_ibov(objetos)

    def test_superficie_pequena_e_recusada(self):
        with self.assertRaises(ValueError):
            SuperficieVol(spot=SPOT, curva=self.e.curva("BRL"), dividendos=lambda t: 0.0,
                          pontos=np.array([[0.0, 0.5], [0.1, 0.5]]), vols=np.array([0.2, 0.2]))


def _superficie_sintetica(fatias, *, spot=100.0, taxa=0.10, min_pontos=3, limpeza=True) -> "SuperficieVol":
    """SuperficieVol com T = DU/252 (sem conversão), r plano e q zero.

    fatias: [(du, ks, vols)] ou [(du, ks, vols, tipos, negocios)]; os tipos e negócios entram só se todas as fatias
    os trazem."""
    pontos, vols, du, tipos, negocios = [], [], [], [], []
    for fatia in fatias:
        d, ks, vs = fatia[:3]
        tp, ng = fatia[3:5] if len(fatia) == 5 else ([None] * len(ks), [0.0] * len(ks))
        for k, v, t, n in zip(ks, vs, tp, ng):
            pontos.append((k, d / 252))
            vols.append(v)
            du.append(d)
            tipos.append(t)
            negocios.append(n)
    com_tipos = all(t is not None for t in tipos)
    return SuperficieVol(spot=spot, curva=CurvaPlana(taxa), dividendos=lambda prazo: 0.0, pontos=np.array(pontos),
                         vols=np.array(vols), du=np.array(du), min_pontos=min_pontos,
                         tipos=np.array(tipos) if com_tipos else None,
                         negocios=np.array(negocios) if com_tipos else None, limpeza=limpeza)


# Pontos reais da rodada de 27/11 (surface_data do 01, mostrados pelo Genie em 29/11): tipo, k = ln(K/F), vol e
# negócios. Todos os preços eram de último negócio.
FATIA_91_DU_27_11 = [
    ("PUT", -0.209781, 0.231014, 1), ("PUT", -0.096453, 0.186503, 2), ("PUT", -0.000061, 0.171149, 1),
    ("PUT", 0.010692, 0.173676, 1), ("CALL", 0.042274, 0.268850, 1), ("CALL", 0.126691, 0.213812, 1),
]
FATIA_72_DU_27_11 = [
    ("PUT", -0.136283, 0.217406, 1), ("CALL", -0.123860, 0.295880, 1), ("PUT", -0.093463, 0.202864, 1),
    ("PUT", -0.087493, 0.201530, 1), ("PUT", -0.081558, 0.199212, 1), ("PUT", -0.046671, 0.188883, 2),
    ("PUT", -0.029673, 0.191198, 2), ("PUT", -0.024071, 0.189488, 2), ("PUT", -0.018500, 0.207998, 1),
    ("PUT", -0.012960, 0.156295, 1), ("PUT", -0.001971, 0.149076, 1), ("PUT", 0.008899, 0.141137, 1),
    ("CALL", 0.014290, 0.219079, 1), ("CALL", 0.046039, 0.212298, 1), ("CALL", 0.051233, 0.209933, 1),
    ("CALL", 0.061543, 0.189393, 1), ("CALL", 0.066658, 0.187306, 1), ("CALL", 0.071747, 0.189390, 2),
    ("CALL", 0.076810, 0.266403, 1), ("CALL", 0.081848, 0.264621, 1), ("CALL", 0.086861, 0.262896, 1),
    ("CALL", 0.091848, 0.261997, 1), ("CALL", 0.106663, 0.180757, 1), ("CALL", 0.111553, 0.185766, 1),
    ("CALL", 0.121262, 0.190833, 1),
]


def _fatia(du, linhas):
    tipos, ks, vols, negocios = zip(*linhas)
    return du, list(ks), list(vols), list(tipos), list(negocios)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestCoberturaEPoucosPontos(unittest.TestCase):
    def setUp(self):
        self.sup = _superficie_sintetica([
            (25, np.linspace(-0.3, 0.3, 7), [0.30, 0.26, 0.23, 0.21, 0.22, 0.24, 0.27]),
            (100, np.linspace(-0.1, 0.1, 5), [0.24, 0.22, 0.21, 0.205, 0.21]),
            (200, np.array([-0.05, 0.0, 0.05]), [0.22, 0.21, 0.205]),
            (250, np.array([0.0]), [0.40]),
        ])

    def test_vencimento_com_poucos_pontos_fica_fora(self):
        self.assertEqual([v.dias_uteis for v in self.sup.vencimentos], [25, 100, 200])
        self.assertEqual([(v.dias_uteis, v.pontos) for v in self.sup.descartados], [(250, 1)])
        self.assertAlmostEqual(self.sup.prazo_maximo, 200 / 252)
        # Depois do último vencimento da regra, a vol fica plana em T no de 200 DU (o ponto de 40% não entra).
        f = self.sup.forward(1.0)
        vol, regra = self.sup.cotada(f, 1.0)
        self.assertAlmostEqual(vol, 0.21, places=12)
        self.assertEqual(regra, REGRA_DEPOIS_DO_ULTIMO)
        todos = _superficie_sintetica([(25, [0.0, 0.1], [0.2, 0.2]), (50, [0.0], [0.2])], min_pontos=1)
        self.assertEqual(len(todos.vencimentos), 2)
        with self.assertRaisesRegex(ValueError, "pelo menos 3 pontos"):
            _superficie_sintetica([(25, [0.0, 0.1], [0.2, 0.2]), (50, [0.0], [0.2])])

    def test_tabela_de_cobertura(self):
        linhas = self.sup.cobertura({"strike": 100.0, "cap": 120.0})
        self.assertEqual([l["du"] for l in linhas], [25, 100, 200, 250])
        self.assertEqual([l["entra"] for l in linhas], [True, True, True, False])
        f100 = 100.0 * math.exp(0.10 * 100 / 252)
        self.assertAlmostEqual(linhas[1]["strike_min"], f100 * math.exp(-0.1), places=9)
        self.assertAlmostEqual(linhas[1]["strike_max_pct"], f100 * math.exp(0.1) / 100.0, places=12)
        self.assertEqual([(l["cobre_strike"], l["cobre_cap"]) for l in linhas],
                         [(True, True), (True, False), (False, False), (False, False)])

    def test_prazo_por_cobertura(self):
        self.assertEqual(prazo_por_cobertura(self.sup, [100.0, 120.0]), 25)
        self.assertEqual(prazo_por_cobertura(self.sup, [100.0]), 100)
        self.assertEqual(prazo_por_cobertura(self.sup, [103.0]), 200)
        self.assertIsNone(prazo_por_cobertura(self.sup, [100.0, 120.0], prazo_minimo_du=63))
        self.assertIsNone(prazo_por_cobertura(self.sup, [300.0]))

    def test_t_arredondado_do_results_cai_no_vencimento(self):
        # O RESULTS grava o T com 10 casas: em 27/11, 138/365 virou 0,3780821918 (91 DU). O T calculado pelo
        # calendário tem de cair nesse vencimento, sem trazer o vizinho de 72 DU para a regra e os avisos.
        ks = np.array([-0.1, 0.0, 0.1])
        pontos = np.array([(k, round(dias / 365, 10)) for dias in (105, 138) for k in ks])
        sup = SuperficieVol(spot=100.0, curva=CurvaPlana(0.10), dividendos=lambda prazo: 0.0, pontos=pontos,
                            vols=np.array([0.20, 0.19, 0.18, 0.22, 0.21, 0.20]), du=np.array([72] * 3 + [91] * 3))
        self.assertNotEqual(138 / 365, round(138 / 365, 10))
        self.assertEqual([v.dias_uteis for v in sup.vencimentos_usados(138 / 365)], [91])
        self.assertEqual([v.dias_uteis for v in sup.vencimentos_usados(120 / 365)], [72, 91])
        vol, regra = sup._por_vencimento(0.0, 138 / 365)
        self.assertAlmostEqual(vol, 0.21, places=15)
        self.assertEqual(regra, REGRA_INTERPOLADA)

    def test_estado_avisa_quando_o_t_do_01_nao_bate_com_o_calendario(self):
        objetos = {"metadata": _metadata(), "curve": _curva(), "surface_data": _superficie()}
        objetos["surface_data"].loc[objetos["surface_data"]["tenor_bd"] == 63, "T"] += 2 / 365
        e = estado_ibov(objetos)
        avisos = e.ativo("IBOV").vol.avisos
        self.assertEqual(len(avisos), 1)
        self.assertIn("63 DU", avisos[0])
        self.assertIn("-2,0".replace(",", "."), avisos[0])


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestRegressaoA6(unittest.TestCase):
    """A forma da superfície da rodada de 24/11 (seção 6.7 do log): o vencimento de 15 DU tem a asa larga e cara,
    os longos têm poucos strikes perto do dinheiro, e o último tem um ponto só. O COE de 116 DU com o cap resolvido
    falhou no Databricks com "margem não é monotônica em cap"."""

    S0 = 164_089.81

    def setUp(self):
        def skew(ks):
            return [0.20 - 0.10 * k for k in ks]

        asa = np.linspace(-0.2251, 0.2857, 26)
        self.sup = _superficie_sintetica([
            (15, asa, [0.19 + 0.2 * k + 5.0 * k * k for k in asa]),
            (35, np.linspace(-0.1617, 0.0473, 13), skew(np.linspace(-0.1617, 0.0473, 13))),
            (59, np.linspace(-0.0670, 0.1175, 13), skew(np.linspace(-0.0670, 0.1175, 13))),
            (78, np.linspace(-0.0700, 0.0922, 8), skew(np.linspace(-0.0700, 0.0922, 8))),
            (97, np.linspace(-0.0483, 0.1248, 4), skew(np.linspace(-0.0483, 0.1248, 4))),
            (117, np.array([-0.0338]), [0.1991]),
        ], spot=self.S0, taxa=0.12, min_pontos=1)
        self.ts = Participacao(ativo="IBOV", nivel_inicial=self.S0, vencimento=116 / 252, nominal=1_000_000.0,
                               protecao=1.0, participacao=1.0, cap=0.2)
        self.custos = dict(custo_distribuicao=0.03, custo_operacional=0.005, reservas=0.005)

    def _estado(self, vol):
        return EstadoMercado(ativos={"IBOV": MercadoAtivo(spot=self.S0, vol=vol)},
                             curvas={"BRL": CurvaPlana(0.12)}, spread_emissor_bp=100.0)

    def test_regra_do_01_quebrava_a_monotonicidade_e_a_nova_nao(self):
        sup = self.sup
        antiga = self._estado(lambda strike, prazo: sup.regra_01(strike, prazo)[0])
        with self.assertRaisesRegex(ValueError, "não é monotônica"):
            resolver(self.ts, antiga, "cap", margem_alvo=0.01, intervalo=(1e-6, 10.0), **self.custos)
        nova = self._estado(sup)
        for intervalo in ((1e-6, 10.0), None):
            with self.subTest(intervalo=intervalo):
                sol = resolver(self.ts, nova, "cap", margem_alvo=0.01, intervalo=intervalo, **self.custos)
                self.assertEqual(sol.situacao, "resolvido")
                self.assertAlmostEqual(sol.margem, 0.01, places=8)
        # Com o máximo prático do cap (100% acima do strike), nem a regra antiga chegava ao salto.
        self.assertEqual(self.ts.parametros_livres()["cap"].maximo, 1.0)
        self.assertEqual(resolver(self.ts, antiga, "cap", margem_alvo=0.01, **self.custos).situacao, "resolvido")


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestLimpezaDaSuperficie(unittest.TestCase):
    """Limpeza dos pontos (A6, 29/11): só fora do dinheiro, e sai o mínimo de pontos para a call não subir."""

    S0 = 176_573.35

    def _real(self, **campos):
        return _superficie_sintetica([_fatia(72, FATIA_72_DU_27_11), _fatia(91, FATIA_91_DU_27_11)],
                                     spot=self.S0, taxa=0.145, **campos)

    def test_call_de_black_no_forward(self):
        k, vol, t = 0.05, 0.2, 0.5
        f, s = 100.0, vol * math.sqrt(t)
        d1 = (math.log(f / (f * math.exp(k))) + 0.5 * s * s) / s
        esperado = norm.cdf(d1) - math.exp(k) * norm.cdf(d1 - s)
        self.assertAlmostEqual(float(call_no_forward(k, vol, t)), esperado, places=14)

    def test_91_du_de_27_11(self):
        v = self._real().vencimentos[-1]
        self.assertEqual(v.dias_uteis, 91)
        self.assertEqual((v.pontos_dados, v.dentro_do_dinheiro, v.pontos), (6, 1, 4))  # a put de k > 0 sai
        self.assertEqual(v.removidos, ((0.042274, 0.26885, "CALL"),))  # a call de 193 mil, 26,9%
        np.testing.assert_allclose(v.k, [-0.209781, -0.096453, -0.000061, 0.126691])
        self.assertTrue(np.all(np.diff(call_no_forward(v.k, v.vols, v.t)) < 0))
        # Sem o tipo, só a call de 193 mil sai.
        sem_tipo = _superficie_sintetica(
            [(72, [p[1] for p in FATIA_72_DU_27_11], [p[2] for p in FATIA_72_DU_27_11]),
             (91, [p[1] for p in FATIA_91_DU_27_11], [p[2] for p in FATIA_91_DU_27_11])],
            spot=self.S0, taxa=0.145).vencimentos[-1]
        self.assertEqual((sem_tipo.dentro_do_dinheiro, sem_tipo.pontos), (0, 5))
        self.assertEqual([r[0] for r in sem_tipo.removidos], [0.042274])

    def test_72_du_de_27_11(self):
        v = self._real().vencimentos[0]
        self.assertEqual((v.pontos_dados, v.dentro_do_dinheiro), (25, 2))  # a call de k < 0 e a put de k > 0
        # Saem o bloco de calls de 198 a 201 mil (26%, um negócio cada), a put de 180 mil e a call de 186 mil.
        self.assertEqual(sorted(round(r[0], 6) for r in v.removidos),
                         [-0.0185, 0.01429, 0.07681, 0.081848, 0.086861, 0.091848])
        self.assertEqual(v.pontos, 17)

    def test_remocao_minima_e_desempate(self):
        # A terceira call sobe; tirar só ela basta.
        ks, vs = [0.0, 0.05, 0.10, 0.15], [0.20, 0.20, 0.45, 0.20]
        plana = (100, ks, [0.2] * 4, ["CALL"] * 4, [1] * 4)
        so_um = _superficie_sintetica([(50, ks, vs, ["CALL"] * 4, [5, 5, 1, 5]), plana]).vencimentos[0]
        self.assertEqual([r[0] for r in so_um.removidos], [0.10])
        # Dois pontos que não cabem juntos: fica o de mais negócios.
        empate = _superficie_sintetica([(50, [0.0, 0.05], [0.20, 0.60], ["CALL"] * 2, [1, 9]), plana], min_pontos=1)
        self.assertEqual([r[0] for r in empate.vencimentos[0].removidos], [0.0])

    def test_convexidade_so_reportada_e_limpeza_desligada(self):
        ks = [0.0, 0.05, 0.10, 0.15, 0.20]
        vs = [0.20, 0.20, 0.20, 0.235, 0.20]  # a call cai sempre, mas perde a convexidade
        v = _superficie_sintetica([(100, ks, vs, ["CALL"] * 5, [1] * 5),
                                   (200, ks, [0.2] * 5, ["CALL"] * 5, [1] * 5)]).vencimentos[0]
        self.assertEqual((v.pontos, v.removidos), (5, ()))
        self.assertGreater(v.convexidade, 0)
        crua = self._real(limpeza=False).vencimentos[-1]
        self.assertEqual((crua.pontos, crua.removidos), (5, ()))

    def test_cobertura_mostra_a_limpeza(self):
        sup = self._real()
        linha = sup.cobertura()[-1]
        self.assertEqual({c: linha[c] for c in ("du", "pontos", "pontos_dados", "dentro_do_dinheiro", "call_subia")},
                         {"du": 91, "pontos": 4, "pontos_dados": 6, "dentro_do_dinheiro": 1, "call_subia": 1})
        f = sup.forward(91 / 252, 91 / 252)
        self.assertAlmostEqual(linha["strikes_call_subia"][0], f * math.exp(0.042274), places=6)
        so_itm = _superficie_sintetica([(50, [-0.1, -0.05], [0.2, 0.2], ["CALL", "CALL"], [1, 1]),
                                        (100, [0.0, 0.1, 0.2], [0.2] * 3, ["CALL"] * 3, [1] * 3)])
        vazia = so_itm.cobertura({"x": 100.0})[0]
        self.assertEqual((vazia["pontos"], vazia["entra"], vazia["strike_min"], vazia["cobre_x"]),
                         (0, False, None, False))
        json.dumps(so_itm.cobertura(), allow_nan=False)

    def test_estado_ibov_le_o_tipo_e_os_negocios(self):
        objetos = {"metadata": _metadata(), "curve": _curva(), "surface_data": _superficie()}
        sup = objetos["surface_data"]
        sup["option_type"] = np.where(sup["log_moneyness"] < 0, "PUT", "CALL")
        sup["trades"] = 1
        sup.loc[(sup["tenor_bd"] == 252) & np.isclose(sup["log_moneyness"], -0.10), "option_type"] = "CALL"
        v = estado_ibov(objetos).ativo("IBOV").vol.vencimentos[-1]
        self.assertEqual((v.dias_uteis, v.pontos_dados, v.dentro_do_dinheiro, v.pontos), (252, 13, 1, 12))


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestRegressaoA6Limpeza(unittest.TestCase):
    """O caso de 27/11 (Parte 3 do A6, 29/11): COE de 91 DU, proteção 100%, cap resolvido. Com a call de 193 mil, a
    margem subia em dois trechos da grade do cap e o solver recusava; sem ela, resolve."""

    def test_cap_resolve_depois_da_limpeza(self):
        S0 = TestLimpezaDaSuperficie.S0
        ts = Participacao(ativo="IBOV", nivel_inicial=S0, vencimento=91 / 252, nominal=1_000_000.0, protecao=1.0,
                          participacao=1.0, cap=0.2)
        custos = dict(custo_distribuicao=0.03, custo_operacional=0.005, reservas=0.005)

        def estado(limpeza):
            sup = _superficie_sintetica([_fatia(72, FATIA_72_DU_27_11), _fatia(91, FATIA_91_DU_27_11)], spot=S0,
                                        taxa=0.145, limpeza=limpeza)
            return EstadoMercado(ativos={"IBOV": MercadoAtivo(spot=S0, vol=sup)}, curvas={"BRL": CurvaPlana(0.145)},
                                 spread_emissor_bp=100.0)

        livre = ts.parametros_livres()["cap"]
        limpo = estado(True)
        extremos = [COE(replace(ts, cap=c)).decompor(limpo, **custos).margem / ts.nominal
                    for c in (livre.minimo, livre.maximo)]
        alvo = 0.5 * sum(extremos)
        with self.assertRaisesRegex(ValueError, "não é monotônica"):
            resolver(ts, estado(False), "cap", margem_alvo=alvo, **custos)
        sol = resolver(ts, limpo, "cap", margem_alvo=alvo, **custos)
        self.assertEqual(sol.situacao, "resolvido")
        self.assertAlmostEqual(sol.margem, alvo, places=8)


if __name__ == "__main__":
    unittest.main()
