"""Testes do S&P 500 em reais (A6 do plano de COE, segundo caso).

- Calendário da B3 estendido: igual ao da `di_curve` no primeiro ano, com os feriados depois dele.
- Curva DI longa do SPRD: igual ao leitor da `di_curve` nos contratos que ele lê, e até o último DI1.
- Forward, r e q do SPX entre os vencimentos do 07.
- Os dois relógios: r, q e vols do SPX e do câmbio no prazo do COE com o mesmo total no T ACT/365.
- O estado: a superfície reproduz os pontos do 07.
- O COE Quanto contra a fórmula fechada (`price_quanto_vanilla`, com o smile) e contra um Monte Carlo conjunto do SPX
  e do câmbio na medida do dólar, uma conta independente da do adaptador.
- A estruturação (bloco Quanto, DV01 por moeda, JSON no schema 4) e a leitura das rodadas em disco.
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
from zipfile import ZipFile

import numpy as np
import pandas as pd

HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in ("scipy", "exchange_calendars", "lxml"))

if HAS_DEPS:
    from ibov_barrier.coe import COE, Participacao, estruturar, resolver
    from ibov_barrier.di_curve import DiscountCurve, business_days, load_di1_ind
    from ibov_barrier.pricing_quanto import QuantoMarket, price_quanto_vanilla
    from ibov_barrier.produtos import (InsumosQuanto, TermoSPX, conferir_curva_di, curva_di_longa, di1_do_sprd,
                                       dias_uteis_b3, dv01_por_vertice, estado_spx_brl, gregas, insumos_quanto,
                                       sprd_mais_recente, tempo_act365_b3, ultima_rodada_aprovada)
    from ibov_barrier.produtos.adaptadores import CallSpread, Quanto
    from ibov_barrier.produtos.rodada_spx import (CurvaNoPrazoDU, DividendosNoPrazoDU, VolNoPrazoDU,
                                                  calendario_b3_longo, primeira_sessao_do_mes)
    from ibov_barrier.results_bundle import write_bundle

DATA = date(2026, 11, 27)
SPOT = 6850.0
R_USD, Q = 0.042, 0.012
CAMBIO, VOL_CAMBIO, RHO = 5.33, 0.15, -0.25
DIAS = (7, 30, 63, 91, 182, 273, 364, 546, 728, 1092)
CUSTOS = dict(custo_distribuicao=0.03, custo_operacional=0.005, reservas=0.005)


def _r(t: float) -> float:
    return R_USD + 0.002 * t


def _vol_smile(k: float, t: float) -> float:
    return 0.17 - 0.25 * k + 0.6 * k * k + 0.01 * math.sqrt(t)


def _objetos_spx(data: date = DATA, vol=_vol_smile, por_vencimento: int = 25) -> dict:
    """RESULTS do 07 sintético: metadata, forwards e options (só fora do dinheiro), com as datas como objetos."""
    forwards, opcoes = [], []
    for dias in DIAS:
        e = data + timedelta(days=dias)
        t = dias / 365.0
        f = SPOT * math.exp((_r(t) - Q) * t)
        forwards.append({"vencimento": e, "T": t, "dias": dias, "forward": f, "r": _r(t)})
        largura = math.sqrt(max(t, 0.05))
        for k in np.linspace(-0.35 * largura, 0.2 * largura, por_vencimento):
            opcoes.append({"expiration": e, "T": t, "strike": f * math.exp(k),
                           "option_type": "CALL" if k >= 0 else "PUT", "market_price": 1.0, "forward": f,
                           "log_moneyness": float(k), "implied_vol": float(vol(k, t))})
    return {"metadata": {"schema_version": 1, "kind": "spx_superficie", "market_date": data, "spot": SPOT},
            "forwards": pd.DataFrame(forwards), "options": pd.DataFrame(opcoes)}


CONTRATOS = [(f"DI1{mes}{ano}", 14.0 - 0.15 * (ano - 27) + 0.01 * i)
             for ano in range(27, 36) for i, mes in enumerate("FJNV")]


def _sprd(pasta: Path, data: date = DATA, contratos=CONTRATOS, extras: bool = True) -> Path:
    """SPRD sintético no formato da B3 (PricRpt com SctyId/TckrSymb e AdjstdQtTax aninhados)."""
    def linha(ticker, taxa):
        valor = "" if taxa is None else f"<AdjstdQtTax>{taxa:.3f}</AdjstdQtTax>"
        return (f"<PricRpt><TradDt><Dt>{data}</Dt></TradDt><SctyId><TckrSymb>{ticker}</TckrSymb></SctyId>"
                f"<FinInstrmAttrbts><AdjstdQt>99000</AdjstdQt>{valor}</FinInstrmAttrbts></PricRpt>")
    corpo = [linha(t, x) for t, x in contratos]
    if extras:  # um IND (não entra) e um DI1 sem taxa (sai)
        corpo += [linha("INDZ26", 15.0), linha("DI1F36", None)]
    xml = f'<?xml version="1.0" encoding="UTF-8"?><Doc xmlns="urn:b3">{"".join(corpo)}</Doc>'
    pasta = pasta / data.isoformat()
    pasta.mkdir(parents=True, exist_ok=True)
    caminho = pasta / f"SPRD{data:%y%m%d}.zip"
    with ZipFile(caminho, "w") as z:
        z.writestr(caminho.stem + ".xml", xml)
    return caminho


_CURVA = None


def _curva_brl():
    global _CURVA
    if _CURVA is None:
        with tempfile.TemporaryDirectory() as tmp:
            _CURVA = curva_di_longa(_sprd(Path(tmp)), DATA)
    return _CURVA


def _quanto(data: date = DATA, rho: float = RHO) -> "InsumosQuanto":
    return InsumosQuanto(Path("RESULTS_quanto_teste.csv"), "0" * 64, data, CAMBIO, VOL_CAMBIO, rho, "completo")


def _estado(objetos=None, *, data_b3: date = DATA, rho: float = RHO, spread: float = 100.0):
    objetos = objetos or _objetos_spx()
    data_spx = objetos["metadata"]["market_date"]
    return estado_spx_brl(objetos, _quanto(data_spx, rho), _curva_brl(), data_b3=data_b3, spread_emissor_bp=spread)


def _ts(du: int = 504, **campos) -> "Participacao":
    base = dict(ativo="SPX", nivel_inicial=SPOT, vencimento=du / 252, nominal=1_000_000.0, protecao=1.0,
                participacao=1.0, cap=0.3, quanto="USDBRL")
    base.update(campos)
    return Participacao(**base)


@unittest.skipUnless(HAS_DEPS, "scipy, exchange_calendars ou lxml ausente")
class TestCalendarioLongo(unittest.TestCase):
    def test_igual_ao_da_di_curve_no_primeiro_ano(self):
        for dias in range(1, 330, 7):
            fim = DATA + timedelta(days=dias)
            self.assertEqual(dias_uteis_b3(DATA, fim), business_days(DATA, fim), fim)
        self.assertEqual(dias_uteis_b3(DATA, DATA), 0)

    def test_feriados_depois_do_ano(self):
        # Carnaval de 2030 (4 e 5/3): de sexta 1/3 a quarta 6/3, só a quarta é sessão.
        self.assertEqual(dias_uteis_b3(date(2030, 3, 1), date(2030, 3, 6)), 1)
        self.assertEqual(dias_uteis_b3(date(2029, 12, 31), date(2030, 12, 31)), 250)
        self.assertEqual(primeira_sessao_do_mes(2030, 1), date(2030, 1, 2))
        self.assertEqual(primeira_sessao_do_mes(2033, 11), date(2033, 11, 1))
        self.assertGreaterEqual(calendario_b3_longo().last_session.date(), date(2045, 12, 1))
        with self.assertRaisesRegex(ValueError, "fora do calendário"):
            dias_uteis_b3(DATA, date(2046, 1, 2))
        with self.assertRaisesRegex(ValueError, "antes do início"):
            dias_uteis_b3(DATA, DATA - timedelta(days=1))

    def test_conversao_com_o_calendario_longo_e_a_origem(self):
        origem = DATA - timedelta(days=3)  # o SPX de uma terça, a B3 de sexta (feriado nos EUA, por exemplo)
        converter = tempo_act365_b3(DATA, calendario=calendario_b3_longo(), origem=origem)
        self.assertAlmostEqual(converter(0.0), 3 / 365, places=15)
        for du in (1, 252, 756):
            d = origem + timedelta(days=round(converter(du / 252) * 365))
            self.assertEqual(dias_uteis_b3(DATA, d), du)
            self.assertTrue(calendario_b3_longo().is_session(d.isoformat()))


@unittest.skipUnless(HAS_DEPS, "scipy, exchange_calendars ou lxml ausente")
class TestCurvaDILonga(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pasta = Path(self.tmp.name)
        self.sprd = _sprd(self.pasta)

    def tearDown(self):
        self.tmp.cleanup()

    def test_igual_ao_leitor_da_di_curve_nos_contratos_dele(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            curtos, _ = load_di1_ind(self.sprd, DATA)
        longos = di1_do_sprd(self.sprd, DATA).set_index("ticker")
        self.assertGreater(len(curtos), 2)
        for linha in curtos.itertuples(index=False):
            self.assertEqual(longos.loc[linha.ticker, "vencimento"], linha.maturity)
            self.assertEqual(longos.loc[linha.ticker, "du"], linha.tenor_bd)
            self.assertAlmostEqual(longos.loc[linha.ticker, "taxa"], linha.rate, places=15)

    def test_vai_ate_o_ultimo_di1(self):
        di = di1_do_sprd(self.sprd, DATA)
        self.assertEqual(len(di), len(CONTRATOS))           # sem o IND e sem o DI1 sem taxa
        self.assertEqual(di["vencimento"].iloc[-1], primeira_sessao_do_mes(2035, 10))
        self.assertEqual(di["du"].iloc[-1], dias_uteis_b3(DATA, date(2035, 10, 1)))
        curva = curva_di_longa(self.sprd, DATA)
        self.assertEqual(curva.vertices, tuple(float(x) for x in di["du"]))
        du = float(di["du"].iloc[10])
        self.assertAlmostEqual(curva.fator_desconto(du / 252), (1 + di["taxa"].iloc[10]) ** (-du / 252), places=14)

    def test_conferencia_com_a_curva_do_01(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            curtos, _ = load_di1_ind(self.sprd, DATA)
        curva_01 = DiscountCurve.from_di1(curtos["tenor_bd"].to_numpy(float), curtos["rate"].to_numpy(float))
        curve = pd.DataFrame({"tenor_bd": curva_01.tenors_bd,
                              "r_cont": [math.log1p(curva_01.rate(t)) for t in curva_01.tenors_bd]})
        c = conferir_curva_di(curva_di_longa(self.sprd, DATA), {"curve": curve})
        self.assertLess(abs(c["max_diferenca"]), 1e-12)
        self.assertEqual(c["vertices_01"], len(curtos))
        self.assertGreater(c["ultimo_du_longa"], c["ultimo_du_01"])

    def test_sprd_mais_recente(self):
        _sprd(self.pasta, DATA - timedelta(days=3))
        self.assertEqual(sprd_mais_recente(self.pasta, DATA + timedelta(days=2)), (DATA, self.sprd))
        self.assertEqual(sprd_mais_recente(self.pasta, DATA - timedelta(days=1))[0], DATA - timedelta(days=3))
        with self.assertRaises(FileNotFoundError):
            sprd_mais_recente(self.pasta, DATA - timedelta(days=30))


@unittest.skipUnless(HAS_DEPS, "scipy, exchange_calendars ou lxml ausente")
class TestTermoEDoisRelogios(unittest.TestCase):
    def setUp(self):
        self.termo = TermoSPX.da_rodada(_objetos_spx()["forwards"], SPOT)

    def test_forward_r_e_q_nos_vencimentos_e_entre_eles(self):
        for dias in DIAS:
            t = dias / 365
            f = SPOT * math.exp((_r(t) - Q) * t)
            self.assertAlmostEqual(self.termo.forward(t) / f, 1.0, places=13)
            self.assertAlmostEqual(self.termo.taxa(t), _r(t), places=14)
            self.assertAlmostEqual(self.termo.dividendos(t), Q, places=13)
        t1, t2 = DIAS[4] / 365, DIAS[5] / 365
        meio = 0.5 * (t1 + t2)
        self.assertAlmostEqual(math.log(self.termo.forward(meio) / SPOT),
                               0.5 * (math.log(self.termo.forward(t1) / SPOT) + math.log(self.termo.forward(t2) / SPOT)),
                               places=14)
        # Fora dos vencimentos, a taxa ln(F/S)/T fica a da ponta, e o r fica plano.
        longe = 5.0
        ultimo = DIAS[-1] / 365
        self.assertAlmostEqual(math.log(self.termo.forward(longe) / SPOT) / longe,
                               math.log(self.termo.forward(ultimo) / SPOT) / ultimo, places=14)
        self.assertAlmostEqual(self.termo.taxa(longe), _r(ultimo), places=14)

    def test_no_prazo_do_coe_o_total_e_o_mesmo(self):
        converter = tempo_act365_b3(DATA, calendario=calendario_b3_longo())
        curva = CurvaNoPrazoDU(self.termo.taxa, converter)
        q = DividendosNoPrazoDU(self.termo.dividendos, converter)
        vol = VolNoPrazoDU(VOL_CAMBIO, converter)
        for du in (21, 252, 504, 700):
            tau, t = du / 252, converter(du / 252)
            self.assertAlmostEqual(curva.taxa_em(tau) * tau, self.termo.taxa(t) * t, places=14)
            self.assertAlmostEqual(curva.fator_desconto(tau), math.exp(-self.termo.taxa(t) * t), places=14)
            self.assertAlmostEqual(q(tau) * tau, self.termo.dividendos(t) * t, places=14)
            self.assertAlmostEqual(vol(tau) ** 2 * tau, VOL_CAMBIO ** 2 * t, places=14)
            self.assertAlmostEqual(curva.deslocar(1.0).taxa_em(tau) * tau - curva.taxa_em(tau) * tau, 1e-4 * t,
                                   places=14)


@unittest.skipUnless(HAS_DEPS, "scipy, exchange_calendars ou lxml ausente")
class TestEstadoSPX(unittest.TestCase):
    def setUp(self):
        self.objetos = _objetos_spx()
        self.estado = _estado(self.objetos)
        self.sup = self.estado.ativo("SPX").vol

    def test_superficie_reproduz_os_pontos_do_07(self):
        self.assertEqual(sum(len(v.removidos) + v.dentro_do_dinheiro for v in self.sup.vencimentos), 0)
        self.assertEqual(len(self.sup.vencimentos), len(DIAS))
        opcoes = self.objetos["options"]
        for i in range(0, len(opcoes), 17):
            o = opcoes.iloc[i]
            du = dias_uteis_b3(DATA, o["expiration"])
            vol, regra = self.sup.cotada(o["strike"], du / 252, t_sup=o["T"])
            self.assertAlmostEqual(vol, o["implied_vol"], places=12)
            self.assertEqual(regra, "interpolada")
        self.assertEqual([v.dias_uteis for v in self.sup.vencimentos],
                         [dias_uteis_b3(DATA, DATA + timedelta(days=d)) for d in DIAS])

    def test_moedas_cambio_e_correlacao(self):
        e = self.estado
        self.assertEqual(set(e.curvas), {"BRL", "USD"})
        self.assertEqual(e.ativo("SPX").moeda, "USD")
        self.assertEqual(e.correlacao("SPX", "USDBRL"), RHO)
        self.assertEqual(e.cambio("USDBRL").vol.vol_anual, VOL_CAMBIO)
        self.assertEqual(e.data, DATA)

    def test_datas_que_nao_combinam(self):
        with self.assertRaisesRegex(ValueError, "o Quanto é de"):
            estado_spx_brl(self.objetos, _quanto(DATA - timedelta(days=1)), _curva_brl(), data_b3=DATA)
        with self.assertRaisesRegex(ValueError, "posterior à da B3"):
            estado_spx_brl(self.objetos, _quanto(), _curva_brl(), data_b3=DATA - timedelta(days=1))
        sem = dict(self.objetos)
        del sem["forwards"]
        with self.assertRaisesRegex(ValueError, "forwards"):
            estado_spx_brl(sem, _quanto(), _curva_brl(), data_b3=DATA)


def _mc_na_medida_do_dolar(estado, ts, vol: float, caminhos: int = 400_000, semente: int = 7):
    """O valor em BRL do pacote de opções por um Monte Carlo conjunto do SPX e do câmbio na medida do dólar:
    V_BRL = X_0 · E^USD[e^(−r_USD·T) · payoff_BRL / X_T]. Não usa o ajuste −ρσσ: ele sai da covariância."""
    sup = estado.ativo("SPX").vol
    tau = ts.vencimento
    t = sup.tempo_superficie(tau)
    r_usd = estado.curva("USD").taxa_em(tau) * tau / t
    q = estado.ativo("SPX").dividendos_em(tau) * tau / t
    r_brl = -math.log(estado.curva("BRL").fator_desconto(tau)) / t
    rng = np.random.default_rng(semente)
    z1, z2 = rng.standard_normal((2, caminhos // 2))
    z1, z2 = np.concatenate([z1, -z1]), np.concatenate([z2, -z2])
    s_t = SPOT * np.exp((r_usd - q - 0.5 * vol**2) * t + vol * math.sqrt(t) * z1)
    w = RHO * z1 + math.sqrt(1 - RHO**2) * z2
    x_t = CAMBIO * np.exp((r_brl - r_usd + 0.5 * VOL_CAMBIO**2) * t + VOL_CAMBIO * math.sqrt(t) * w)
    amostra = CAMBIO * math.exp(-r_usd * t) * ts.payoff_opcoes({"SPX": s_t}) / x_t
    return float(amostra.mean()), float(amostra.std(ddof=1) / math.sqrt(len(amostra)))


@unittest.skipUnless(HAS_DEPS, "scipy, exchange_calendars ou lxml ausente")
class TestCOEQuanto(unittest.TestCase):
    def setUp(self):
        self.estado = _estado()

    def test_termsheet(self):
        ts = _ts()
        self.assertIn("COE SPX em reais (Quanto USDBRL)", ts.descricao())
        (peso, perna), = ts.opcoes().pernas
        self.assertAlmostEqual(peso, ts.quantidade, places=12)
        self.assertIsInstance(perna, CallSpread)
        self.assertEqual(perna.quanto, Quanto("USDBRL", cambio_fixo=1.0))
        retorno = np.array([0.8, 1.0, 1.1, 1.3, 1.6])
        self.assertTrue(np.allclose(ts.payoff_opcoes({"SPX": SPOT * retorno}),
                                    1e6 * np.minimum(np.maximum(retorno - 1, 0), 0.3)))
        self.assertTrue(np.allclose(COE(ts).payoff({"SPX": SPOT * retorno}),
                                    1e6 + 1e6 * np.minimum(np.maximum(retorno - 1, 0), 0.3)))
        with self.assertRaisesRegex(ValueError, "6 letras"):
            _ts(quanto="USD")
        self.assertEqual(replace(ts, cap=0.2).quanto, "USDBRL")
        self.assertIsNone(_ts(ativo="IBOV", quanto=None).quanto)

    def test_igual_a_formula_fechada_do_quanto_com_o_smile(self):
        ts = _ts()
        sup = self.estado.ativo("SPX").vol
        tau = ts.vencimento
        t = sup.tempo_superficie(tau)
        r_usd = self.estado.curva("USD").taxa_em(tau) * tau / t
        q = self.estado.ativo("SPX").dividendos_em(tau) * tau / t
        r_brl = -math.log(self.estado.curva("BRL").fator_desconto(tau)) / t
        referencia = 0.0
        for nivel, sinal in ((ts.nivel_strike, 1.0), (ts.nivel_cap, -1.0)):
            vol, _ = sup.cotada(nivel, tau, t_sup=t)
            m = QuantoMarket(spot=SPOT, rate_usd=r_usd, dividend_yield=q, vol_asset=vol, fx_spot=CAMBIO,
                             rate_brl=r_brl, vol_fx=VOL_CAMBIO, correlation=RHO)
            referencia += sinal * price_quanto_vanilla(m, nivel, t, fx_fixed=1.0)
        self.assertAlmostEqual(float(ts.opcoes().valor(self.estado)), ts.quantidade * referencia, delta=1e-6)

    def test_monte_carlo_na_medida_do_dolar(self):
        objetos = _objetos_spx(vol=lambda k, t: 0.20)
        estado, ts = _estado(objetos), _ts()
        valor = float(ts.opcoes().valor(estado))
        media, erro = _mc_na_medida_do_dolar(estado, ts, 0.20)
        self.assertLess(abs(valor - media), 4 * erro, (valor, media, erro))
        self.assertLess(erro / valor, 0.005)
        # Com correlação negativa, o drift do SPX em reais sobe, e a call spread vale mais que com correlação positiva.
        self.assertGreater(valor, float(ts.opcoes().valor(_estado(objetos, rho=0.4))))

    def test_gregas_e_dv01_por_moeda(self):
        ts = _ts()
        g = gregas(COE(ts), self.estado)
        self.assertEqual(set(g.dv01), {"BRL", "USD"})
        self.assertGreater(g.dv01["USD"], 0.0)   # r USD maior, forward maior, call mais cara
        self.assertLess(g.dv01["BRL"], 0.0)      # o título e o desconto das opções caem
        self.assertGreater(g.delta["SPX"], 0.0)
        vertices = dv01_por_vertice(COE(ts), self.estado, "BRL")
        self.assertAlmostEqual(sum(vertices.values()), g.dv01["BRL"], delta=1e-6 * abs(g.dv01["BRL"]) + 1e-6)
        self.assertGreater(max(vertices), 504)   # a curva longa passa do prazo do COE

    def test_solver_resolve_a_participacao_num_prazo_longo(self):
        sol = resolver(_ts(), self.estado, "participacao", margem_alvo=0.02, **CUSTOS)
        self.assertEqual(sol.situacao, "resolvido")
        self.assertEqual(sol.termsheet.quanto, "USDBRL")
        self.assertAlmostEqual(sol.decomposicao.margem / 1e6, 0.02, places=10)


@unittest.skipUnless(HAS_DEPS, "scipy, exchange_calendars ou lxml ausente")
class TestEstruturacaoSPX(unittest.TestCase):
    def test_bloco_quanto_relatorio_e_json(self):
        estado = _estado()
        est = estruturar(_ts(), estado, parametro="participacao", margem_alvo=0.02, **CUSTOS)
        q = est.quanto
        strike = next(v for v in est.vols if v.rotulo == "strike")
        self.assertEqual((q["par"], q["cambio"], q["vol_cambio"], q["correlacao"]), ("USDBRL", CAMBIO, VOL_CAMBIO, RHO))
        self.assertAlmostEqual(q["ajuste_drift"], -RHO * strike.vol * VOL_CAMBIO, places=15)
        t = q["t"]
        self.assertAlmostEqual(q["forward"], estado.ativo("SPX").vol.forward(504 / 252, t), places=9)
        termo = TermoSPX.da_rodada(_objetos_spx()["forwards"], SPOT)
        self.assertAlmostEqual(q["taxa_ativo"], termo.taxa(t), places=13)
        self.assertAlmostEqual(q["dividendos"], termo.dividendos(t), places=13)
        prov = {"validation_file": "VALIDATION_spx_superficie_x.json", "results_file": "RESULTS_spx_superficie_x.csv",
                "results_sha256": "a" * 64, "market_date": DATA.isoformat(), "validation_decision": "APROVADO",
                "validation_warn_count": 0, "quanto_file": "RESULTS_quanto_x.csv", "janela": "completo",
                "sprd_file": "SPRD261127.zip", "sprd_date": DATA.isoformat(), "curva_di_ultimo_du": 2200}
        texto = est.texto(proveniencia=prov)
        self.assertIn("Quanto (USDBRL): câmbio 5,3300 | vol do câmbio 15% | correlação SPX x câmbio -0,250", texto)
        self.assertIn("Câmbio e correlação: RESULTS_quanto_x.csv (janela completo) | curva DI: SPRD261127.zip", texto)
        self.assertIn("DV01 (juros em USD, paralelo):", texto)
        self.assertIn("COE SPX em reais (Quanto USDBRL)", texto)
        dados = json.loads(json.dumps(est.como_dict(), allow_nan=False))
        self.assertEqual(dados["schema_version"], 4)
        self.assertEqual(dados["termsheet"]["quanto"], "USDBRL")
        self.assertEqual(dados["mercado"]["quanto"]["par"], "USDBRL")
        self.assertIn("dv01[USD]", dados["gregas"]["COE"])
        self.assertEqual(dados["solver"]["situacao"], "resolvido")


@unittest.skipUnless(HAS_DEPS, "scipy, exchange_calendars ou lxml ausente")
class TestRodadasEmDisco(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pasta = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _rodada_spx(self, carimbo: str, objetos: dict) -> None:
        results = self.pasta / f"RESULTS_spx_superficie_{carimbo}.csv"
        write_bundle(results, objetos)
        validacao = {"schema_version": 1, "results_file": results.name,
                     "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest(),
                     "market_date": str(objetos["metadata"]["market_date"]), "decision": "APROVADO",
                     "approved_for_risk": True, "fail_count": 0, "warn_count": 0, "warnings": []}
        (self.pasta / f"VALIDATION_spx_superficie_{carimbo}.json").write_text(json.dumps(validacao), encoding="utf-8")

    def _quanto(self, carimbo: str, data: date, rho: float = RHO) -> None:
        write_bundle(self.pasta / f"RESULTS_quanto_{carimbo}.csv",
                     {"metadata": {"market_date": data, "X0": CAMBIO, "vol_fx": VOL_CAMBIO, "rho": rho,
                                   "janela_rho": "completo", "ptax_source": "SGS"}})

    def test_da_rodada_aprovada_ao_estado(self):
        self._rodada_spx("20261128_100500", _objetos_spx())
        self._quanto("20261128_101000", DATA, rho=-0.3)
        self._quanto("20261128_090000", DATA, rho=-0.1)                       # mais antigo da mesma data
        self._quanto("20261129_101000", DATA + timedelta(days=1), rho=0.9)   # mais novo, outra data
        rodada = ultima_rodada_aprovada(self.pasta, "spx_superficie")
        self.assertEqual(rodada.data_mercado, DATA)
        quanto = insumos_quanto(self.pasta, rodada.data_mercado)
        self.assertEqual((quanto.arquivo.name, quanto.correlacao, quanto.janela, quanto.fonte_cambio),
                         ("RESULTS_quanto_20261128_101000.csv", -0.3, "completo", "SGS"))
        self.assertEqual(quanto.proveniencia()["quanto_sha256"],
                         hashlib.sha256(quanto.arquivo.read_bytes()).hexdigest())
        estado = estado_spx_brl(rodada, quanto, _curva_brl(), data_b3=DATA, spread_emissor_bp=100.0)
        direto = _estado(rho=-0.3)
        ts = _ts()
        # O CSV grava os números com 10 algarismos (to_json do pandas): a diferença fica na 12ª casa relativa.
        self.assertAlmostEqual(float(COE(ts).valor(estado)) / float(COE(ts).valor(direto)), 1.0, places=10)

    def test_quanto_ausente_ou_de_outra_data(self):
        self._quanto("20261129_101000", DATA + timedelta(days=1))
        with self.assertRaisesRegex(RuntimeError, "Nenhum RESULTS_quanto"):
            insumos_quanto(self.pasta, DATA)
        with self.assertRaisesRegex(RuntimeError, "é de 2026-11-28"):
            insumos_quanto(self.pasta, DATA, arquivo="RESULTS_quanto_20261129_101000.csv")


if __name__ == "__main__":
    unittest.main()
