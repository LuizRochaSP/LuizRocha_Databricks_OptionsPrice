"""VaR e ES por reprecificação completa (B1 do plano de COE): `ibov_barrier.risco.cenarios` e `risco.var`.

Os testes do plano:
- os cenários são os mesmos do delta-gamma do notebook 03, e o delta-gamma daqui dá os mesmos números;
- vanilla com resposta exata: a call cresce com o spot, então o VaR de 99% é V_0 − V(S_1%);
- longe da barreira, a reprecificação e o delta-gamma ficam próximos; perto dela, o toque dentro do horizonte aparece;
- ES ≥ VaR e reprodutibilidade com a mesma semente.
E mais: a probabilidade de toque da ponte browniana integrada nos cenários dá a fórmula fechada do primeiro toque, a
grade com PCHIP reproduz o Monte Carlo, o knock-in tocado vira a vanilla, e o COE é avaliado direto.
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.test_produtos_rodada import HAS_DEPS, SPOT, _gravar_rodada

if HAS_DEPS:
    from scipy.stats import norm

    from ibov_barrier.analytical import price_down_and_out_call_analytical
    from ibov_barrier.coe import COE, Participacao
    from ibov_barrier.produtos import EstadoMercado, estado_ibov, ultima_rodada_aprovada
    from ibov_barrier.produtos.adaptadores import BarreiraSimples, OneTouch, Vanilla
    from ibov_barrier.risco import (cenarios_spot, comparar, probabilidade_de_toque, valores_nos_cenarios,
                                    var_delta_gamma, var_es, var_reprecificacao)
    from ibov_barrier.risco.var import _com_toque
    from ibov_barrier.risk import RiskConfig, delta_gamma_var_es

S0, TAXA, VOL = 100.0, 0.10, 0.20


def _estado(spot=S0, vol=VOL):
    return EstadoMercado.simples(spot, TAXA, vol, 0.0)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestCenariosEDeltaGamma(unittest.TestCase):
    def test_mesmos_cenarios_e_numeros_do_notebook_03(self):
        delta, gamma = 0.62, 0.018
        cen = cenarios_spot("IBOV", S0, VOL)
        antigo = delta_gamma_var_es(spot=S0, volatility=VOL, delta=delta, gamma=gamma, config=RiskConfig())
        novo = var_delta_gamma(delta, gamma, cen)
        self.assertEqual(novo.var, antigo["var"])
        self.assertEqual(novo.es, antigo["expected_shortfall"])
        self.assertEqual(novo.pnl_medio, antigo["pnl_mean"])
        self.assertEqual(novo.pnl_desvio, antigo["pnl_std"])
        self.assertEqual(cen.n, 100_000)

    def test_validacoes(self):
        with self.assertRaises(ValueError):
            cenarios_spot("IBOV", -1.0, VOL)
        with self.assertRaises(ValueError):
            cenarios_spot("IBOV", S0, VOL, horizonte_du=0)
        with self.assertRaises(ValueError):
            var_es(np.array([1.0, 2.0]), 1.5)
        with self.assertRaises(ValueError):
            var_delta_gamma(float("nan"), 0.0, cenarios_spot("IBOV", S0, VOL, n=10))
        self.assertIn("100,000 cenários de spot do IBOV", cenarios_spot("IBOV", S0, VOL).descricao())


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestReprecificacao(unittest.TestCase):
    def test_vanilla_resposta_exata(self):
        call = Vanilla(ativo="IBOV", strike=100.0, vencimento=0.5)
        cen = cenarios_spot("IBOV", S0, VOL)
        r = var_reprecificacao(call, _estado(), cen)
        self.assertTrue(r.avaliacao.startswith("direta"))
        v0 = float(call.valor(_estado()))
        self.assertAlmostEqual(r.valor_base, v0, places=12)
        # Quantil teórico de 1% do spot: VaR = V_0 − V(S_1%), dentro do erro do quantil (~0,5% com 100 mil).
        h = 1 / 252
        s_1pct = S0 * math.exp(-0.5 * VOL**2 * h + VOL * math.sqrt(h) * norm.ppf(0.01))
        exato = v0 - float(call.valor(_estado(s_1pct)))
        self.assertLess(abs(r.var / exato - 1.0), 0.02)
        # Com o quantil empírico dos próprios cenários, a conta fecha quase exata (a call é monótona).
        empirico = v0 - float(call.valor(_estado(float(np.quantile(cen.spots, 0.01)))))
        self.assertLess(abs(r.var / empirico - 1.0), 1e-4)
        self.assertGreaterEqual(r.es, r.var)

    def test_reprodutivel_com_a_mesma_semente(self):
        call = Vanilla(ativo="IBOV", strike=95.0, vencimento=0.25, tipo="put")
        a = var_reprecificacao(call, _estado(), cenarios_spot("IBOV", S0, VOL, n=20_000, seed=7))
        b = var_reprecificacao(call, _estado(), cenarios_spot("IBOV", S0, VOL, n=20_000, seed=7))
        c = var_reprecificacao(call, _estado(), cenarios_spot("IBOV", S0, VOL, n=20_000, seed=8))
        self.assertEqual((a.var, a.es), (b.var, b.es))
        self.assertNotEqual(a.var, c.var)
        self.assertGreaterEqual(a.es, a.var)
        self.assertEqual(set(a.como_dict()), {"metodo", "confianca", "var", "expected_shortfall", "pnl_mean",
                                              "pnl_std", "valor_base", "scenarios", "avaliacao", "toques_barreira"})

    def test_estado_e_cenarios_precisam_bater(self):
        call = Vanilla(ativo="IBOV", strike=100.0, vencimento=0.5)
        with self.assertRaises(ValueError):
            var_reprecificacao(call, _estado(101.0), cenarios_spot("IBOV", S0, VOL, n=100))

    def test_grade_pchip_reproduz_o_monte_carlo(self):
        doc = BarreiraSimples(ativo="IBOV", strike=100.0, barreira=80.0, vencimento=0.5, caminhos=4_000, passos=40)
        cen = cenarios_spot("IBOV", S0, VOL, n=5_000)
        valores, base, avaliacao = valores_nos_cenarios(doc, _estado(), cen, pontos_grade=31)
        self.assertIn("PCHIP", avaliacao)
        self.assertAlmostEqual(base, float(doc.valor(_estado())), places=10)  # o spot base é nó da grade
        for i in np.random.default_rng(3).choice(cen.n, 5, replace=False):
            direto = float(doc.valor(_estado(float(cen.spots[i]))))
            self.assertLess(abs(valores[i] - direto), 2e-3 * direto)

    def test_longe_da_barreira_perto_do_delta_gamma(self):
        doc = BarreiraSimples(ativo="IBOV", strike=100.0, barreira=60.0, vencimento=0.5, caminhos=20_000, passos=50)
        cen = cenarios_spot("IBOV", S0, VOL, n=20_000)
        tabela, cheio, taylor = comparar(doc, _estado(), cen, pontos_grade=25)
        self.assertEqual(cheio.toques, 0)
        self.assertLess(abs(tabela.attrs["diferenca_var_relativa"]), 0.03)
        self.assertEqual(tabela["metodo"].tolist(), ["reprecificacao", "delta_gamma"])
        # A referência analítica (monitoramento contínuo) também fica perto: o VaR de 1 dia é quase o delta.
        analitico = [price_down_and_out_call_analytical(s, 100.0, 60.0, 0.5, TAXA, 0.0, VOL)
                     for s in (S0, float(np.quantile(cen.spots, 0.01)))]
        self.assertLess(abs(cheio.var / (analitico[0] - analitico[1]) - 1.0), 0.03)

    def test_perto_da_barreira_o_toque_pesa(self):
        doc = BarreiraSimples(ativo="IBOV", strike=95.0, barreira=98.0, vencimento=0.5, caminhos=4_000, passos=40)
        cen = cenarios_spot("IBOV", S0, 0.30, n=20_000)
        tabela, cheio, taylor = comparar(doc, _estado(vol=0.30), cen, pontos_grade=25)
        self.assertGreater(cheio.toques, 0)
        self.assertIn("ponte browniana", cheio.avaliacao)
        # Nocauteada, a opção vale o rebate (zero): a perda máxima é o valor inteiro, e o VaR não passa dele.
        self.assertAlmostEqual(cheio.pnl.min(), -cheio.valor_base, places=8)
        self.assertLessEqual(cheio.var, cheio.valor_base + 1e-9)
        # O delta-gamma estende a reta além da barreira e mostra uma perda maior que o valor da opção: impossível.
        self.assertGreater(taylor.var, cheio.valor_base)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestToqueDaBarreira(unittest.TestCase):
    def test_probabilidade_integrada_da_a_formula_do_primeiro_toque(self):
        # P(min S ≤ H em h) = N((ln(H/S0) − νh)/(σ√h)) + (H/S0)^(2ν/σ²) · N((ln(H/S0) + νh)/(σ√h)), ν = μ − σ²/2.
        h_du, vol, barreira = 5, 0.35, 97.0
        cen = cenarios_spot("IBOV", S0, vol, horizonte_du=h_du, n=200_000)
        p = probabilidade_de_toque(barreira, "down", cen)
        h = h_du / 252
        nu, x = -0.5 * vol**2, math.log(barreira / S0)
        fechada = (norm.cdf((x - nu * h) / (vol * math.sqrt(h)))
                   + (barreira / S0) ** (2 * nu / vol**2) * norm.cdf((x + nu * h) / (vol * math.sqrt(h))))
        self.assertLess(abs(p.mean() - fechada), 0.003)
        self.assertTrue(np.all(p[cen.spots <= barreira] == 1.0))
        alta = probabilidade_de_toque(103.0, "up", cen)
        self.assertTrue(np.all(alta[cen.spots >= 103.0] == 1.0))
        self.assertTrue(np.all((alta >= 0) & (alta <= 1)))
        with self.assertRaises(ValueError):
            probabilidade_de_toque(101.0, "down", cen)

    def test_knock_in_tocado_vira_vanilla(self):
        dic = BarreiraSimples(ativo="IBOV", strike=100.0, barreira=98.0, vencimento=0.5, knock="in",
                              caminhos=2_000, passos=20)
        cen = cenarios_spot("IBOV", S0, 0.30, n=5_000)
        valores, toques = _com_toque(dic, _estado(vol=0.30), cen, np.zeros(cen.n))
        self.assertGreater(toques, 0)
        tocados = valores > 0
        vanilla = Vanilla(ativo="IBOV", strike=100.0, vencimento=0.5)
        esperado = vanilla.valor(_estado(vol=0.30).com_spot("IBOV", cen.spots[tocados]))
        np.testing.assert_allclose(valores[tocados], esperado, rtol=1e-12)

    def test_carteira_com_barreira_e_toques_ficam_para_a_fase_c(self):
        doc = BarreiraSimples(ativo="IBOV", strike=100.0, barreira=80.0, vencimento=0.5, caminhos=500, passos=10)
        cen = cenarios_spot("IBOV", S0, VOL, n=200)
        with self.assertRaises(NotImplementedError):
            var_reprecificacao(doc + Vanilla(ativo="IBOV", strike=100.0, vencimento=0.5), _estado(), cen,
                               pontos_grade=7)
        toque = OneTouch(ativo="IBOV", barreira=90.0, vencimento=0.5, direcao="down", pagamento=10.0,
                         caminhos=500, passos=10)
        with self.assertRaises(NotImplementedError):
            var_reprecificacao(toque, _estado(), cen, pontos_grade=7)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestCOE(unittest.TestCase):
    def test_coe_avaliado_direto_e_perto_do_delta_gamma(self):
        with tempfile.TemporaryDirectory() as tmp:
            _gravar_rodada(Path(tmp), "20261124_190000")
            estado = estado_ibov(ultima_rodada_aprovada(tmp), spread_emissor_bp=100.0)
        coe = COE(Participacao(ativo="IBOV", nivel_inicial=SPOT, vencimento=0.75, nominal=1_000_000.0,
                               participacao=1.0, cap=0.2))
        cen = cenarios_spot("IBOV", SPOT, 0.22, n=50_000)
        tabela, cheio, taylor = comparar(coe, estado, cen)
        self.assertTrue(cheio.avaliacao.startswith("direta"))
        self.assertAlmostEqual(cheio.valor_base, float(coe.valor(estado)), places=6)
        self.assertLess(abs(tabela.attrs["diferenca_var_relativa"]), 0.02)
        self.assertGreater(cheio.var, 0.0)



@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestNotebook03(unittest.TestCase):
    NOTEBOOK = Path(__file__).resolve().parents[1] / "databricks" / "rotinas" / "03_analise_risco.py"

    def test_contrato_de_referencia_repete_o_var_do_03(self):
        # A conta da célula nova do 03: o delta-gamma nos cenários do B1 repete o VaR de sempre, e a reprecificação
        # da call down-and-out sai na mesma tabela.
        from ibov_barrier.pricing import BarrierContract, MarketData
        from ibov_barrier.risco import var_contrato_referencia
        from ibov_barrier.risk import calculate_risk_metrics

        market = MarketData(spot=178_348.24, rate=0.1281, dividend_yield=0.0052, volatility=0.2223)
        contract = BarrierContract(strike=155_000.0, barrier=140_000.0, maturity=0.5)
        sim = dict(paths=20_000, steps=50, seed=42, monitoring="brownian_bridge")
        config = RiskConfig(scenarios=20_000)
        risco = calculate_risk_metrics(market, contract, config=config, **sim)
        bloco, cheio, taylor = var_contrato_referencia(market, contract, delta=risco.delta, gamma=risco.gamma,
                                                       scenarios=20_000, **sim)
        self.assertEqual(taylor.var, risco.var)
        self.assertEqual(taylor.es, risco.expected_shortfall)
        self.assertEqual(cheio.toques, 0)  # a barreira está 21% abaixo: um dia não chega lá
        # A resposta exata (Reiner-Rubinstein, monitoramento contínuo): a call down-and-out cresce com o spot, então
        # VaR = V_0 − V(S_1%). A reprecificação fica a 1% dela. O delta-gamma também, desde o B3: o gamma do 03 usa
        # um choque de 1% do spot. Com o choque antigo de 0,1%, o gamma era ruído e o delta-gamma ficava 12% acima.
        s_1pct = float(np.quantile(cenarios_spot("IBOV", market.spot, market.volatility, n=20_000).spots, 0.01))
        exato = (price_down_and_out_call_analytical(market.spot, 155_000.0, 140_000.0, 0.5, 0.1281, 0.0052, 0.2223)
                 - price_down_and_out_call_analytical(s_1pct, 155_000.0, 140_000.0, 0.5, 0.1281, 0.0052, 0.2223))
        self.assertLess(abs(cheio.var / exato - 1.0), 0.01)
        self.assertLess(abs(taylor.var / exato - 1.0), 0.03)
        self.assertEqual(set(bloco), {"cenarios", "delta_gamma", "reprecificacao", "diferenca_var",
                                      "diferenca_var_relativa"})
        self.assertEqual(bloco["reprecificacao"]["metodo"], "reprecificacao")

    def _celula(self) -> str:
        fonte = self.NOTEBOOK.read_text(encoding="utf-8")
        inicio = fonte.index("# DBTITLE 1,VaR por reprecificação completa")
        return fonte[inicio:fonte.index("# COMMAND ----------", inicio)]

    def test_falha_na_reprecificacao_nao_derruba_o_risk_com_o_padrao(self):
        from unittest import mock

        import pandas as pd

        from ibov_barrier.pricing import BarrierContract, MarketData
        from ibov_barrier.risk import RiskResult

        risco = RiskResult(price=1.0, delta=0.9, gamma=1e-6, vega_1pct=1.0, theta_1day=-1.0, rho_1pct=1.0, dv01=0.1,
                           rate_convexity_1bp=0.0, var=10.0, expected_shortfall=12.0, pnl_mean=0.0, pnl_std=4.0,
                           horizon_days=1, confidence_level=0.99, scenarios=100, seed=42, methodology="delta-gamma")
        base = dict(market=MarketData(spot=100.0, rate=0.1, dividend_yield=0.0, volatility=0.2),
                    contract=BarrierContract(strike=100.0, barrier=80.0, maturity=0.5), risk_result=risco,
                    simulation={"paths": 100, "steps": 5, "seed": 42, "monitoring": "brownian_bridge"},
                    RISK_HORIZON_DAYS=1, RISK_CONFIDENCE_LEVEL=0.99, RISK_SCENARIOS=100, RISK_SEED=42,
                    RISK_ANNUAL_DRIFT=0.0, ATIVO="ibov", pd=pd, display=lambda *a, **k: None)
        with mock.patch("ibov_barrier.risco.var_contrato_referencia", side_effect=RuntimeError("grade sem pontos")):
            padrao = dict(base, METODO_VAR="delta_gamma")
            exec(compile(self._celula(), "03_celula", "exec"), padrao)
            self.assertEqual(padrao["var_comparacao"], {"erro": "RuntimeError: grade sem pontos"})
            self.assertIs(padrao["risk_result"], risco)  # o VaR de sempre segue
            with self.assertRaises(RuntimeError):
                exec(compile(self._celula(), "03_celula", "exec"), dict(base, METODO_VAR="reprecificacao"))

    def test_celula_com_reprecificacao_troca_o_var_de_metrics(self):
        import pandas as pd

        from ibov_barrier.pricing import BarrierContract, MarketData
        from ibov_barrier.risk import calculate_risk_metrics

        market = MarketData(spot=100.0, rate=0.1, dividend_yield=0.0, volatility=0.2)
        contract = BarrierContract(strike=100.0, barrier=80.0, maturity=0.5)
        simulation = {"paths": 2_000, "steps": 20, "seed": 42, "monitoring": "brownian_bridge"}
        risco = calculate_risk_metrics(market, contract, config=RiskConfig(scenarios=5_000), **simulation)
        espaco = dict(market=market, contract=contract, risk_result=risco, simulation=simulation, RISK_HORIZON_DAYS=1,
                      RISK_CONFIDENCE_LEVEL=0.99, RISK_SCENARIOS=5_000, RISK_SEED=42, RISK_ANNUAL_DRIFT=0.0,
                      ATIVO="ibov", METODO_VAR="reprecificacao", pd=pd, display=lambda *a, **k: None)
        exec(compile(self._celula(), "03_celula", "exec"), espaco)
        self.assertEqual(espaco["risk_result"].var, espaco["var_cheio"].var)
        self.assertTrue(espaco["risk_result"].methodology.startswith("reprecificação completa: "))
        self.assertEqual(espaco["var_comparacao"]["delta_gamma"]["var"], risco.var)

    def test_widget_e_campos_aditivos(self):
        fonte = self.NOTEBOOK.read_text(encoding="utf-8")
        self.assertIn('dbutils.widgets.dropdown("metodo_var", "delta_gamma", ["delta_gamma", "reprecificacao"]',
                      fonte)
        self.assertIn("var_contrato_referencia(", fonte)
        self.assertIn('"var_comparacao": var_comparacao', fonte)
        self.assertIn('"metodo_var": METODO_VAR', fonte)
        self.assertIn('"metrics": asdict(risk_result)', fonte)  # o campo de sempre continua lá


if __name__ == "__main__":
    unittest.main()
