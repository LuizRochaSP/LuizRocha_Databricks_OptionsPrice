"""Testes do tubarão, do cupom digital e do intervalo (etapa C4 do plano de COE).

"Mesmo número": o pacote de opções de cada termsheet vale exatamente o pricer original (`price_single_barrier`,
`_bs_digital`, `price_one_touch`, `price_no_touch`, `price_double_no_touch`, `range_accrual_analytical`) chamado com o
spot, a taxa, os dividendos e a vol no nível do adaptador, vezes a quantidade do termsheet.

Referências independentes:
- **Tubarão contínuo:** Reiner-Rubinstein (`single_barrier_out_analytical`) mais o rebate × P(tocar) em fórmula
  fechada, dentro de 4 erros-padrão.
- **Tubarão diário:** Monte Carlo independente, com outro gerador e o payoff escrito caminho a caminho.
- **Tubarão no vencimento:** integral do payoff contra a densidade lognormal (quadratura).
- **Cupom de toque:** probabilidade de toque em fórmula fechada (princípio da reflexão).
- **Intervalo sem toque:** série de Fourier da dupla no-touch. **Acumulado:** Monte Carlo do `price_range_accrual`.
- **S&P 500 em reais:** o mesmo pricer com `quanto_market_data`, a conta do Desk.

Solver: os parâmetros declarados lineares resolvem pela solução direta (o solver confere a margem no alvo e recusa se
não for afim); a barreira e o nível, nas variantes com fórmula fechada, pela busca de raiz.
"""
from __future__ import annotations

import unittest
from dataclasses import replace
from math import exp, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from ibov_barrier.analytical import _bs_digital
from ibov_barrier.coe import COE, CupomDigital, Intervalo, Tubarao, resolver
from ibov_barrier.pricing import BarrierContract, MarketData
from ibov_barrier.pricing_double import single_barrier_out_analytical
from ibov_barrier.pricing_extensions import (
    barrier_hit_probability_analytical,
    double_no_touch_probability_analytical,
    price_double_no_touch,
    price_no_touch,
    price_one_touch,
    price_range_accrual,
    price_single_barrier,
    range_accrual_analytical,
)
from ibov_barrier.pricing_quanto import QuantoMarket, quanto_market_data
from ibov_barrier.produtos import CurvaPlana, EstadoMercado, MercadoAtivo, MercadoCambio

S0 = 130_000.0
R = log(1.14)
Q = 0.04
NOMINAL = 1_000.0
MC = dict(caminhos=4_000, semente=7)
CUSTOS = dict(custo_distribuicao=0.03, custo_operacional=0.005, reservas=0.005)


def _sorriso(k, t):
    """Vol que depende do strike: confere em que nível cada adaptador lê a vol."""
    return max(0.20 + 0.25 * (1.0 - k / S0), 0.10) + 0.01 * min(t, 3.0)


def _estado(vol=_sorriso, spot=S0) -> EstadoMercado:
    return EstadoMercado(ativos={"IBOV": MercadoAtivo(spot=spot, vol=vol, dividendos=Q)},
                         curvas={"BRL": CurvaPlana(R)}, spread_emissor_bp=120.0)


def _md(vol, spot=S0) -> MarketData:
    return MarketData(spot=spot, rate=R, dividend_yield=Q, volatility=vol)


def _mc_pricer(ts) -> dict:
    """Os argumentos de simulação que o termsheet passa ao adaptador, na grafia do pricer."""
    k = ts._kwargs_mc()
    return dict(paths=k["caminhos"], steps=k["passos"], seed=k["semente"], monitoring=k["monitoramento"])


def _perna_mc(ts):
    """(peso, produto) da única perna de Monte Carlo do pacote."""
    (peso, produto), = ts.opcoes().pernas
    return peso, produto


def _dentro(caso, valor, referencia, erro, sigmas=4.0):
    caso.assertLessEqual(abs(valor - referencia), sigmas * erro + 1e-9,
                         f"{valor:.6f} contra {referencia:.6f} (erro-padrão {erro:.6f})")


# ------------------------------------------------------------------------------------------------ quanto

SPX0, FX, VOL_FX, RHO = 7_000.0, 5.35, 0.16, -0.3
R_USD, R_BRL, Q_SPX, VOL_SPX = 0.042, 0.138, 0.013, 0.17


def _estado_quanto() -> EstadoMercado:
    return EstadoMercado(
        ativos={"SPX": MercadoAtivo(spot=SPX0, vol=VOL_SPX, dividendos=Q_SPX, moeda="USD")},
        curvas={"USD": CurvaPlana(R_USD), "BRL": CurvaPlana(R_BRL)},
        cambios={"USDBRL": MercadoCambio(spot=FX, vol=VOL_FX)},
        correlacoes={("SPX", "USDBRL"): RHO}, spread_emissor_bp=120.0)


def _md_quanto() -> MarketData:
    return quanto_market_data(QuantoMarket(spot=SPX0, rate_usd=R_USD, dividend_yield=Q_SPX, vol_asset=VOL_SPX,
                                           fx_spot=FX, rate_brl=R_BRL, vol_fx=VOL_FX, correlation=RHO))


# ----------------------------------------------------------------------------------------------- tubarão

def _tubarao(**campos) -> Tubarao:
    base = dict(ativo="IBOV", nivel_inicial=S0, vencimento=1.0, nominal=NOMINAL, barreira=1.3, participacao=0.9,
                strike=1.0, rebate=0.08, **MC)
    base.update(campos)
    return Tubarao(**base)


class TestTubarao(unittest.TestCase):
    def test_mesmo_numero_com_barreira_durante_o_prazo(self):
        estado = _estado()
        for observacao in ("diaria", "continua"):
            for strike, rebate in ((1.0, 0.08), (1.05, 0.0)):
                with self.subTest(observacao=observacao, strike=strike, rebate=rebate):
                    ts = _tubarao(observacao=observacao, strike=strike, rebate=rebate)
                    k, h = strike * S0, 1.3 * S0
                    esperado = price_single_barrier(
                        _md(_sorriso(k, 1.0)), BarrierContract(k, h, 1.0), option_type="call", direction="up",
                        knock="out", rebate=rebate * S0 / 0.9, **_mc_pricer(ts))
                    self.assertAlmostEqual(COE(ts).opcoes().valor(estado), ts.quantidade * esperado.price,
                                           delta=1e-12 * NOMINAL)

    def test_passos_da_simulacao(self):
        diaria = _tubarao(vencimento=2.0)._kwargs_mc()
        continua = _tubarao(vencimento=2.0, observacao="continua")._kwargs_mc()
        self.assertEqual((diaria["passos"], diaria["monitoramento"]), (504, "discrete"))
        self.assertEqual((continua["passos"], continua["monitoramento"]), (101, "brownian_bridge"))

    def test_continua_contra_reiner_rubinstein_mais_rebate(self):
        vol = 0.24
        ts = _tubarao(observacao="continua", caminhos=80_000, semente=11)
        peso, uoc = _perna_mc(ts)
        res = uoc.resultado(_estado(vol=vol))
        k, h = S0, 1.3 * S0
        call = single_barrier_out_analytical(S0, k, h, 1.0, R, Q, vol, option_type="call", direction="up")
        toque = barrier_hit_probability_analytical(S0, h, 1.0, R, Q, vol)
        referencia = ts.quantidade * call + NOMINAL * ts.rebate * exp(-R) * toque
        _dentro(self, peso * res.price, referencia, peso * res.standard_error)

    def test_diaria_contra_monte_carlo_independente(self):
        vol, du = 0.24, 252
        ts = _tubarao(caminhos=60_000, semente=13)
        peso, uoc = _perna_mc(ts)
        res = uoc.resultado(_estado(vol=vol))
        # Outro gerador, passos diários e o payoff caminho a caminho.
        rng = np.random.Generator(np.random.PCG64(2026))
        dt = 1.0 / du
        log_s = np.log(S0) + np.cumsum((R - Q - 0.5 * vol**2) * dt + vol * sqrt(dt)
                                       * rng.standard_normal((60_000, du)), axis=1)
        tocou = (log_s >= np.log(1.3 * S0)).any(axis=1)
        final = np.exp(log_s[:, -1]) / S0
        pago = np.where(tocou, ts.rebate, ts.participacao * np.maximum(final - 1.0, 0.0)) * NOMINAL * exp(-R)
        erro = sqrt((peso * res.standard_error) ** 2 + pago.var(ddof=1) / pago.size)
        _dentro(self, peso * res.price, pago.mean(), erro)

    def test_vencimento_contra_integral_do_payoff(self):
        vol = 0.24
        ts = _tubarao(observacao="vencimento", vencimento=1.5)
        valor = COE(ts).opcoes().valor(_estado(vol=vol))
        t = 1.5
        media, desvio = log(S0) + (R - Q - 0.5 * vol**2) * t, vol * sqrt(t)

        def integrando(z):
            s = np.exp(media + desvio * z)
            return float(ts.payoff_opcoes({"IBOV": np.array([s])})[0]) * norm.pdf(z)

        corte = (log(1.3 * S0) - media) / desvio
        integral = quad(integrando, -12, corte, limit=200)[0] + quad(integrando, corte, 12, limit=200)[0]
        self.assertAlmostEqual(valor, exp(-R * t) * integral, delta=1e-7 * NOMINAL)

    def test_vencimento_pernas_reproduzem_o_payoff(self):
        ts = _tubarao(observacao="vencimento")
        finais = {"IBOV": S0 * np.array([0.5, 0.99, 1.0, 1.1, 1.29, 1.31, 2.0])}
        np.testing.assert_allclose(COE(ts).opcoes().payoff(finais), ts.payoff_opcoes(finais), atol=1e-9)
        np.testing.assert_allclose(COE(ts).payoff(finais), NOMINAL + ts.payoff_opcoes(finais))

    def test_quanto_igual_ao_desk(self):
        ts = _tubarao(ativo="SPX", nivel_inicial=SPX0, quanto="USDBRL")
        esperado = price_single_barrier(_md_quanto(), BarrierContract(SPX0, 1.3 * SPX0, 1.0), option_type="call",
                                        direction="up", knock="out", rebate=0.08 * SPX0 / 0.9, **_mc_pricer(ts))
        self.assertAlmostEqual(COE(ts).opcoes().valor(_estado_quanto()), ts.quantidade * esperado.price,
                               delta=1e-12 * NOMINAL)

    def test_propriedades(self):
        estado = _estado()
        base = COE(_tubarao()).opcoes().valor(estado)
        self.assertGreater(COE(_tubarao(rebate=0.15)).opcoes().valor(estado), base)
        self.assertGreater(COE(_tubarao(rebate=0.0, barreira=1.5)).opcoes().valor(estado),
                           COE(_tubarao(rebate=0.0)).opcoes().valor(estado))
        # Observar a barreira só no fechamento mata menos caminhos do que observar a qualquer momento.
        sem_rebate = dict(rebate=0.0, caminhos=20_000)
        self.assertGreater(COE(_tubarao(**sem_rebate)).opcoes().valor(estado),
                           COE(_tubarao(observacao="continua", **sem_rebate)).opcoes().valor(estado))
        ev = estado.com_spot("IBOV", np.array([120_000.0, 140_000.0]))
        coe = COE(_tubarao())
        np.testing.assert_allclose(coe.valor(ev), [coe.valor(c) for c in ev.cenarios()], rtol=1e-12)
        self.assertAlmostEqual(_tubarao(barreira=1.3, participacao=0.9, rebate=0.08).pagamento_maximo, 1.27)

    def test_solver(self):
        estado = _estado()
        for parametro in ("participacao", "rebate", "protecao"):
            with self.subTest(parametro=parametro):
                sol = resolver(_tubarao(), estado, parametro, margem_alvo=0.04, **CUSTOS)
                self.assertEqual((sol.situacao, sol.metodo), ("resolvido", "direto"))
                self.assertAlmostEqual(sol.margem, 0.04, places=9)
        sol = resolver(_tubarao(observacao="vencimento", rebate=0.0), estado, "barreira", margem_alvo=0.06,
                       **CUSTOS)
        self.assertEqual((sol.situacao, sol.metodo), ("resolvido", "raiz"))
        self.assertNotIn("barreira", _tubarao().parametros_livres())

    def test_payoff_e_validacao(self):
        with self.assertRaisesRegex(TypeError, "trajetória"):
            COE(_tubarao()).payoff({"IBOV": np.array([S0])})
        self.assertEqual([o.tipo for o in _tubarao().observacoes()], ["barreira_diaria", "vencimento"])
        self.assertIn("barreira 130% (observação diária)", _tubarao().descricao())
        for campos in (dict(barreira=1.0), dict(barreira=1.2, strike=1.25), dict(participacao=0.0),
                       dict(observacao="semanal"), dict(rebate=-0.1), dict(caminhos=1)):
            with self.subTest(campos=campos), self.assertRaises(ValueError):
                _tubarao(**campos)


# ----------------------------------------------------------------------------------------- cupom digital

def _cupom(**campos) -> CupomDigital:
    base = dict(ativo="IBOV", nivel_inicial=S0, vencimento=1.0, nominal=NOMINAL, nivel=1.0, cupom=0.12, **MC)
    base.update(campos)
    return CupomDigital(**base)


class TestCupomDigital(unittest.TestCase):
    def test_vencimento_mesmo_numero(self):
        estado = _estado()
        for direcao, nivel in (("alta", 1.0), ("alta", 1.1), ("baixa", 0.9)):
            with self.subTest(direcao=direcao, nivel=nivel):
                k = nivel * S0
                call = _bs_digital(S0, k, 1.0, R, Q, _sorriso(k, 1.0))
                esperado = call if direcao == "alta" else exp(-R) - call
                ts = _cupom(nivel=nivel, direcao=direcao)
                self.assertAlmostEqual(COE(ts).opcoes().valor(estado), NOMINAL * 0.12 * esperado,
                                       delta=1e-12 * NOMINAL)

    def test_toques_mesmo_numero(self):
        estado = _estado()
        casos = (("toque", "alta", 1.2, price_one_touch, "up"), ("sem_toque", "baixa", 0.8, price_no_touch, "down"))
        for observacao in ("diaria", "continua"):
            for evento, direcao, nivel, pricer, sentido in casos:
                with self.subTest(observacao=observacao, evento=evento):
                    ts = _cupom(evento=evento, direcao=direcao, nivel=nivel, observacao=observacao)
                    h = nivel * S0
                    esperado = pricer(_md(_sorriso(h, 1.0)), BarrierContract(h, h, 1.0), direction=sentido,
                                      payout=1.0, **_mc_pricer(ts))
                    self.assertAlmostEqual(COE(ts).opcoes().valor(estado), NOMINAL * 0.12 * esperado.price,
                                           delta=1e-12 * NOMINAL)

    def test_toque_continuo_contra_formula_fechada(self):
        vol = 0.24
        for evento in ("toque", "sem_toque"):
            with self.subTest(evento=evento):
                ts = _cupom(evento=evento, direcao="baixa", nivel=0.8, observacao="continua", caminhos=60_000)
                peso, produto = _perna_mc(ts)
                res = produto.resultado(_estado(vol=vol))
                toque = barrier_hit_probability_analytical(S0, 0.8 * S0, 1.0, R, Q, vol)
                prob = toque if evento == "toque" else 1.0 - toque
                _dentro(self, peso * res.price, NOMINAL * 0.12 * exp(-R) * prob, peso * res.standard_error)

    def test_quanto(self):
        ts = _cupom(ativo="SPX", nivel_inicial=SPX0, quanto="USDBRL", nivel=1.05)
        md = _md_quanto()
        esperado = _bs_digital(SPX0, 1.05 * SPX0, 1.0, md.rate, md.dividend_yield, md.volatility)
        self.assertAlmostEqual(COE(ts).opcoes().valor(_estado_quanto()), NOMINAL * 0.12 * esperado,
                               delta=1e-12 * NOMINAL)
        toque = _cupom(ativo="SPX", nivel_inicial=SPX0, quanto="USDBRL", nivel=0.85, direcao="baixa",
                       evento="sem_toque")
        esperado = price_no_touch(md, BarrierContract(0.85 * SPX0, 0.85 * SPX0, 1.0), direction="down", payout=1.0,
                                  **_mc_pricer(toque))
        self.assertAlmostEqual(COE(toque).opcoes().valor(_estado_quanto()), NOMINAL * 0.12 * esperado.price,
                               delta=1e-12 * NOMINAL)

    def test_payoff_e_cupom_ao_ano(self):
        ts = _cupom(vencimento=2.0, cupom=0.2)
        finais = {"IBOV": S0 * np.array([0.9, 1.01, 1.5])}
        np.testing.assert_allclose(COE(ts).opcoes().payoff(finais), ts.payoff_opcoes(finais))
        np.testing.assert_allclose(ts.payoff_opcoes(finais), [0.0, 200.0, 200.0])
        self.assertAlmostEqual(ts.cupom_ao_ano, 0.1)
        with self.assertRaisesRegex(TypeError, "trajetória"):
            _cupom(evento="toque", nivel=1.2).payoff({"IBOV": np.array([S0])})

    def test_solver(self):
        estado = _estado()
        for ts, parametro, metodo in ((_cupom(), "cupom", "direto"), (_cupom(), "nivel", "raiz"),
                                      (_cupom(evento="sem_toque", direcao="baixa", nivel=0.8), "cupom", "direto")):
            with self.subTest(evento=ts.evento, parametro=parametro):
                sol = resolver(ts, estado, parametro, margem_alvo=0.03, **CUSTOS)
                self.assertEqual((sol.situacao, sol.metodo), ("resolvido", metodo))
                self.assertAlmostEqual(sol.margem, 0.03, places=9)
        self.assertNotIn("nivel", _cupom(evento="toque", nivel=1.2).parametros_livres())

    def test_validacao(self):
        for campos in (dict(evento="toque", nivel=1.0), dict(evento="sem_toque", direcao="baixa", nivel=1.1),
                       dict(evento="quase"), dict(direcao="lado"), dict(cupom=-0.1), dict(cupom=3.0)):
            with self.subTest(campos=campos), self.assertRaises(ValueError):
                _cupom(**campos)


# --------------------------------------------------------------------------------------------- intervalo

def _intervalo(**campos) -> Intervalo:
    base = dict(ativo="IBOV", nivel_inicial=S0, vencimento=1.0, nominal=NOMINAL, inferior=0.85, superior=1.15,
                cupom=0.25, **MC)
    base.update(campos)
    return Intervalo(**base)


class TestIntervalo(unittest.TestCase):
    def test_sem_toque_mesmo_numero(self):
        estado = _estado()
        for observacao in ("diaria", "continua"):
            with self.subTest(observacao=observacao):
                ts = _intervalo(observacao=observacao)
                lo, hi = 0.85 * S0, 1.15 * S0
                esperado = price_double_no_touch(_md(_sorriso(sqrt(lo * hi), 1.0)), lower=lo, upper=hi,
                                                 maturity=1.0, payout=1.0, **_mc_pricer(ts))
                self.assertAlmostEqual(COE(ts).opcoes().valor(estado), NOMINAL * 0.25 * esperado.price,
                                       delta=1e-12 * NOMINAL)

    def test_sem_toque_continuo_contra_serie_de_fourier(self):
        vol = 0.24
        ts = _intervalo(observacao="continua", caminhos=60_000, superior=1.25, inferior=0.8)
        peso, produto = _perna_mc(ts)
        res = produto.resultado(_estado(vol=vol))
        prob = double_no_touch_probability_analytical(S0, 0.8 * S0, 1.25 * S0, 1.0, R, Q, vol)
        _dentro(self, peso * res.price, NOMINAL * 0.25 * exp(-R) * prob, peso * res.standard_error)

    def test_acumulado_mesmo_numero_e_monte_carlo(self):
        estado = _estado()
        ts = _intervalo(tipo="acumulado")
        lo, hi = 0.85 * S0, 1.15 * S0
        md = _md(_sorriso(sqrt(lo * hi), 1.0))
        esperado = range_accrual_analytical(md, 1.0, lower=lo, upper=hi, notional=NOMINAL * 0.25, observations=252)
        valor = COE(ts).opcoes().valor(estado)
        self.assertAlmostEqual(valor, esperado, delta=1e-12 * NOMINAL)
        mc = price_range_accrual(md, 1.0, lower=lo, upper=hi, notional=NOMINAL * 0.25, paths=20_000, steps=252,
                                 seed=9)
        _dentro(self, valor, mc.price, mc.standard_error)

    def test_quanto(self):
        ts = _intervalo(ativo="SPX", nivel_inicial=SPX0, quanto="USDBRL", tipo="acumulado")
        esperado = range_accrual_analytical(_md_quanto(), 1.0, lower=0.85 * SPX0, upper=1.15 * SPX0,
                                            notional=NOMINAL * 0.25, observations=252)
        self.assertAlmostEqual(COE(ts).opcoes().valor(_estado_quanto()), esperado, delta=1e-12 * NOMINAL)
        sem_toque = replace(ts, tipo="sem_toque")
        esperado = price_double_no_touch(_md_quanto(), lower=0.85 * SPX0, upper=1.15 * SPX0, maturity=1.0,
                                         payout=1.0, **_mc_pricer(sem_toque))
        self.assertAlmostEqual(COE(sem_toque).opcoes().valor(_estado_quanto()), NOMINAL * 0.25 * esperado.price,
                               delta=1e-12 * NOMINAL)

    def test_propriedades(self):
        estado = _estado()
        # Ficar no túnel todo dia é mais difícil do que acumular dia a dia: o sem toque vale menos.
        self.assertLess(COE(_intervalo()).opcoes().valor(estado),
                        COE(_intervalo(tipo="acumulado")).opcoes().valor(estado))
        largo = COE(_intervalo(tipo="acumulado", inferior=0.7, superior=1.3)).opcoes().valor(estado)
        self.assertGreater(largo, COE(_intervalo(tipo="acumulado")).opcoes().valor(estado))
        self.assertLess(largo, NOMINAL * 0.25 * exp(-R))
        self.assertAlmostEqual(_intervalo(vencimento=2.0, cupom=0.3).cupom_ao_ano, 0.15)
        with self.assertRaisesRegex(TypeError, "trajetória"):
            COE(_intervalo()).payoff({"IBOV": np.array([S0])})

    def test_solver(self):
        estado = _estado()
        for tipo in ("sem_toque", "acumulado"):
            for parametro in ("cupom", "protecao"):
                with self.subTest(tipo=tipo, parametro=parametro):
                    sol = resolver(_intervalo(tipo=tipo), estado, parametro, margem_alvo=0.03, **CUSTOS)
                    self.assertEqual((sol.situacao, sol.metodo), ("resolvido", "direto"))
                    self.assertAlmostEqual(sol.margem, 0.03, places=9)

    def test_validacao(self):
        for campos in (dict(inferior=1.0), dict(superior=0.99), dict(inferior=1.2, superior=1.1),
                       dict(tipo="misto"), dict(observacao="mensal")):
            with self.subTest(campos=campos), self.assertRaises(ValueError):
                _intervalo(**campos)
        # No acumulado, o túnel pode começar fora do nível inicial.
        self.assertEqual(_intervalo(tipo="acumulado", inferior=1.05, superior=1.3).tipo, "acumulado")


if __name__ == "__main__":
    unittest.main()
