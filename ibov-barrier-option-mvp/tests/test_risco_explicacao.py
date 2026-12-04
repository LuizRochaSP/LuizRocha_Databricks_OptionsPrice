"""Explicação diária do P&L (B4 do plano de COE): `risco.explicacao`.

Um mercado plano (vol, taxa e dividendos constantes), em que os fatores paralelos reproduzem o mercado de hoje
exatamente, e os quatro pregões sintéticos do Ibovespa de `test_risco_fatores`, com superfície e curva reais.
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests.test_produtos_rodada import HAS_DEPS, SPOT
from tests.test_risco_fatores import PREGOES, _gravar

if HAS_DEPS:
    from ibov_barrier.coe import COE, Participacao
    from ibov_barrier.produtos.mercado import CurvaPlana, EstadoMercado, MercadoAtivo, MercadoCambio
    from ibov_barrier.risco import (estados_diarios, explicar_pnl, explicar_serie, ler_historico,
                                    resumo_explicacao)

NOMINAL = 1_000_000.0


def _coe(spot: float, prazo: float = 0.5, ativo: str = "IBOV", **campos):
    return COE(Participacao(ativo=ativo, nivel_inicial=spot, vencimento=prazo, nominal=NOMINAL, participacao=0.8,
                            cap=0.2, **campos))


def _plano(spot=130_000.0, taxa=0.13, vol=0.22):
    return EstadoMercado.simples(spot, taxa, vol, 0.03).com_spread(100.0)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestExplicarPnL(unittest.TestCase):
    def _dia(self, escala: float = 1.0):
        ontem = _plano()
        hoje = _plano(130_000.0 * (1 + 0.012 * escala), 0.13 + 0.0005 * escala, 0.22 + 0.006 * escala)
        return ontem, hoje

    def test_mercado_plano(self):
        ontem, hoje = self._dia()
        coe = _coe(130_000.0)
        x = explicar_pnl(coe, ontem, hoje, ativo="IBOV")
        # O P&L real: o produto de ontem no mercado de hoje, um DU depois.
        real = float(coe.valor(hoje.com_tempo(1 / 252))) - float(coe.valor(ontem))
        self.assertAlmostEqual(x.pnl, real, places=8)
        self.assertAlmostEqual(x.variacoes["spot"], 1_560.0, places=6)
        self.assertAlmostEqual(x.variacoes["vol"], 0.006, places=12)
        self.assertAlmostEqual(x.variacoes["taxa"], 5.0, places=9)   # CurvaPlana: taxa contínua
        self.assertEqual(x.variacoes["spread"], 0.0)
        # Num mercado plano, os deslocamentos paralelos refazem o mercado de hoje: não há mudança de forma.
        self.assertAlmostEqual(x.residuo_forma, 0.0, delta=1e-6)
        # As identidades da tabela.
        self.assertAlmostEqual(x.residuo_taylor, x.pnl - sum(x.taylor.values()), places=9)
        self.assertAlmostEqual(x.por_fator["tempo"], x.taylor["theta"], places=9)
        linha = x.linha()
        for chave in ("du", "d_spot", "pnl", "taylor_delta", "residuo_taylor", "fator_vol", "residuo_forma"):
            self.assertIn(chave, linha)
        # As gregas explicam quase tudo; o que sobra é de segunda ordem (vanna, volga, cruzados com a taxa).
        self.assertLess(abs(x.residuo_taylor), 0.05 * abs(x.pnl))
        self.assertLess(abs(x.residuo_por_fator), 0.05 * abs(x.pnl))

    def test_residuo_cai_com_o_movimento(self):
        coe = _coe(130_000.0)
        grande = explicar_pnl(coe, *self._dia(1.0), ativo="IBOV")
        pequeno = explicar_pnl(coe, *self._dia(0.5), ativo="IBOV")
        # Os termos que faltam são de segunda ordem nos movimentos: metade do movimento, um quarto do resíduo.
        self.assertLess(abs(pequeno.residuo_taylor), 0.35 * abs(grande.residuo_taylor))
        self.assertLess(abs(pequeno.residuo_por_fator), 0.35 * abs(grande.residuo_por_fator))

    def test_spread_e_cambio(self):
        ontem, hoje = self._dia()
        coe = _coe(130_000.0)
        x = explicar_pnl(coe, ontem, hoje.com_spread(103.0), ativo="IBOV")
        self.assertEqual(x.variacoes["spread"], 3.0)
        self.assertLess(x.taylor["spread"], 0.0)  # o título vale menos com o spread maior
        self.assertAlmostEqual(x.taylor["spread"] / x.por_fator["spread"], 1.0, delta=0.01)
        self.assertAlmostEqual(x.residuo_forma, 0.0, delta=1e-6)
        # COE do S&P 500 em reais (Quanto): o câmbio à vista não mexe no valor.
        def spx(spot, x_):
            return EstadoMercado(ativos={"SPX": MercadoAtivo(spot=spot, vol=0.17, dividendos=0.013, moeda="USD")},
                                 curvas={"USD": CurvaPlana(0.042), "BRL": CurvaPlana(0.138)},
                                 cambios={"USDBRL": MercadoCambio(spot=x_, vol=0.16)},
                                 correlacoes={("SPX", "USDBRL"): -0.3}, spread_emissor_bp=100.0)
        q = explicar_pnl(_coe(6_800.0, ativo="SPX", quanto="USDBRL"), spx(6_800.0, 5.35), spx(6_850.0, 5.50),
                         ativo="SPX", par="USDBRL")
        self.assertAlmostEqual(q.variacoes["cambio"], 0.15, places=12)
        self.assertEqual(q.taylor["cambio"], 0.0)
        self.assertEqual(q.por_fator["cambio"], 0.0)
        self.assertAlmostEqual(q.residuo_forma, 0.0, delta=1e-6)

    def test_erros(self):
        ontem, hoje = self._dia()
        with self.assertRaises(ValueError):
            explicar_pnl(_coe(130_000.0, prazo=1 / 252), ontem, hoje, ativo="IBOV")   # vence antes de hoje
        with self.assertRaises(ValueError):
            explicar_pnl(_coe(130_000.0), ontem, hoje, ativo="IBOV", dias_uteis=0)
        with self.assertRaises(ValueError):
            explicar_pnl(_coe(130_000.0), ontem.com_spot("IBOV", np.array([1.0, 2.0]) * 130_000.0), hoje,
                         ativo="IBOV")


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestExplicarSerie(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        for p in PREGOES:
            _gravar(Path(cls._tmp.name), *p)
        cls.estados, cls.descartadas = estados_diarios(ler_historico(cls._tmp.name), spread_emissor_bp=100.0)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @staticmethod
    def _fabricar(estado):
        return _coe(float(estado.ativo("IBOV").spot), prazo=108 / 252)

    def test_serie_do_historico(self):
        self.assertEqual(len(self.estados), 4)
        self.assertEqual(self.descartadas, [])
        tabela = explicar_serie(self.estados, self._fabricar, ativo="IBOV")
        self.assertEqual(len(tabela), 3)
        self.assertEqual(tabela["du"].tolist(), [1, 1, 2])  # 27/11/2025 sem rodada
        self.assertEqual(tabela.attrs["erros"], [])
        # Cada linha: o COE emitido ontem, no mercado de hoje com os DU andados.
        (d0, _, e0), (d1, _, e1) = self.estados[2], self.estados[3]
        coe = self._fabricar(e0)
        real = float(coe.valor(e1.com_tempo(2 / 252))) - float(coe.valor(e0))
        self.assertAlmostEqual(tabela.loc[d1, "pnl"], real, places=6)
        self.assertEqual(tabela.loc[d1, "ontem"], d0)
        taylor = [c for c in tabela.columns if c.startswith("taylor_")]
        np.testing.assert_allclose(tabela["pnl"] - tabela[taylor].sum(axis=1), tabela["residuo_taylor"], atol=1e-8)
        # A superfície do fixture se move com o forward (sticky moneyness), e o motor é sticky strike: sobra um
        # pouco de forma, pequeno perto do P&L.
        self.assertTrue((tabela["residuo_forma"].abs() < 0.1 * tabela["pnl"].abs()).all())
        resumo = resumo_explicacao(tabela)
        self.assertEqual(list(resumo.index), ["residuo_taylor", "residuo_por_fator", "residuo_forma"])
        self.assertTrue((resumo["fracao_do_pnl"] < 0.2).all())
        self.assertTrue((resumo["explicado"] > 0.9).all())

    def test_fora_do_calendario_e_erros(self):
        feriado = (pd.Timestamp("2025-11-20"), "x", self.estados[0][2])  # Consciência Negra
        estados = [feriado] + list(self.estados)

        def fabricar(estado):
            if estado is self.estados[1][2]:
                raise ValueError("sem termsheet neste dia")
            return self._fabricar(estado)

        tabela = explicar_serie(estados, fabricar, ativo="IBOV")
        self.assertEqual([str(d) for d in tabela.attrs["fora_do_calendario"]], ["2025-11-20"])
        self.assertEqual(len(tabela), 2)
        self.assertEqual([e["motivo"] for e in tabela.attrs["erros"]], ["sem termsheet neste dia"])


if __name__ == "__main__":
    unittest.main()
