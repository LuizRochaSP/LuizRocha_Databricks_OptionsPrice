"""Gregas do COE (B3 do plano de COE): vega por vencimento, sensibilidades do câmbio e DV01 por vértice.

- A vega por vencimento só aparece nos vencimentos que a regra da vol usa no prazo do COE, e a soma fica perto da
  vega paralela.
- No S&P 500 em reais (Quanto com câmbio fixo), o delta do câmbio é zero; a vega do câmbio e a correlação mexem no
  valor pelo ajuste do drift (−ρ·σ_S·σ_X): com ρ < 0, mais vol do câmbio sobe a call, e mais correlação a derruba.
- A soma dos DV01 por vértice bate com o DV01 paralelo.
- O relatório e o JSON do notebook 12 trazem as novas gregas.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.test_produtos_rodada import HAS_DEPS, SPOT, _gravar_rodada

if HAS_DEPS:
    from ibov_barrier.coe import COE, Participacao, estruturar
    from ibov_barrier.produtos import dv01_por_vertice, estado_ibov, gregas, ultima_rodada_aprovada, vega_por_vencimento
    from tests.test_produtos_spx import RHO
    from tests.test_produtos_spx import _estado as _estado_spx
    from tests.test_produtos_spx import _ts as _ts_spx

CUSTOS = dict(custo_distribuicao=0.03, custo_operacional=0.005, reservas=0.005)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestGregasDoCOE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        _gravar_rodada(Path(cls._tmp.name), "20261124_190000")
        cls.ibov = estado_ibov(ultima_rodada_aprovada(cls._tmp.name), spread_emissor_bp=100.0)
        cls.coe = COE(Participacao(ativo="IBOV", nivel_inicial=SPOT, vencimento=189 / 252, nominal=1_000_000.0,
                                   participacao=1.0, cap=0.2))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_vega_por_vencimento_nos_vizinhos_e_soma_perto_da_paralela(self):
        linhas = vega_por_vencimento(self.coe, self.ibov, "IBOV")
        self.assertEqual([v["du"] for v in linhas], [25, 63, 126, 252])  # os vencimentos do fixture
        com_vega = [v["du"] for v in linhas if abs(v["vega"]) > 1e-9]
        self.assertEqual(com_vega, [126, 252])  # 189 DU fica entre 126 e 252
        paralela = gregas(self.coe, self.ibov).vega["IBOV"]
        self.assertLess(abs(sum(v["vega"] for v in linhas) / paralela - 1.0), 0.03)

    def test_choque_num_vencimento_so_mexe_nele(self):
        sup = self.ibov.ativo("IBOV").vol
        chocada = sup.com_choque_no_vencimento(2, 0.01)
        for i, (a, b) in enumerate(zip(sup.vencimentos, chocada.vencimentos)):
            np.testing.assert_allclose(b.vols - a.vols, 0.01 if i == 2 else 0.0, atol=1e-15)
        with self.assertRaises(IndexError):
            sup.com_choque_no_vencimento(9, 0.01)
        with self.assertRaises(ValueError):
            sup.com_choque_no_vencimento(0, -5.0)
        with self.assertRaises(TypeError):
            vega_por_vencimento(self.coe, self.ibov.com_vol("IBOV", 0.2), "IBOV")

    def test_soma_dos_dv01_por_vertice_bate_com_o_paralelo(self):
        vertices = dv01_por_vertice(self.coe, self.ibov, "BRL")
        paralelo = gregas(self.coe, self.ibov).dv01["BRL"]
        self.assertAlmostEqual(sum(vertices.values()), paralelo, delta=1e-3 * abs(paralelo))

    def test_cambio_no_quanto(self):
        estado = _estado_spx()
        coe = COE(_ts_spx())
        g = gregas(coe, estado)
        cambio = float(estado.cambio("USDBRL").spot)
        self.assertLess(abs(g.delta_cambio["USDBRL"] * cambio * 0.01), 1e-6)  # câmbio fixo: delta zero
        self.assertLess(RHO, 0)
        self.assertGreater(g.vega_cambio["USDBRL"], 0.0)
        self.assertLess(g.correlacao["SPX,USDBRL"], 0.0)
        # A correlação por +0,01 é a diferença de valor ao reavaliar direto.
        acima = float(coe.valor(estado.com_correlacao("SPX", "USDBRL", RHO + 0.005)))
        abaixo = float(coe.valor(estado.com_correlacao("SPX", "USDBRL", RHO - 0.005)))
        self.assertAlmostEqual(g.correlacao["SPX,USDBRL"], acima - abaixo, delta=1e-6 * abs(acima - abaixo) + 1e-9)
        self.assertIn("vega_cambio[USDBRL]", g.como_dict())
        self.assertEqual(gregas(self.coe, self.ibov).delta_cambio, {})  # sem câmbio no estado do Ibovespa

    def test_relatorio_e_json(self):
        ibov = estruturar(self.coe.termsheet, self.ibov, **CUSTOS)
        texto = ibov.texto()
        self.assertIn("  Vega por vencimento (+1 ponto de vol só nele): 126 DU (", texto)
        self.assertTrue(" | soma R$ " in texto or " | soma -R$ " in texto)
        dados = json.loads(json.dumps(ibov.como_dict(), allow_nan=False))
        self.assertEqual(dados["schema_version"], 6)
        self.assertEqual([v["du"] for v in dados["vega_por_vencimento"]], [126, 252])
        self.assertTrue(all(v["vencimento"] for v in dados["vega_por_vencimento"]))

        spx = estruturar(_ts_spx(), _estado_spx(), **CUSTOS)
        self.assertIn("  Câmbio (USDBRL): delta R$ 0,00 por +1% do câmbio | vega do câmbio R$ ", spx.texto())
        self.assertIn("vega_cambio[USDBRL]", spx.como_dict()["gregas"]["COE"])


if __name__ == "__main__":
    unittest.main()
