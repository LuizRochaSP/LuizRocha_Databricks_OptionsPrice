"""Fatores de risco e VaR conjunto (B2 do plano de COE, primeira parte): `risco.fatores`, `cenarios_fatores`,
`var_fatores` e `produtos.CurvaChocada`.

Uma pasta com quatro pregões sintéticos do Ibovespa (24, 25, 26 e 28/11/2025; 27/11 sem rodada), em que o spot, a vol
da superfície e a curva mudam de um dia para o outro por valores conhecidos.
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tests.test_produtos_rodada import DATA_MERCADO, HAS_DEPS, SPOT, _curva, _metadata, _superficie

if HAS_DEPS:
    from ibov_barrier.coe import COE, Participacao
    from ibov_barrier.produtos import CurvaChocada, estado_ibov, gregas
    from ibov_barrier.produtos.adaptadores import BarreiraSimples
    from ibov_barrier.results_bundle import write_bundle
    from ibov_barrier.produtos.mercado import CurvaChocada as _CurvaChocada
    from ibov_barrier.risco import (cenarios_fatores, covariancia_ewma, desvio_robusto, eventos, ler_historico,
                                    objetos_da_execucao, pnl_historico, series_diarias, var_fatores, variacoes)

# (dias depois de 24/11/2025, fator do spot, choque na vol da superfície, choque no r contínuo da curva)
PREGOES = [(0, 1.000, 0.000, 0.0000), (1, 1.010, 0.004, 0.0010), (2, 0.995, -0.002, 0.0005),
           (4, 1.020, 0.006, -0.0010)]


def _gravar(pasta: Path, dias: int, fator: float, dvol: float, dr: float) -> None:
    data = (DATA_MERCADO + timedelta(days=dias)).isoformat()
    carimbo = f"2026112{dias}_210000"
    curva = _curva()
    curva["r_cont"] = curva["r_cont"] + dr
    sup = _superficie()
    sup["implied_vol"] = sup["implied_vol"] + dvol
    results = pasta / f"RESULTS_superficieVol_{carimbo}.csv"
    write_bundle(results, {"metadata": dict(_metadata(data), spot=SPOT * fator), "curve": curva,
                           "surface_data": sup})
    (pasta / f"VALIDATION_superficieVol_{carimbo}.json").write_text(json.dumps({
        "schema_version": 1, "decision": "APROVADO", "approved_for_risk": True, "fail_count": 0, "warn_count": 0,
        "results_file": results.name, "market_date": data,
        "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest()}), encoding="utf-8")


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestSeriesEVariacoes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        for p in PREGOES:
            _gravar(Path(cls._tmp.name), *p)
        cls.h = ler_historico(cls._tmp.name)
        cls.s = series_diarias(cls.h, prazo_vol_du=63, prazo_taxa_du=126)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_objetos_remontados_dao_o_mesmo_estado(self):
        from ibov_barrier.results_bundle import read_bundle

        run_id = self.h.execucoes["run_id"].iloc[0]
        original = estado_ibov(read_bundle(Path(self._tmp.name) / f"RESULTS_superficieVol_{run_id}.csv"))
        remontado = estado_ibov(objetos_da_execucao(self.h, run_id))
        for strike, prazo in ((SPOT, 0.25), (1.1 * SPOT, 0.5)):
            self.assertAlmostEqual(remontado.ativo("IBOV").vol_em(strike, prazo),
                                   original.ativo("IBOV").vol_em(strike, prazo), places=12)
        self.assertAlmostEqual(remontado.curva("BRL").taxa_em(0.5), original.curva("BRL").taxa_em(0.5), places=12)
        with self.assertRaises(KeyError):
            objetos_da_execucao(self.h, "20990101_000000")

    def test_pregao_com_curva_degenerada_sai_da_serie(self):
        # Como as rodadas de 21 a 24/09/2026: a curva sem q (NaN) não tem 2 vértices válidos.
        with tempfile.TemporaryDirectory() as tmp:
            for p in PREGOES:
                _gravar(Path(tmp), *p)
            from ibov_barrier.results_bundle import read_bundle

            run_id = "20261121_210000"
            caminho = Path(tmp) / f"RESULTS_superficieVol_{run_id}.csv"
            objetos = read_bundle(caminho)
            objetos["curve"]["q_cont"] = np.nan
            write_bundle(caminho, objetos)
            validacao = Path(tmp) / f"VALIDATION_superficieVol_{run_id}.json"
            dados = json.loads(validacao.read_text(encoding="utf-8"))
            dados["results_sha256"] = hashlib.sha256(caminho.read_bytes()).hexdigest()
            validacao.write_text(json.dumps(dados), encoding="utf-8")
            s = series_diarias(ler_historico(tmp))
        self.assertEqual(len(s), 3)
        self.assertEqual([d["run_id"] for d in s.attrs["descartadas"]], [run_id])
        self.assertIn("pelo menos 2 vértices", s.attrs["descartadas"][0]["motivo"])
        self.assertEqual(variacoes(s)["du"].tolist(), [2, 2])  # 25/11 vira buraco: 24 -> 26 e 26 -> 28
        self.assertEqual(self.s.attrs["descartadas"], [])

    def test_series_seguem_os_choques(self):
        s = self.s
        self.assertEqual(len(s), 4)
        self.assertEqual(s.attrs["prazo_vol_du"], 63)
        np.testing.assert_allclose(s["spot"].to_numpy(), [SPOT * f for _, f, _, _ in PREGOES])
        # Toda a superfície desloca dvol: a vol ATM desloca quase isso (a interpolação é na variância total).
        np.testing.assert_allclose(np.diff(s["vol"].to_numpy()), np.diff([d for _, _, d, _ in PREGOES]), atol=2e-4)
        # A curva desloca dr no r contínuo: a taxa efetiva desloca dr·(1 + r).
        dr = np.diff([x for _, _, _, x in PREGOES])
        np.testing.assert_allclose(np.diff(s["taxa"].to_numpy()), dr * (1 + s["taxa"].to_numpy()[1:]), rtol=2e-2)

    def test_vol_a_strike_fixo(self):
        s = self.s
        self.assertTrue((s["inclinacao"].abs() > 0.05).all())  # o sorriso do fixture tem inclinação no ATM
        v = variacoes(s, inclinacao="diaria")
        self.assertEqual((v.attrs["vol"], v.attrs["inclinacao"]), ("strike fixo", "diária"))
        # A variação é a da vol no forward de ontem, na superfície de hoje: o que o produto sente com a superfície
        # sticky strike do motor (a menos da curvatura do sorriso entre os dois forwards).
        prazo = 63 / 252
        sups = [estado_ibov(objetos_da_execucao(self.h, r)).ativo("IBOV").vol for r in s["run_id"]]
        for i in range(1, len(s)):
            f_ontem = sups[i - 1].forward(prazo)
            direto = sups[i].cotada(f_ontem, prazo)[0] - sups[i - 1].cotada(f_ontem, prazo)[0]
            self.assertAlmostEqual(v["vol"].iloc[i - 1] * math.sqrt(v["du"].iloc[i - 1]), direto, delta=3e-4)
        # Sem a inclinação, a vol fica ATM; a diferença entre as duas é o rolamento do skew, s·Δln S.
        atm = variacoes(s.drop(columns="inclinacao"))
        self.assertEqual((atm.attrs["vol"], atm.attrs["inclinacao"]), ("ATM", None))
        pd.testing.assert_frame_equal(variacoes(s, inclinacao=None), atm)
        np.testing.assert_allclose(atm["vol"] * np.sqrt(atm["du"]), np.diff(s["vol"].to_numpy()), atol=1e-15)
        rolamento = s["inclinacao"].to_numpy()[1:] * np.diff(np.log(s["spot"].to_numpy()))
        np.testing.assert_allclose((atm["vol"] - v["vol"]) * np.sqrt(v["du"]), rolamento, atol=1e-15)
        # O padrão é a inclinação mediana (skew constante): um dia com a inclinação fora da curva não pesa, e um
        # buraco na coluna não impede a conta.
        ruidosa = s.copy()
        ruidosa.loc[ruidosa.index[2], "inclinacao"] = 5.0
        ruidosa.loc[ruidosa.index[1], "inclinacao"] = np.nan
        mediana = variacoes(ruidosa)
        s_med = float(np.nanmedian(ruidosa["inclinacao"]))
        self.assertEqual((mediana.attrs["vol"], mediana.attrs["inclinacao"]), ("strike fixo", s_med))
        np.testing.assert_allclose((atm["vol"] - mediana["vol"]) * np.sqrt(v["du"]),
                                   s_med * np.diff(np.log(s["spot"].to_numpy())), atol=1e-15)
        with self.assertRaises(ValueError):
            variacoes(ruidosa, inclinacao="diaria")
        with self.assertRaises(ValueError):
            variacoes(s, inclinacao="local")

    def test_variacoes_com_buraco(self):
        v = variacoes(self.s)
        self.assertEqual(v["du"].tolist(), [1, 1, 2])  # 27/11/2025 foi pregão sem rodada
        esperado = math.log(1.020 / 0.995) / math.sqrt(2)
        self.assertAlmostEqual(v["spot"].iloc[-1], esperado, places=12)
        self.assertAlmostEqual(v["taxa"].iloc[0], (self.s["taxa"].iloc[1] - self.s["taxa"].iloc[0]) * 1e4, places=9)
        self.assertEqual(v.attrs["fora_do_calendario"], [])
        self.assertTrue(variacoes(self.s.iloc[:1]).empty)
        # Uma data que não é pregão da B3 (20/11/2025, Consciência Negra) sai da série e fica listada; uma data
        # repetida conta uma vez só.
        com_feriado = pd.concat([self.s, self.s.iloc[[0]].set_axis([pd.Timestamp("2025-11-20")])]).sort_index()
        com_feriado = pd.concat([com_feriado, com_feriado.iloc[[0]]])
        v2 = variacoes(com_feriado)
        self.assertEqual(v2.attrs["fora_do_calendario"], [date(2025, 11, 20)])
        pd.testing.assert_frame_equal(v2, v, check_like=True, check_names=False)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestCovarianciaECenarios(unittest.TestCase):
    SIGMA = np.array([[1.4e-4, -2.0e-5, 3.0e-4], [-2.0e-5, 9.0e-6, -1.0e-5], [3.0e-4, -1.0e-5, 25.0]])

    def _variacoes(self, n=3000, seed=1):
        x = np.random.default_rng(seed).multivariate_normal(np.zeros(3), self.SIGMA, size=n)
        return pd.DataFrame(x, columns=["spot", "vol", "taxa"],
                            index=pd.bdate_range("2020-01-01", periods=n))

    def test_ewma_igual_a_recursao_a_mao(self):
        v = self._variacoes(40)
        c = covariancia_ewma(v, lam=0.9, inicio=5)
        x = v.to_numpy()
        sigma = x[:5].T @ x[:5] / 5
        for linha in x[5:]:
            sigma = 0.9 * sigma + 0.1 * np.outer(linha, linha)
        np.testing.assert_allclose(c.matriz.to_numpy(), sigma, rtol=1e-12)
        self.assertEqual((c.observacoes, c.ultima_data), (40, v.index[-1]))
        np.testing.assert_allclose(np.diag(c.correlacoes.to_numpy()), 1.0)
        self.assertAlmostEqual(c.resumo().loc["spot", "desvio_anual"], c.desvios["spot"] * math.sqrt(252))

    def test_ewma_perto_da_verdadeira_com_lambda_alto(self):
        # Com lambda = 0,999, o peso efetivo é de ~1.000 observações: variâncias a ~10%, correlações a ~0,1.
        c = covariancia_ewma(self._variacoes(20_000), lam=0.999)
        np.testing.assert_allclose(np.diag(c.matriz.to_numpy()), np.diag(self.SIGMA), rtol=0.15)
        verdadeira = self.SIGMA / np.sqrt(np.outer(np.diag(self.SIGMA), np.diag(self.SIGMA)))
        np.testing.assert_allclose(c.correlacoes.to_numpy(), verdadeira, atol=0.1)
        with self.assertRaises(ValueError):
            covariancia_ewma(self._variacoes(5))
        with self.assertRaises(ValueError):
            covariancia_ewma(self._variacoes(50), lam=1.0)

    def test_choques_de_evento_aparados_e_listados(self):
        v = self._variacoes(80)
        self.assertAlmostEqual(desvio_robusto(v["spot"]) / v["spot"].std(), 1.0, delta=0.25)
        sem = covariancia_ewma(v)
        nada = covariancia_ewma(v, aparar=50.0)  # limite largo: nada é cortado
        np.testing.assert_allclose(nada.matriz.to_numpy(), sem.matriz.to_numpy())
        self.assertEqual(nada.aparados, ())
        # Um choque como o de 26/10/2026: spot −15%, taxa +89 bp, há 20 pregões.
        dia = v.index[-20]
        v.loc[dia, ["spot", "taxa"]] = [-0.15, 89.0]
        robusto = desvio_robusto(v["spot"])
        self.assertLess(robusto, 0.02)  # o choque não mexe no desvio robusto
        com = covariancia_ewma(v)
        aparada = covariancia_ewma(v, aparar=5.0)
        self.assertGreater(com.desvios["spot"], 1.5 * aparada.desvios["spot"])  # 0,0227 contra 0,0124
        self.assertEqual([(d, f) for d, f, _, _ in aparada.aparados if d == dia], [(dia, "spot"), (dia, "taxa")])
        _, _, original, usado = [a for a in aparada.aparados if a[0] == dia and a[1] == "spot"][0]
        self.assertEqual(original, -0.15)
        self.assertAlmostEqual(usado, -5.0 * robusto)
        ev = eventos(v, k=5.0)
        self.assertIn(dia, ev["market_date"].tolist())
        linha = ev.set_index("market_date").loc[dia]
        self.assertEqual(linha["fatores"], "spot, taxa")
        self.assertAlmostEqual(linha["desvios_spot"], -0.15 / robusto)
        with self.assertRaises(ValueError):
            covariancia_ewma(v, aparar=0.0)

    def test_cenarios_tem_a_covariancia_no_horizonte(self):
        matriz = pd.DataFrame(self.SIGMA, index=["spot", "vol", "taxa"], columns=["spot", "vol", "taxa"])
        cen = cenarios_fatores("IBOV", SPOT, matriz, horizonte_du=5, n=200_000, seed=3)
        x = np.column_stack([cen.choques[f] for f in cen.fatores])
        np.testing.assert_allclose(np.diag(np.cov(x, rowvar=False)), 5 * np.diag(self.SIGMA), rtol=0.02)
        verdadeira = self.SIGMA / np.sqrt(np.outer(np.diag(self.SIGMA), np.diag(self.SIGMA)))
        np.testing.assert_allclose(np.corrcoef(x, rowvar=False), verdadeira, atol=0.01)
        self.assertAlmostEqual(cen.spots().mean() / SPOT, 1.0, delta=1e-3)
        mesma = cenarios_fatores("IBOV", SPOT, matriz, horizonte_du=5, n=200_000, seed=3)
        np.testing.assert_array_equal(cen.choques["taxa"], mesma.choques["taxa"])
        with self.assertRaises(ValueError):
            cenarios_fatores("IBOV", SPOT, matriz.drop(index="spot", columns="spot"))
        ruim = matriz.copy()
        ruim.loc["spot", "spot"] = -1.0
        with self.assertRaises(ValueError):
            cenarios_fatores("IBOV", SPOT, ruim)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestCurvaEVarFatores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        _gravar(Path(cls._tmp.name), 0, 1.0, 0.0, 0.0)
        h = ler_historico(cls._tmp.name)
        cls.estado = estado_ibov(objetos_da_execucao(h, h.execucoes["run_id"].iloc[0]), spread_emissor_bp=100.0)
        cls.coe = COE(Participacao(ativo="IBOV", nivel_inicial=SPOT, vencimento=126 / 252, nominal=1_000_000.0,
                                   participacao=1.0, cap=0.2))
        # Diária: spot 1,2%, vol 0,3 ponto, taxa 5 bp; vol cai quando o spot sobe; taxa sobe com o spot caindo.
        d = np.array([0.012, 0.003, 5.0])
        corr = np.array([[1.0, -0.6, -0.3], [-0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])
        cls.cov = pd.DataFrame(np.outer(d, d) * corr, index=["spot", "vol", "taxa"], columns=["spot", "vol", "taxa"])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_curva_chocada(self):
        base = self.estado.curva("BRL")
        zero = CurvaChocada(base)
        self.assertEqual(zero.fator_desconto(0.5), base.fator_desconto(0.5))
        self.assertAlmostEqual(zero.taxa_em(0.5), base.taxa_em(0.5), places=14)
        bp = np.array([-10.0, 0.0, 25.0])
        chocada = CurvaChocada(base, bp)
        z = base.fator_desconto(0.5) ** (-1 / 0.5) - 1
        np.testing.assert_allclose(chocada.fator_desconto(0.5), (1 + z + bp * 1e-4) ** -0.5, rtol=1e-14)
        np.testing.assert_allclose(np.expm1(chocada.taxa_em(0.5)), np.expm1(base.taxa_em(0.5)) + bp * 1e-4,
                                   rtol=1e-12)
        # No estado, a curva chocada é um vetor de cenários: o COE sai com um valor por deslocamento.
        valores = self.coe.valor(self.estado.com_curva("BRL", chocada))
        self.assertEqual(np.shape(valores), (3,))
        self.assertAlmostEqual(float(valores[1]), float(self.coe.valor(self.estado)), places=6)
        self.assertEqual(chocada._cenario(2).bp, 25.0)
        self.assertEqual(chocada.deslocar(1.0).bp.tolist(), [-9.0, 1.0, 26.0])
        with self.assertRaises(ValueError):
            CurvaChocada(base, float("nan"))

    def test_var_por_fator_e_diversificacao(self):
        cen = cenarios_fatores("IBOV", SPOT, self.cov, n=100_000)
        tabela, r = var_fatores(self.coe, self.estado, cen)
        self.assertEqual(tabela["fator"].tolist(), ["spot", "vol", "taxa", "soma dos isolados", "conjunto",
                                                    "diversificação"])
        t = tabela.set_index("fator")
        self.assertLessEqual(t.loc["conjunto", "var"], t.loc["soma dos isolados", "var"])
        self.assertLess(t.loc["diversificação", "var"], 0.0)
        self.assertAlmostEqual(t.loc["soma dos isolados", "var"], t.loc[["spot", "vol", "taxa"], "var"].sum())
        # Cada fator sozinho, na ordem de grandeza da grega: |grega| × desvio × 2,33.
        g = gregas(self.coe, self.estado)
        z99 = 2.326
        self.assertAlmostEqual(t.loc["spot", "var"] / (abs(g.delta["IBOV"]) * SPOT * 0.012 * z99), 1.0, delta=0.1)
        self.assertAlmostEqual(t.loc["vol", "var"] / (abs(g.vega["IBOV"]) * 0.3 * z99), 1.0, delta=0.1)
        self.assertAlmostEqual(t.loc["taxa", "var"] / (abs(g.dv01["BRL"]) * 5.0 * z99), 1.0, delta=0.1)
        self.assertGreaterEqual(r["conjunto"].es, r["conjunto"].var)

    def test_cenarios_historicos(self):
        datas = pd.bdate_range("2026-10-01", periods=5)
        v = pd.DataFrame({"du": 1, "spot": [0.01, -0.149, 0.002, 0.074, -0.005], "vol": [0.0, -0.056, 0.001, -0.03, 0.002],
                          "taxa": [2.0, 88.6, -1.0, -32.8, 0.5]}, index=datas)
        tabela = pnl_historico(self.coe, self.estado, v)
        self.assertEqual(tabela["pnl"].tolist(), sorted(tabela["pnl"].tolist()))
        self.assertEqual(tabela.index[0], datas[1])  # o choque de 26/10 é o pior para o COE comprado
        base = float(self.coe.valor(self.estado))
        self.assertAlmostEqual(tabela.attrs["valor_base"], base)
        for data, linha in v.iterrows():  # reavaliando dia a dia, um cenário por vez
            e = (self.estado.com_spot("IBOV", SPOT * math.exp(linha["spot"])).com_choque_vol("IBOV", linha["vol"])
                 .com_curva("BRL", _CurvaChocada(self.estado.curva("BRL"), linha["taxa"])))
            self.assertAlmostEqual(tabela.loc[data, "pnl"], float(self.coe.valor(e)) - base, places=6)
        with self.assertRaises(ValueError):
            pnl_historico(self.coe, self.estado, v.iloc[0:0])

    def test_monte_carlo_e_estado_errado(self):
        cen = cenarios_fatores("IBOV", SPOT, self.cov, n=100)
        doc = BarreiraSimples(ativo="IBOV", strike=SPOT, barreira=0.8 * SPOT, vencimento=0.5, caminhos=100, passos=5)
        with self.assertRaises(NotImplementedError):
            var_fatores(doc, self.estado, cen)
        with self.assertRaises(ValueError):
            var_fatores(self.coe, self.estado.com_spot("IBOV", SPOT * 1.01), cen)


if __name__ == "__main__":
    unittest.main()
