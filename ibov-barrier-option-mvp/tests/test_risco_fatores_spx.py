"""Fatores do S&P 500 em reais, câmbio e spread do emissor (B2 do plano de COE, segunda parte).

`fechamentos_spx_cambio`, `vol_atm_no_prazo`, `com_premissa` e os fatores `cambio` e `spread` em `cenarios_fatores`,
`var_fatores` e `pnl_historico`.
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests.test_produtos_rodada import HAS_DEPS

if HAS_DEPS:
    from ibov_barrier.coe import COE, Participacao
    from ibov_barrier.produtos import gregas
    from ibov_barrier.produtos.base import saida
    from ibov_barrier.produtos.mercado import CurvaChocada, CurvaPlana, EstadoMercado, MercadoAtivo, MercadoCambio
    from ibov_barrier.risco import (CovarianciaEWMA, cenarios_fatores, com_premissa, covariancia_ewma,
                                    fechamentos_spx_cambio, inclinacao_no_prazo, pnl_historico, var_fatores, variacoes,
                                    vol_atm_no_prazo)

SPOT_SPX = 6_800.0
CAMBIO = 5.35
NOMINAL = 1_000_000.0
Z99 = 2.3263


def _estado_spx(spread_bp: float = 100.0):
    return EstadoMercado(
        ativos={"SPX": MercadoAtivo(spot=SPOT_SPX, vol=0.17, dividendos=0.013, moeda="USD")},
        curvas={"USD": CurvaPlana(0.042), "BRL": CurvaPlana(0.138)},
        cambios={"USDBRL": MercadoCambio(spot=CAMBIO, vol=0.16)},
        correlacoes={("SPX", "USDBRL"): -0.3},
        spread_emissor_bp=spread_bp,
    )


class _Dolares:
    """US$ 1 milhão em caixa, valendo em reais: o único produto do teste com delta de câmbio."""

    def valor(self, estado):
        return saida(NOMINAL * np.asarray(estado.cambio("USDBRL").spot, dtype=float), estado)

    def fluxos(self):
        return ()

    def observacoes(self):
        return ()

    def subjacentes(self):
        return ()


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestSeriesSpxCambio(unittest.TestCase):
    # 24 a 28/11/2025: 26/11 é pregão nos dois países; 27/11 (Thanksgiving) não tem S&P 500; 20/11 (Consciência
    # Negra) não tem PTAX.
    SPX = pd.DataFrame({"data": ["2025-11-19", "2025-11-20", "2025-11-21", "2025-11-24", "2025-11-25", "2025-11-26",
                                 "2025-11-28", "2025-11-28"],
                        "spx": [6600.0, 6540.0, 6600.0, 6700.0, 6760.0, 6800.0, 6840.0, 6850.0]})
    PTAX = pd.DataFrame({"data": ["2025-11-19", "2025-11-21", "2025-11-24", "2025-11-25", "2025-11-26", "2025-11-27",
                                  "2025-11-28"],
                         "ptax": [5.33, 5.40, 5.38, 5.36, 5.34, 5.33, 0.0]})

    def test_juncao_por_data(self):
        f = fechamentos_spx_cambio(self.SPX, self.PTAX)
        self.assertEqual(list(f.columns), ["spot", "cambio"])
        self.assertEqual(f.index.name, "market_date")
        # 20/11 sem PTAX, 27/11 sem S&P 500, e a PTAX zerada de 28/11 é dado inválido.
        self.assertEqual([d.date().isoformat() for d in f.index],
                         ["2025-11-19", "2025-11-21", "2025-11-24", "2025-11-25", "2025-11-26"])
        self.assertEqual(f.loc["2025-11-26", "spot"], 6800.0)
        with self.assertRaises(ValueError):
            fechamentos_spx_cambio(self.SPX.rename(columns={"spx": "fechamento"}), self.PTAX)

    def test_parquet_e_variacoes(self):
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("pyarrow ausente")
        with tempfile.TemporaryDirectory() as tmp:
            self.SPX.to_parquet(Path(tmp) / "spx_fechamentos.parquet", index=False)
            self.PTAX.to_parquet(Path(tmp) / "ptax.parquet", index=False)
            f = fechamentos_spx_cambio(Path(tmp) / "spx_fechamentos.parquet", Path(tmp) / "ptax.parquet")
        pd.testing.assert_frame_equal(f, fechamentos_spx_cambio(self.SPX, self.PTAX))
        v = variacoes(f)
        self.assertEqual(list(v.columns), ["du", "spot", "cambio"])
        # De 19 a 21/11 há 1 DU da B3 (20/11 é feriado): a variação entra inteira.
        self.assertEqual(v["du"].tolist(), [1, 1, 1, 1])
        self.assertAlmostEqual(v["cambio"].iloc[0], math.log(5.40 / 5.33), places=12)
        self.assertAlmostEqual(v["spot"].iloc[-1], math.log(6800.0 / 6760.0), places=12)
        # Só um fator, se pedido; um fator desconhecido é erro.
        self.assertEqual(list(variacoes(f, fatores=["cambio"]).columns), ["du", "cambio"])
        with self.assertRaises(ValueError):
            variacoes(f.rename(columns={"cambio": "dolar"}), fatores=["dolar"])

    def test_vol_atm_no_prazo(self):
        # Dois vencimentos (T = 0,2 e 0,3) com três pontos cada; o mais perto do dinheiro tem k = 0,01.
        linhas = []
        for t, vol_atm in ((0.2, 0.20), (0.3, 0.22)):
            for k, vol in ((-0.05, vol_atm + 0.03), (0.01, vol_atm), (0.06, vol_atm - 0.01)):
                linhas.append({"market_date": pd.Timestamp("2026-11-30"), "T": t, "k": k, "vol": vol})
        # Num segundo pregão, só um vencimento curto: a vol fica plana depois dele.
        linhas.append({"market_date": pd.Timestamp("2026-12-01"), "T": 0.1, "k": 0.0, "vol": 0.18})
        sup = pd.DataFrame(linhas)
        v = vol_atm_no_prazo(sup, prazo_du=63)
        w = 0.20**2 * 0.2 + (0.25 - 0.2) / 0.1 * (0.22**2 * 0.3 - 0.20**2 * 0.2)
        self.assertAlmostEqual(v.loc["2026-11-30"], math.sqrt(w / 0.25), places=12)
        self.assertAlmostEqual(v.loc["2026-12-01"], 0.18, places=12)
        self.assertEqual(v.attrs["prazo_du"], 63)
        # Sem k, cada linha já é a vol ATM do vencimento (o painel do notebook 08).
        painel = pd.DataFrame({"market_date": pd.Timestamp("2026-11-30"), "T": [0.2, 0.3], "vol": [0.20, 0.22]})
        self.assertAlmostEqual(vol_atm_no_prazo(painel).loc["2026-11-30"], v.loc["2026-11-30"], places=12)
        # Antes do primeiro vencimento, plana também.
        self.assertAlmostEqual(vol_atm_no_prazo(painel, prazo_du=21).loc["2026-11-30"], 0.20, places=12)

    def test_inclinacao_no_prazo(self):
        # vol = a + b·k + 2·k²: com k simétrico na faixa de ±2%, a reta de mínimos quadrados tem inclinação b.
        ks = (-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05)
        linhas = [{"market_date": pd.Timestamp("2026-11-30"), "T": t, "k": k, "vol": 0.2 + b * k + 2.0 * k * k}
                  for t, b in ((0.2, -0.8), (0.3, -0.6)) for k in ks]
        # Outro pregão com um vencimento só com 1 ponto na faixa (não entra) e outro com 2.
        linhas += [{"market_date": pd.Timestamp("2026-12-01"), "T": 0.1, "k": k, "vol": 0.2 - 3.0 * k}
                   for k in (-0.05, 0.0, 0.05)]
        linhas += [{"market_date": pd.Timestamp("2026-12-01"), "T": 0.4, "k": k, "vol": 0.2 - 0.5 * k}
                   for k in (-0.01, 0.01)]
        s = inclinacao_no_prazo(pd.DataFrame(linhas), prazo_du=63)
        self.assertEqual(s.name, "inclinacao")
        self.assertAlmostEqual(s.loc["2026-11-30"], -0.7, places=10)   # T = 0,25, no meio de 0,2 e 0,3
        self.assertAlmostEqual(s.loc["2026-12-01"], -0.5, places=10)   # só o vencimento de 0,4 entra: plana
        # Na série do S&P 500, a inclinação faz a vol variar a strike fixo.
        serie = pd.DataFrame({"spot": [7000.0, 6930.0], "vol": [0.18, 0.20], "inclinacao": [-0.7, -0.7]},
                             index=pd.to_datetime(["2026-11-30", "2026-12-01"]))
        v = variacoes(serie)
        self.assertEqual(v.attrs["vol"], "strike fixo")
        self.assertAlmostEqual(v["vol"].iloc[0], 0.02 + 0.7 * math.log(0.99), places=12)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestPremissaECambio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Diária: S&P 500 1%, câmbio 0,8%, DI 6 bp; câmbio sobe quando a bolsa americana cai.
        d = np.array([0.010, 0.008, 6.0])
        corr = np.array([[1.0, -0.4, 0.1], [-0.4, 1.0, 0.3], [0.1, 0.3, 1.0]])
        nomes = ["spot", "cambio", "taxa"]
        cls.base = CovarianciaEWMA(fatores=tuple(nomes), lam=0.94, observacoes=100, ultima_data=None,
                                   matriz=pd.DataFrame(np.outer(d, d) * corr, index=nomes, columns=nomes))
        cls.cov = com_premissa(com_premissa(cls.base, "vol", desvio=0.008, correlacao=-0.7), "spread", desvio=2.0)
        cls.estado = _estado_spx()
        cls.coe = COE(Participacao(ativo="SPX", nivel_inicial=SPOT_SPX, vencimento=0.5, nominal=NOMINAL,
                                   participacao=0.8, cap=0.2, quanto="USDBRL"))

    def test_premissa_na_covariancia(self):
        c = self.cov
        self.assertEqual(c.fatores, ("spot", "cambio", "taxa", "vol", "spread"))
        self.assertAlmostEqual(c.desvios["vol"], 0.008, places=15)
        self.assertAlmostEqual(c.desvios["spread"], 2.0, places=15)
        corr = c.correlacoes
        self.assertAlmostEqual(corr.loc["vol", "spot"], -0.7, places=12)
        # Com os outros fatores, pela correlação do spot: −0,7 × −0,4 com o câmbio e −0,7 × 0,1 com o DI.
        self.assertAlmostEqual(corr.loc["vol", "cambio"], 0.28, places=12)
        self.assertAlmostEqual(corr.loc["vol", "taxa"], -0.07, places=12)
        self.assertTrue((corr.loc["spread"].drop("spread") == 0.0).all())
        # A parte que veio do histórico não muda, e a matriz segue positiva definida.
        pd.testing.assert_frame_equal(c.matriz.loc[["spot", "cambio", "taxa"], ["spot", "cambio", "taxa"]],
                                      self.base.matriz)
        np.linalg.cholesky(c.matriz.to_numpy())
        self.assertEqual(c.premissas, (("vol", 0.008, -0.7, "spot"), ("spread", 2.0, 0.0, "spot")))
        erros = [(c, "vol", {"desvio": 0.01}),                         # já está na covariância
                 (self.base, "dolar", {"desvio": 0.01}),               # fator desconhecido
                 (self.base, "vol", {"desvio": 0.01, "correlacao": 1.0}),  # matriz singular
                 (self.base, "spread", {"desvio": 0.0}),
                 (self.base, "vol", {"desvio": 0.01, "correlacao": -0.5, "com": "vol"})]  # `com` sem histórico
        for cov, fator, kw in erros:
            with self.subTest(fator=fator, **kw), self.assertRaises(ValueError):
                com_premissa(cov, fator, **kw)

    def test_var_do_coe_quanto_por_fator(self):
        cen = cenarios_fatores("SPX", SPOT_SPX, self.cov, n=100_000, par="USDBRL", cambio=CAMBIO)
        tabela, r = var_fatores(self.coe, self.estado, cen)
        t = tabela.set_index("fator")
        self.assertEqual(list(t.index), ["spot", "cambio", "taxa", "vol", "spread", "soma dos isolados", "conjunto",
                                         "diversificação"])
        # Quanto: o câmbio é fixo no contrato, e o fator câmbio sozinho não mexe no valor.
        self.assertEqual(t.loc["cambio", "var"], 0.0)
        self.assertEqual(t.loc["cambio", "es"], 0.0)
        # Cada fator sozinho, na ordem de grandeza da grega: |grega| × desvio × 2,33.
        g = gregas(self.coe, self.estado)
        self.assertAlmostEqual(t.loc["spot", "var"] / (abs(g.delta["SPX"]) * SPOT_SPX * 0.010 * Z99), 1.0, delta=0.1)
        self.assertAlmostEqual(t.loc["vol", "var"] / (abs(g.vega["SPX"]) * 0.8 * Z99), 1.0, delta=0.1)
        # A `CurvaChocada` desloca a taxa efetiva; o DV01 da `CurvaPlana`, a contínua: 1 bp efetivo = e^(−r) bp
        # contínuo.
        dv01_efetivo = abs(g.dv01["BRL"]) * math.exp(-0.138)
        self.assertAlmostEqual(t.loc["taxa", "var"] / (dv01_efetivo * 6.0 * Z99), 1.0, delta=0.05)
        self.assertAlmostEqual(t.loc["spread", "var"] / (abs(g.cs01) * 2.0 * Z99), 1.0, delta=0.1)
        self.assertLess(t.loc["conjunto", "var"], t.loc["soma dos isolados", "var"])
        self.assertGreaterEqual(r["conjunto"].es, r["conjunto"].var)

    def test_cambio_com_delta(self):
        cen = cenarios_fatores("SPX", SPOT_SPX, self.cov, n=200_000, par="USDBRL", cambio=CAMBIO)
        tabela, _ = var_fatores(_Dolares(), self.estado, cen)
        t = tabela.set_index("fator")
        # US$ 1 milhão perde quando o câmbio cai: VaR = N·X_0·(1 − exp(−2,326·σ − σ²/2)).
        exato = NOMINAL * CAMBIO * (1.0 - math.exp(-Z99 * 0.008 - 0.5 * 0.008**2))
        self.assertAlmostEqual(t.loc["cambio", "var"] / exato, 1.0, delta=0.02)
        self.assertEqual(t.loc["spot", "var"], 0.0)
        self.assertAlmostEqual(t.loc["conjunto", "var"], t.loc["cambio", "var"], delta=1e-9)
        # Cenários e estado precisam partir do mesmo câmbio, e o câmbio precisa do par.
        with self.assertRaises(ValueError):
            var_fatores(_Dolares(), self.estado.com_cambio("USDBRL", 5.0), cen)
        with self.assertRaises(ValueError):
            cenarios_fatores("SPX", SPOT_SPX, self.cov, n=10)

    def test_cenarios_historicos_com_cambio_e_spread(self):
        datas = pd.bdate_range("2026-10-01", periods=4)
        v = pd.DataFrame({"du": 1, "spot": [0.01, -0.05, 0.002, 0.03], "cambio": [-0.004, 0.03, 0.0, -0.02],
                          "taxa": [2.0, 30.0, -1.0, -10.0], "spread": [0.0, 15.0, 0.0, -5.0]}, index=datas)
        base = float(self.coe.valor(self.estado))
        tabela = pnl_historico(self.coe, self.estado, v, ativo="SPX")
        self.assertEqual(list(tabela.columns), ["du", "spot", "cambio", "taxa", "spread", "pnl"])
        self.assertEqual(tabela.index[0], datas[1])
        for data, linha in v.iterrows():  # um cenário por vez
            e = (self.estado.com_spot("SPX", SPOT_SPX * math.exp(linha["spot"]))
                 .com_cambio("USDBRL", CAMBIO * math.exp(linha["cambio"]))
                 .com_curva("BRL", CurvaChocada(self.estado.curva("BRL"), linha["taxa"]))
                 .com_spread(100.0 + linha["spread"]))
            self.assertAlmostEqual(tabela.loc[data, "pnl"], float(self.coe.valor(e)) - base, places=6)
        # Os dólares só sentem o câmbio, e exatamente: N·X_0·(e^r − 1).
        dolares = pnl_historico(_Dolares(), self.estado, v, ativo="SPX")
        for data, linha in v.iterrows():
            self.assertAlmostEqual(dolares.loc[data, "pnl"], NOMINAL * CAMBIO * math.expm1(linha["cambio"]), places=6)
        # Só os fatores pedidos; o resto fica como hoje.
        so_spot = pnl_historico(self.coe, self.estado, v, ativo="SPX", fatores=("spot",))
        e = self.estado.com_spot("SPX", SPOT_SPX * math.exp(-0.05))
        self.assertAlmostEqual(so_spot.loc[datas[1], "pnl"], float(self.coe.valor(e)) - base, places=6)
        with self.assertRaises(ValueError):
            pnl_historico(self.coe, self.estado, v, ativo="SPX", fatores=("spot", "dolar"))

    def test_covariancia_das_variacoes_com_cambio(self):
        rng = np.random.default_rng(7)
        x = rng.multivariate_normal(np.zeros(3), self.base.matriz.to_numpy(), size=4000)
        v = pd.DataFrame(x, columns=["spot", "cambio", "taxa"], index=pd.bdate_range("2010-01-01", periods=4000))
        v.insert(0, "du", 1)
        c = covariancia_ewma(v, lam=0.999)
        self.assertEqual(c.fatores, ("spot", "cambio", "taxa"))
        np.testing.assert_allclose(c.correlacoes.to_numpy(), self.base.correlacoes.to_numpy(), atol=0.08)


if __name__ == "__main__":
    unittest.main()
