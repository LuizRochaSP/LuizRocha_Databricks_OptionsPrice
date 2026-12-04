"""Ajuste conjunto do sorriso do Ibovespa (B4): `produtos.sorriso`, `estado_ibov(forma_sorriso=...)`,
`risco.formas_diarias` e `estados_diarios(superficie="ajustada")`.

Um sorriso sintético com a forma do modelo (vol = a(T) + b·x + c·x², x = k/√T): o ajuste recupera os coeficientes,
tira um ponto fora, respeita a forma dada, monta a grade e tira o vencimento que quebra o calendário. Depois, o
estado do IBOV com a superfície ajustada e a série diária com a forma mediana, sem olhar o futuro.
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

from ibov_barrier.produtos.sorriso import (GRADE_K, FormaSorriso, ajustar_sorriso, forma_mediana,
                                           superficie_ajustada)
from tests.test_produtos_rodada import DATA_MERCADO, HAS_DEPS, SPOT, _curva, _metadata, _superficie, _vencimentos
from tests.test_risco_fatores import PREGOES, _gravar

if HAS_DEPS:
    from ibov_barrier.produtos.rodada import (REGRA_FORA_DOS_STRIKES, estado_ibov, forma_recente,
                                              rodadas_aprovadas)
    from ibov_barrier.results_bundle import write_bundle
    from ibov_barrier.risco import estados_diarios, formas_diarias, ler_historico

B, C = -0.08, 0.15
NIVEIS = {5: 0.30, 20: 0.26, 40: 0.24, 60: 0.23, 90: 0.22}
X_PONTOS = np.linspace(-0.8, 0.6, 8)


def _modelo(a: float, k, t: float, b: float = B, c: float = C):
    x = np.asarray(k, dtype=float) / math.sqrt(t)
    return a + b * x + c * x * x


def _sorriso(vencimentos=None, niveis=NIVEIS) -> pd.DataFrame:
    """surface_data com a forma do modelo: puts com k < 0 e calls com k ≥ 0, negócios de 1 a 8, mais uma call dentro
    do dinheiro com vol absurda em cada vencimento (fica fora do ajuste). `vencimentos`: [(DU, T)]; padrão T = DU/252."""
    vencimentos = vencimentos or [(du, du / 252.0) for du in niveis]
    linhas = []
    for du, t in vencimentos:
        a = niveis[du]
        ks = X_PONTOS * math.sqrt(t)
        for i, (k, v) in enumerate(zip(ks, _modelo(a, ks, t))):
            linhas.append({"T": t, "tenor_bd": du, "log_moneyness": k, "implied_vol": v,
                           "option_type": "PUT" if k < 0 else "CALL", "trades": 1 + i})
        linhas.append({"T": t, "tenor_bd": du, "log_moneyness": -0.05, "implied_vol": 0.90, "option_type": "CALL",
                       "trades": 1})
    return pd.DataFrame(linhas)


class TestAjusteSorriso(unittest.TestCase):
    def test_recupera_o_modelo(self):
        aj = ajustar_sorriso(_sorriso())
        self.assertAlmostEqual(aj.forma.b, B, places=10)
        self.assertAlmostEqual(aj.forma.c, C, places=10)
        for du, a in NIVEIS.items():
            if du >= 10:
                self.assertAlmostEqual(aj.niveis[du / 252.0], a, places=10)
                self.assertEqual(aj.pontos[du / 252.0], 8)   # a call dentro do dinheiro ficou de fora
                self.assertEqual(aj.du[du / 252.0], du)
        self.assertNotIn(5 / 252.0, aj.niveis)  # mais curto que MIN_DU_AJUSTE
        self.assertEqual((aj.fora, aj.total_pontos), (0, 32))
        self.assertAlmostEqual(aj.rms, 0.0, places=10)
        self.assertAlmostEqual(aj.x_min, -0.8, places=12)
        self.assertAlmostEqual(aj.x_max, 0.6, places=12)

    def test_ponto_fora(self):
        s = _sorriso()
        i = s.index[(s["tenor_bd"] == 40) & (s["option_type"] == "PUT")][1]
        s.loc[i, "implied_vol"] += 0.10
        aj = ajustar_sorriso(s)
        self.assertEqual(aj.fora, 1)
        self.assertEqual(aj.pontos[40 / 252.0], 7)
        self.assertAlmostEqual(aj.forma.b, B, places=10)
        self.assertAlmostEqual(aj.forma.c, C, places=10)
        self.assertAlmostEqual(aj.niveis[40 / 252.0], 0.24, places=10)

    def test_forma_dada(self):
        s = _sorriso()
        forma = FormaSorriso(-0.07, 0.14)  # perto da verdadeira: a diferença fica abaixo do limite da 2ª passada
        aj = ajustar_sorriso(s, forma)
        self.assertEqual(aj.forma, forma)
        self.assertEqual(aj.fora, 0)
        # Longe dela, os pontos das pontas viram pontos fora.
        self.assertGreater(ajustar_sorriso(s, FormaSorriso(-0.05, 0.10)).fora, 0)
        # O nível é a média de vol − b·x − c·x² pesada pelos negócios, à mão, no vencimento de 60 DU.
        p = s[(s["tenor_bd"] == 60) & ~((s["option_type"] == "CALL") & (s["log_moneyness"] < 0))]
        x = p["log_moneyness"] / math.sqrt(60 / 252.0)
        y = p["implied_vol"] - forma.b * x - forma.c * x * x
        self.assertAlmostEqual(aj.niveis[60 / 252.0], float(np.average(y, weights=p["trades"])), places=12)

    def test_grade(self):
        s = _sorriso()
        aj = ajustar_sorriso(s)
        g = superficie_ajustada(s, aj)
        self.assertEqual(g.attrs["fora_do_calendario"], [])
        curtos = g[g["tenor_bd"] < 10]
        self.assertEqual(len(curtos), 9)  # o vencimento de 5 DU fica com os pontos do dia, como estão
        np.testing.assert_allclose(curtos["implied_vol"].to_numpy(),
                                   s.loc[s["tenor_bd"] == 5, "implied_vol"].to_numpy())
        t = 60 / 252.0
        f = g[g["tenor_bd"] == 60]
        esperado = GRADE_K[(GRADE_K / math.sqrt(t) >= -0.8 - 1e-12) & (GRADE_K / math.sqrt(t) <= 0.6 + 1e-12)]
        np.testing.assert_allclose(f["log_moneyness"].to_numpy(), esperado)
        np.testing.assert_allclose(f["implied_vol"].to_numpy(), _modelo(0.23, esperado, t), atol=1e-10)
        self.assertTrue(((f["option_type"] == "CALL") == (f["log_moneyness"] >= 0)).all())
        self.assertEqual(sorted(g["tenor_bd"].unique().tolist()), [5, 20, 40, 60, 90])
        # Com mais pontos exigidos que os do dia, só sobram os curtos.
        self.assertEqual(sorted(superficie_ajustada(s, aj, min_pontos_nivel=9)["tenor_bd"].unique()), [5])

    def test_arbitragem_de_calendario(self):
        # Um vencimento de 50 DU com um ponto só, a 60%: a variância total ATM cai dele para o de 60 DU.
        s = pd.concat([_sorriso(), pd.DataFrame([{"T": 50 / 252.0, "tenor_bd": 50, "log_moneyness": -0.02,
                                                  "implied_vol": 0.60, "option_type": "PUT", "trades": 1}])],
                      ignore_index=True)
        aj = ajustar_sorriso(s)
        self.assertEqual(aj.pontos[50 / 252.0], 1)
        self.assertAlmostEqual(aj.forma.b, B, places=10)  # o nível absorve o ponto: a forma não muda
        # Com a regra de 3 pontos, ele nem é candidato.
        g = superficie_ajustada(s, aj)
        self.assertEqual(g.attrs["fora_do_calendario"], [])
        self.assertNotIn(50, g["tenor_bd"].tolist())
        # Com nível de 1 ponto (a regra até 03/12/2026), a do calendário o tira.
        g = superficie_ajustada(s, aj, min_pontos_nivel=1)
        self.assertEqual(g.attrs["fora_do_calendario"], [50])
        self.assertNotIn(50, g["tenor_bd"].tolist())
        # Sem a regra do calendário, ele fica.
        self.assertIn(50, superficie_ajustada(s, aj, min_pontos_nivel=1,
                                              tolerancia_calendario=float("inf"))["tenor_bd"].tolist())

    def test_mediana_e_erros(self):
        m = forma_mediana([FormaSorriso(1.0, 10.0), FormaSorriso(3.0, 30.0), FormaSorriso(2.0, 20.0)])
        self.assertEqual(m, FormaSorriso(2.0, 20.0))
        with self.assertRaises(ValueError):
            forma_mediana([])
        with self.assertRaises(ValueError):
            ajustar_sorriso(_sorriso().query("tenor_bd < 10"))  # nenhum ponto com 10 DU ou mais
        # Sem tipo e sem negócios: todos os pontos entram, com peso igual.
        s = _sorriso().drop(columns=["option_type", "trades"])
        s = s[s["implied_vol"] < 0.5]
        aj = ajustar_sorriso(s)
        self.assertAlmostEqual(aj.forma.b, B, places=10)
        g = superficie_ajustada(s, aj)
        self.assertEqual(set(g.loc[g["tenor_bd"] < 10, "option_type"]), {""})


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestEstadoAjustado(unittest.TestCase):
    def _objetos(self):
        niveis = {du: 0.25 - 0.01 * i for i, du in enumerate(d for d, _ in _vencimentos())}
        return {"metadata": _metadata(), "curve": _curva(), "surface_data": _sorriso(_vencimentos(), niveis)}, niveis

    def test_estado_ibov_com_forma(self):
        objetos, niveis = self._objetos()
        estado = estado_ibov(objetos, forma_sorriso=FormaSorriso(B, C))
        sup = estado.ativo("IBOV").vol
        self.assertTrue(any(a.startswith("Superfície ajustada: forma b = -0.0800, c = +0.1500") for a in sup.avisos))
        for v in sup.vencimentos:
            # A grade inteira fica (a limpeza não tira nada de um sorriso liso) e a vol é a do modelo.
            esperado = GRADE_K[(GRADE_K / math.sqrt(v.t) >= -0.8 - 1e-12) & (GRADE_K / math.sqrt(v.t) <= 0.6 + 1e-12)]
            np.testing.assert_allclose(v.k, esperado)
            np.testing.assert_allclose(v.vols, _modelo(niveis[v.dias_uteis], esperado, v.t), atol=1e-10)
        # O cap de 120% num COE de 108 DU fica dentro dos strikes da grade.
        self.assertNotIn(REGRA_FORA_DOS_STRIKES, sup.com_regra(1.2 * SPOT, 108 / 252)[1])
        # Sem forma, a superfície é a dos pontos do dia.
        sem = estado_ibov(objetos).ativo("IBOV").vol
        self.assertFalse(any(a.startswith("Superfície ajustada") for a in sem.avisos))
        np.testing.assert_allclose(sem.vencimentos[0].k, np.sort(X_PONTOS * math.sqrt(sem.vencimentos[0].t)))


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestSerieAjustada(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        for p in PREGOES:
            _gravar(Path(cls._tmp.name), *p)
        cls.h = ler_historico(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_formas_diarias(self):
        f = formas_diarias(self.h)
        self.assertEqual(len(f), 4)
        self.assertEqual(f["motivo"].tolist(), [""] * 4)
        self.assertTrue(f["market_date"].is_monotonic_increasing)
        for i in range(4):  # a mediana do dia e dos anteriores, nunca dos seguintes
            self.assertAlmostEqual(f["forma_b"].iloc[i], float(np.median(f["b"].iloc[:i + 1])), places=12)
            self.assertAlmostEqual(f["forma_c"].iloc[i], float(np.median(f["c"].iloc[:i + 1])), places=12)
        dois = formas_diarias(self.h, janela=2)
        self.assertAlmostEqual(dois["forma_b"].iloc[3], float(np.median(f["b"].iloc[2:4])), places=12)
        with self.assertRaises(ValueError):
            formas_diarias(self.h, janela=0)

    def test_estados_ajustados(self):
        f = formas_diarias(self.h)
        rodada, _ = estados_diarios(self.h)
        ajustados, descartadas = estados_diarios(self.h, superficie="ajustada")
        self.assertEqual(descartadas, [])
        self.assertEqual([d for d, _, _ in ajustados], [d for d, _, _ in rodada])
        for (_, _, e), b in zip(ajustados, f["forma_b"]):
            self.assertTrue(any(a.startswith(f"Superfície ajustada: forma b = {b:+.4f}")
                                for a in e.ativo("IBOV").vol.avisos))
        # O skew do fixture é o mesmo em k em todos os prazos (não cai com 1/√T, como no modelo): o ajuste erra até
        # ~1,4 ponto de vol (rms de 1,56 ponto), mas fica perto no strike, no ATM e no cap.
        for (_, _, e0), (_, _, e1) in zip(rodada, ajustados):
            for strike in (0.9 * SPOT, SPOT, 1.2 * SPOT):
                for prazo in (0.25, 0.5):
                    self.assertAlmostEqual(float(e1.ativo("IBOV").vol_em(strike, prazo)),
                                           float(e0.ativo("IBOV").vol_em(strike, prazo)), delta=0.015)
        with self.assertRaises(ValueError):
            estados_diarios(self.h, superficie="outra")

    def test_forma_recente_igual_a_do_historico(self):
        # O preço (notebook 12 e app) lê só as rodadas da janela; o risco, o histórico inteiro: a forma é a mesma.
        f = formas_diarias(self.h)
        for i, data in enumerate(f["market_date"]):
            forma, prov = forma_recente(self._tmp.name, ate=data.date())
            self.assertAlmostEqual(forma.b, f["forma_b"].iloc[i], places=12)
            self.assertAlmostEqual(forma.c, f["forma_c"].iloc[i], places=12)
            self.assertEqual((prov["forma_pregoes"], prov["forma_ate"]), (i + 1, data.date().isoformat()))
            self.assertEqual(prov["forma_de"], f["market_date"].iloc[0].date().isoformat())
        ultima = f["market_date"].iloc[-1].date()
        forma, prov = forma_recente(self._tmp.name, ate=ultima, janela=2)
        self.assertAlmostEqual(forma.b, formas_diarias(self.h, janela=2)["forma_b"].iloc[-1], places=12)
        self.assertEqual(prov["forma_pregoes"], 2)
        with self.assertRaises(ValueError):
            forma_recente(self._tmp.name, ate=date(2020, 1, 2))  # nenhuma rodada até essa data
        with self.assertRaises(ValueError):
            forma_recente(self._tmp.name, ate=ultima, janela=0)

    def test_rodadas_aprovadas(self):
        datas = [r.data_mercado for r, _ in rodadas_aprovadas(self._tmp.name)]
        self.assertEqual(datas, sorted(datas, reverse=True))
        self.assertEqual(len(datas), 4)
        ate = [r.data_mercado for r, _ in rodadas_aprovadas(self._tmp.name, ate=datas[1])]
        self.assertEqual(ate, datas[1:])

    def test_pregao_sem_mercado(self):
        # Um pregão a mais (24/11 + 3 dias) com a curva quebrada: sem mercado, ele fica sem forma e não entra na
        # mediana dos seguintes.
        with tempfile.TemporaryDirectory() as tmp:
            for p in PREGOES:
                _gravar(Path(tmp), *p)
            curva = _curva()
            curva.loc[1:, "r_cont"] = np.nan
            data = (DATA_MERCADO + timedelta(days=3)).isoformat()
            results = Path(tmp) / "RESULTS_superficieVol_20261123_210000.csv"
            write_bundle(results, {"metadata": _metadata(data), "curve": curva, "surface_data": _superficie()})
            (Path(tmp) / "VALIDATION_superficieVol_20261123_210000.json").write_text(json.dumps({
                "schema_version": 1, "decision": "APROVADO", "approved_for_risk": True, "fail_count": 0,
                "warn_count": 0, "results_file": results.name, "market_date": data,
                "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest()}), encoding="utf-8")
            h = ler_historico(tmp)
            f = formas_diarias(h)
            self.assertEqual(len(f), 5)
            quebrado = f[f["market_date"] == pd.Timestamp(data)].iloc[0]
            self.assertIn("vértices", quebrado["motivo"])
            self.assertTrue(np.isnan(quebrado["b"]))
            bons = f[f["motivo"] == ""]
            self.assertAlmostEqual(f["forma_b"].iloc[-1], float(np.median(bons["b"])), places=12)
            estados, descartadas = estados_diarios(h, superficie="ajustada")
            self.assertEqual(len(estados), 4)
            self.assertEqual([d["market_date"] for d in descartadas], [pd.Timestamp(data)])
            # O preço pula o mesmo pregão.
            forma, prov = forma_recente(tmp, ate=f["market_date"].iloc[-1].date())
            self.assertAlmostEqual(forma.b, f["forma_b"].iloc[-1], places=12)
            self.assertTrue(any(x.startswith(data) and "vértices" in x for x in prov["forma_pulados"]))
            # Uma validação reprovada mais nova da mesma data não esconde a aprovada; fica como pulada.
            (Path(tmp) / "VALIDATION_superficieVol_20261130_210000.json").write_text(json.dumps({
                "schema_version": 1, "decision": "REPROVADO", "approved_for_risk": False, "fail_count": 2,
                "warn_count": 0, "results_file": results.name, "market_date": data}), encoding="utf-8")
            lista = list(rodadas_aprovadas(tmp))
            self.assertIsNone(lista[0][0])
            self.assertIn("não aprovada para risco", lista[0][1])
            self.assertEqual(sum(r is not None for r, _ in lista), 5)

    def test_janela_por_data_de_mercado(self):
        # O pregão 0 refeito depois do pregão 4 (carimbo mais novo, outra inclinação): ele troca a rodada da data 0,
        # mas não entra na janela de 2 no lugar do pregão 2. A janela é a das datas de mercado, como no risco. Cada
        # pregão tem outra inclinação, para a mediana mudar com a janela (no fixture de cima, a forma é a mesma).
        with tempfile.TemporaryDirectory() as tmp:
            for dias, quando, inclinacao in ((0, (0, 21), 0.00), (1, (1, 21), 0.05), (2, (2, 21), -0.04),
                                             (4, (4, 21), 0.10), (0, (5, 9), -0.12)):
                _gravar_inclinado(Path(tmp), dias, quando, inclinacao)
            f = formas_diarias(ler_historico(tmp), janela=2)
            self.assertEqual(len(f), 4)
            self.assertEqual(len(set(np.round(f["b"], 6))), 4)
            pasta = _Contadora(tmp)
            for i, data in enumerate(f["market_date"]):
                forma, prov = forma_recente(pasta, ate=data.date(), janela=2)
                self.assertAlmostEqual(forma.b, f["forma_b"].iloc[i], places=12)
                self.assertAlmostEqual(forma.c, f["forma_c"].iloc[i], places=12)
                self.assertEqual(prov["forma_de"], f["market_date"].iloc[max(i - 1, 0)].date().isoformat())
            # No último pregão: lê a refeita (data 0), o 4 e o 2 (validação e RESULTS de cada), e para no carimbo
            # do pregão 1, anterior à data 2: as datas mais antigas não entram na janela.
            pasta.leituras = 0
            forma_recente(pasta, ate=f["market_date"].iloc[-1].date(), janela=2)
            self.assertEqual(pasta.leituras, 6)


def _gravar_inclinado(pasta: Path, dias: int, quando: tuple[int, int], inclinacao: float) -> None:
    """Uma rodada aprovada do pregão `DATA_MERCADO + dias`, executada `quando = (dias, hora)` depois de
    DATA_MERCADO, com o skew do fixture somado de `inclinacao` × k."""
    data = (DATA_MERCADO + timedelta(days=dias)).isoformat()
    execucao = DATA_MERCADO + timedelta(days=quando[0])
    carimbo = f"{execucao:%Y%m%d}_{quando[1]:02d}0000"
    sup = _superficie()
    sup["implied_vol"] = sup["implied_vol"] + inclinacao * sup["log_moneyness"]
    results = pasta / f"RESULTS_superficieVol_{carimbo}.csv"
    write_bundle(results, {"metadata": _metadata(data), "curve": _curva(), "surface_data": sup})
    (pasta / f"VALIDATION_superficieVol_{carimbo}.json").write_text(json.dumps({
        "schema_version": 1, "decision": "APROVADO", "approved_for_risk": True, "fail_count": 0, "warn_count": 0,
        "results_file": results.name, "market_date": data,
        "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest()}), encoding="utf-8")


class _Contadora:
    """A pasta local, contando as leituras (como os downloads do app pelo SDK)."""

    def __init__(self, base):
        from ibov_barrier.produtos.rodada import como_pasta

        self._pasta, self.leituras = como_pasta(base), 0

    def nomes(self):
        return self._pasta.nomes()

    def ler(self, nome):
        self.leituras += 1
        return self._pasta.ler(nome)

    def caminho(self, nome):
        return self._pasta.caminho(nome)


if __name__ == "__main__":
    unittest.main()
