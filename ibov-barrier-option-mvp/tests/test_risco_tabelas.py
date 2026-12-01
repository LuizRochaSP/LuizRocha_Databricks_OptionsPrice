"""Leitor do histórico (B0 do plano de COE): `ibov_barrier.risco.tabelas`.

Uma pasta de resultados sintética com:
- Ibovespa: duas rodadas aprovadas do mesmo pregão (a esteira e o job das 08h), uma reprovada, uma com o RESULTS
  alterado depois da validação, uma sem validação e um RESULTS ilegível; o RISK do notebook 03 de uma delas;
- S&P 500: uma rodada aprovada; Quanto: um RESULTS do 09; e uma validação que aponta para um RESULTS ausente.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from tests.test_produtos_rodada import DATA_MERCADO, HAS_DEPS, SPOT, _gravar_rodada

if HAS_DEPS:
    from ibov_barrier.produtos import PastaLocal
    from ibov_barrier.results_bundle import write_bundle
    from ibov_barrier.risco import Historico, diario, ler_historico
    from tests.test_produtos_spx import CAMBIO, DATA, RHO, VOL_CAMBIO, _objetos_spx

SEGUINTE = (DATA_MERCADO + timedelta(days=1)).isoformat()
TERCEIRO = (DATA_MERCADO + timedelta(days=2)).isoformat()
QUARTO = (DATA_MERCADO + timedelta(days=3)).isoformat()


def _montar(pasta: Path) -> None:
    _gravar_rodada(pasta, "20261124_210000")                     # esteira das 21h
    _gravar_rodada(pasta, "20261125_080000")                     # o job das 08h repete o pregão
    _gravar_rodada(pasta, "20261125_210000", decisao="REPROVADO", fail=1, market_date=SEGUINTE)
    _gravar_rodada(pasta, "20261126_210000", sha="0" * 64, market_date=TERCEIRO)
    _gravar_rodada(pasta, "20261127_210000", market_date=QUARTO)
    (pasta / "VALIDATION_superficieVol_20261127_210000.json").unlink()  # sem validação
    (pasta / "RESULTS_superficieVol_20261123_080000.csv").write_bytes(b"lixo")  # ilegivel
    (pasta / "RISK_superficieVol_20261125_080000.json").write_text(json.dumps({
        "schema_version": 1, "results_file": "RESULTS_superficieVol_20261125_080000.csv",
        "metrics": {"var": 5855.12, "expected_shortfall": 6786.5, "delta": 0.9255, "scenarios": 100000}}),
        encoding="utf-8")

    results = pasta / "RESULTS_spx_superficie_20261128_100500.csv"
    write_bundle(results, _objetos_spx())
    (pasta / "VALIDATION_spx_superficie_20261128_100500.json").write_text(json.dumps({
        "schema_version": 1, "results_file": results.name, "market_date": DATA.isoformat(),
        "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest(), "decision": "APROVADO COM RESSALVAS",
        "approved_for_risk": True, "fail_count": 0, "pass_count": 20, "warn_count": 1}), encoding="utf-8")
    write_bundle(pasta / "RESULTS_quanto_20261128_101000.csv",
                 {"metadata": {"market_date": DATA, "X0": CAMBIO, "vol_fx": VOL_CAMBIO, "rho": RHO,
                               "janela_rho": "completo", "ptax_source": "SGS"}})
    (pasta / "VALIDATION_spx_superficie_20261129_100000.json").write_text(json.dumps({
        "schema_version": 1, "results_file": "RESULTS_spx_superficie_20261129_100000.csv"}), encoding="utf-8")
    (pasta / "anotacoes.txt").write_text("fora do padrão", encoding="utf-8")


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestLerHistorico(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.pasta = Path(cls._tmp.name)
        _montar(cls.pasta)
        cls.h = ler_historico(cls.pasta)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def linha(self, mercado, run_id) -> pd.Series:
        e = self.h.execucoes
        return e[(e["mercado"] == mercado) & (e["run_id"] == run_id)].iloc[0]

    def test_uma_linha_por_results_legivel(self):
        e = self.h.execucoes
        self.assertEqual(sorted(zip(e["mercado"], e["run_id"])),
                         [("ibov", "20261124_210000"), ("ibov", "20261125_080000"), ("ibov", "20261125_210000"),
                          ("ibov", "20261126_210000"), ("ibov", "20261127_210000"), ("quanto", "20261128_101000"),
                          ("spx", "20261128_100500")])
        self.assertTrue(set(["run_id", "mercado", "market_date"]).issubset(e.columns))
        self.assertEqual(self.linha("ibov", "20261124_210000")["market_date"], pd.Timestamp(DATA_MERCADO))
        self.assertEqual(self.linha("spx", "20261128_100500")["market_date"], pd.Timestamp(DATA))
        self.assertEqual(self.linha("ibov", "20261124_210000")["spot"], SPOT)
        self.assertEqual(self.linha("ibov", "20261124_210000")["executado_em"], pd.Timestamp(2026, 11, 24, 21))

    def test_aprovacao_com_as_regras_do_motor(self):
        casos = {("ibov", "20261124_210000"): (True, None), ("ibov", "20261125_080000"): (True, None),
                 ("ibov", "20261125_210000"): (False, "não aprovada para risco (FAIL=1)"),
                 ("ibov", "20261126_210000"): (False, "SHA-256 divergente: o RESULTS mudou depois da validação"),
                 ("ibov", "20261127_210000"): (False, "sem validação"), ("spx", "20261128_100500"): (True, None),
                 ("quanto", "20261128_101000"): (True, None)}
        for (mercado, run_id), (aprovada, motivo) in casos.items():
            with self.subTest(mercado=mercado, run_id=run_id):
                linha = self.linha(mercado, run_id)
                self.assertIs(bool(linha["aprovada"]), aprovada)
                self.assertEqual(linha["motivo"], motivo)
        self.assertEqual(self.linha("spx", "20261128_100500")["warn_count"], 1)
        self.assertFalse(self.linha("ibov", "20261126_210000")["sha_confere"])
        self.assertTrue(self.linha("ibov", "20261124_210000")["sha_confere"])

    def test_risco_do_notebook_03(self):
        com = self.linha("ibov", "20261125_080000")
        self.assertEqual(com["risk_file"], "RISK_superficieVol_20261125_080000.json")
        self.assertEqual((com["risco_var"], com["risco_expected_shortfall"], com["risco_delta"]),
                         (5855.12, 6786.5, 0.9255))
        self.assertTrue(pd.isna(self.linha("ibov", "20261124_210000")["risco_var"]))

    def test_superficie_e_curva_iguais_as_do_results(self):
        from ibov_barrier.results_bundle import read_bundle

        objetos = read_bundle(self.pasta / "RESULTS_superficieVol_20261124_210000.csv")
        s = self.h.superficie
        ibov = s[(s["mercado"] == "ibov") & (s["run_id"] == "20261124_210000")]
        self.assertEqual(len(ibov), len(objetos["surface_data"]))
        self.assertEqual(sorted(ibov["du"].unique().tolist()), sorted(objetos["surface_data"]["tenor_bd"].unique()))
        self.assertAlmostEqual(float(ibov["vol"].sum()), float(objetos["surface_data"]["implied_vol"].sum()), 12)
        self.assertEqual(self.linha("ibov", "20261124_210000")["pontos_superficie"], len(objetos["surface_data"]))
        spx = s[s["mercado"] == "spx"]
        opcoes = _objetos_spx()["options"]
        self.assertEqual(len(spx), len(opcoes))
        self.assertEqual(spx["vencimento"].iloc[0], pd.Timestamp(opcoes["expiration"].iloc[0]))
        self.assertTrue(spx["du"].isna().all())

        c = self.h.curva
        curva = c[(c["mercado"] == "ibov") & (c["run_id"] == "20261124_210000")]
        self.assertEqual(curva["du"].tolist(), objetos["curve"]["tenor_bd"].tolist())
        self.assertEqual(curva["r"].tolist(), objetos["curve"]["r_cont"].tolist())
        termo = c[c["mercado"] == "spx"]
        self.assertEqual(len(termo), len(_objetos_spx()["forwards"]))
        self.assertTrue(termo["r"].notna().all() and termo["forward"].notna().all())

    def test_quanto(self):
        q = self.h.quanto
        self.assertEqual(len(q), 1)
        self.assertEqual((q["cambio"].iloc[0], q["vol_cambio"].iloc[0], q["correlacao"].iloc[0], q["janela"].iloc[0]),
                         (CAMBIO, VOL_CAMBIO, RHO, "completo"))
        self.assertEqual(q["market_date"].iloc[0], pd.Timestamp(DATA))

    def test_erros_sem_derrubar_a_leitura(self):
        self.assertEqual(len(self.h.erros), 2)
        self.assertIn("RESULTS_superficieVol_20261123_080000.csv: ValueError: RESULTS sem o objeto metadata",
                      self.h.erros)
        self.assertIn("VALIDATION_spx_superficie_20261129_100000.json: aponta para "
                      "RESULTS_spx_superficie_20261129_100000.csv, que não está na pasta", self.h.erros)

    def test_diario_uma_rodada_aprovada_por_pregao(self):
        d = diario(self.h, "ibov")
        self.assertEqual(d.execucoes["run_id"].tolist(), ["20261125_080000"])  # a mais nova do pregão
        self.assertEqual(set(d.superficie["run_id"]), {"20261125_080000"})
        self.assertEqual(set(d.curva["run_id"]), {"20261125_080000"})
        todas = diario(self.h, "ibov", so_aprovadas=False)
        self.assertEqual(todas.execucoes["market_date"].tolist(),
                         [pd.Timestamp(x) for x in (DATA_MERCADO.isoformat(), SEGUINTE, TERCEIRO, QUARTO)])
        self.assertEqual(diario(self.h, "spx").execucoes["run_id"].tolist(), ["20261128_100500"])
        self.assertEqual(len(diario(self.h, "quanto").quanto), 1)
        with self.assertRaises(ValueError):
            diario(self.h, "ouro")

    def test_resumo(self):
        r = self.h.resumo().set_index("mercado")
        self.assertEqual((r.loc["ibov", "execucoes"], r.loc["ibov", "aprovadas"], r.loc["ibov", "datas_de_mercado"]),
                         (5, 2, 1))
        self.assertEqual(r.loc["spx", "ultima"], pd.Timestamp(DATA))

    def test_filtros_de_mercado_e_data(self):
        so_spx = ler_historico(PastaLocal(self.pasta), mercados=("spx",))
        self.assertEqual(set(so_spx.execucoes["mercado"]), {"spx"})
        self.assertTrue(so_spx.quanto.empty)
        # O Ibovespa do fixture é do pregão de 2025: sai pela data de mercado. O RESULTS ilegível foi executado
        # antes de `desde`, então nem é lido.
        recente = ler_historico(self.pasta, desde=date(2026, 11, 24))
        self.assertEqual(set(recente.execucoes["mercado"]), {"spx", "quanto"})
        self.assertFalse(any("superficieVol_20261123" in e for e in recente.erros))
        with self.assertRaises(ValueError):
            ler_historico(self.pasta, mercados=("ibov", "ouro"))

    def test_pasta_vazia(self):
        with tempfile.TemporaryDirectory() as tmp:
            h = ler_historico(tmp)
        self.assertIsInstance(h, Historico)
        self.assertTrue(h.execucoes.empty and h.superficie.empty and h.curva.empty and h.quanto.empty)
        self.assertEqual(list(h.execucoes.columns)[:3], ["run_id", "mercado", "market_date"])
        self.assertTrue(diario(h, "ibov").execucoes.empty)
        self.assertTrue(h.resumo().empty)


if __name__ == "__main__":
    unittest.main()
