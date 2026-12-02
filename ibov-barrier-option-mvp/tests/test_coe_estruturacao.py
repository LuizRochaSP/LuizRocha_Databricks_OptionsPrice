"""Testes da estruturação do notebook 12 (etapa A5 do plano) e da estrutura do notebook.

- `estruturar`: a decomposição é a do A3, o solver é o do A4, as gregas são do COE final (o resolvido, quando há)
  e somam as das pernas; o DV01 por vértice soma o paralelo; vols (cotada e do pricer, com a regra por
  vencimento), cobertura da superfície e avisos (prazo além da superfície e da curva, vol fora dos strikes,
  vencimentos descartados, margem inviável).
- `texto` e `como_dict`: o relatório abre e fecha como os dos outros notebooks, e o JSON é serializável.
- O notebook 12: compila, instala as bibliotecas na primeira célula (com o exchange-calendars do projeto) e
  reinicia o Python, no ambiente 6.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, datetime
from math import log
from pathlib import Path

import numpy as np

from tests.test_produtos_rodada import HAS_DEPS, SPOT, _gravar_rodada

if HAS_DEPS:
    from ibov_barrier.coe import COE, Participacao, custos_no_prazo, estruturar, percentual_cdi_de_spread
    from ibov_barrier.produtos import CurvaPlana, EstadoMercado, MercadoAtivo, estado_ibov, ultima_rodada_aprovada

NOTEBOOK = Path(__file__).resolve().parents[1] / "databricks" / "rotinas" / "12_coe_estruturacao.py"
CUSTOS = dict(custo_distribuicao=0.03, custo_operacional=0.005, reservas=0.005)


def _ts(**campos):
    base = dict(ativo="IBOV", nivel_inicial=SPOT, vencimento=0.75, nominal=1_000_000.0, participacao=1.0, cap=0.2)
    base.update(campos)
    return Participacao(**base)


@unittest.skipUnless(HAS_DEPS, "scipy ou exchange_calendars ausente")
class TestEstruturar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        _gravar_rodada(Path(cls._tmp.name), "20261124_190000")
        cls.rodada = ultima_rodada_aprovada(cls._tmp.name)
        cls.e = estado_ibov(cls.rodada, spread_emissor_bp=100.0)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_sem_solver(self):
        ts = _ts()
        est = estruturar(ts, self.e, **CUSTOS)
        self.assertIsNone(est.solucao)
        self.assertIs(est.termsheet_final, ts)
        self.assertEqual(est.decomposicao, COE(ts).decompor(self.e, **CUSTOS))
        self.assertEqual(est.decomposicao_final, est.decomposicao)
        self.assertEqual(set(est.gregas), {"COE", "Título", "Opções"})
        self.assertAlmostEqual(est.gregas["COE"].valor, float(COE(ts).valor(self.e)), places=6)

    def test_decompor_em_e_relatorio(self):
        from ibov_barrier.coe import decompor_em
        from ibov_barrier.produtos import forma_recente

        est = estruturar(_ts(), self.e, parametro="participacao", margem_alvo=0.01, **CUSTOS)
        final = est.decomposicao_final
        # No mesmo mercado, é a decomposição final.
        self.assertAlmostEqual(decompor_em(est, self.e).margem, final.margem, places=6)
        self.assertAlmostEqual(decompor_em(est, self.e).opcoes, final.opcoes, places=6)
        # Na superfície ajustada: o mesmo título (mesma curva e spread), outras opções.
        forma, info = forma_recente(self._tmp.name, ate=self.rodada.data_mercado)
        ajustado = estado_ibov(self.rodada, spread_emissor_bp=100.0, forma_sorriso=forma)
        outra = decompor_em(est, ajustado)
        self.assertAlmostEqual(outra.titulo, final.titulo, places=6)
        self.assertNotAlmostEqual(outra.opcoes, final.opcoes, places=0)
        self.assertAlmostEqual(outra.margem - final.margem, final.opcoes - outra.opcoes, places=6)
        texto = est.texto(proveniencia={**self.rodada.proveniencia(), **info})
        self.assertIn("Vol: superfície ajustada, com a forma do sorriso pela mediana de 1 pregão (", texto)
        self.assertNotIn("Vol: superfície ajustada", est.texto(proveniencia=self.rodada.proveniencia()))

    def test_gregas_do_coe_somam_as_das_pernas(self):
        est = estruturar(_ts(), self.e, **CUSTOS)
        coe, titulo, opcoes = (est.gregas[p] for p in ("COE", "Título", "Opções"))
        self.assertAlmostEqual(coe.delta["IBOV"], opcoes.delta["IBOV"], places=9)
        self.assertAlmostEqual(coe.vega["IBOV"], opcoes.vega["IBOV"], places=6)
        self.assertAlmostEqual(coe.dv01["BRL"], titulo.dv01["BRL"] + opcoes.dv01["BRL"], places=6)
        self.assertAlmostEqual(coe.cs01, titulo.cs01, places=6)
        self.assertAlmostEqual(coe.theta, titulo.theta + opcoes.theta, places=6)
        self.assertAlmostEqual(sum(est.dv01_vertices.values()), coe.dv01["BRL"], places=6)

    def test_com_solver_as_gregas_sao_do_resolvido(self):
        est = estruturar(_ts(), self.e, parametro="participacao", margem_alvo=0.02, **CUSTOS)
        self.assertTrue(est.solucao.viavel)
        self.assertEqual(est.termsheet_final, est.solucao.termsheet)
        self.assertAlmostEqual(est.decomposicao_final.margem, 20_000.0, delta=1e-4)
        self.assertAlmostEqual(est.gregas["COE"].valor, float(COE(est.termsheet_final).valor(self.e)), places=6)
        self.assertNotAlmostEqual(est.termsheet_final.participacao, 1.0, places=3)

    def test_inviavel_avisa_e_fica_no_digitado(self):
        est = estruturar(_ts(), self.e, parametro="cap", margem_alvo=0.30, **CUSTOS)
        self.assertEqual(est.solucao.situacao, "inviavel")
        self.assertEqual(est.termsheet_final, _ts())
        self.assertTrue(any(a.startswith("Solver: Margem de 30% inviável") for a in est.avisos))

    def test_mercado_taxas_e_vols(self):
        ts = _ts()
        est = estruturar(ts, self.e, **CUSTOS)
        curva = self.e.curva("BRL")
        self.assertAlmostEqual(est.taxa_pre, curva.fator_desconto(0.75) ** (-1 / 0.75) - 1.0, places=12)
        self.assertAlmostEqual(est.percentual_cdi, percentual_cdi_de_spread(curva, 100.0, 0.75), places=9)
        superficie = self.e.ativo("IBOV").vol
        self.assertEqual([v.rotulo for v in est.vols], ["strike", "cap"])
        for v, nivel in zip(est.vols, (SPOT, 1.2 * SPOT)):
            self.assertAlmostEqual(v.nivel, nivel)
            self.assertAlmostEqual(v.vol, superficie.cotada(nivel, 0.75)[0], places=12)
            self.assertAlmostEqual(v.vol_pricer, superficie(nivel, 0.75), places=12)
            self.assertAlmostEqual(v.t_superficie, superficie.tempo_superficie(0.75), places=14)
            self.assertEqual(v.regra, "interpolada")
        self.assertEqual(est.avisos, ())

    def test_avisos_de_prazo_e_de_strikes(self):
        alem = estruturar(_ts(vencimento=1.5), self.e, **CUSTOS)
        self.assertTrue(any("último vencimento da regra da vol (252 DU)" in a and "plana em T" in a
                            for a in alem.avisos))
        self.assertFalse(any(a.startswith("Vol do") for a in alem.avisos))  # strike e cap dentro dos strikes
        curva = estruturar(_ts(vencimento=600 / 252), self.e, **CUSTOS)
        self.assertTrue(any("último vértice DI (504 DU)" in a for a in curva.avisos))
        fora = estruturar(_ts(strike=0.6, cap=None, vencimento=0.5), self.e, **CUSTOS)
        self.assertEqual(fora.vols[0].regra, "fora dos strikes (vol plana em k)")
        self.assertTrue(any(a.startswith("Vol do strike (nível de 60% do S0) fora dos strikes com dados") for a in fora.avisos))
        com_rodada = estruturar(_ts(), self.e, avisos=["rodada defasada"], **CUSTOS)
        self.assertEqual(com_rodada.avisos[0], "rodada defasada")

    def test_cobertura_e_vencimentos_descartados(self):
        est = estruturar(_ts(), self.e, **CUSTOS)
        self.assertEqual([c["du"] for c in est.cobertura], [25, 63, 126, 252])
        self.assertTrue(all(c["cobre_strike"] and c["cobre_cap"] for c in est.cobertura))
        self.assertEqual(est.prazo_cobertura, 252)
        self.assertEqual(est.min_pontos, 3)
        # A data de cada vencimento: a de mercado mais o T em dias corridos (ACT/365).
        self.assertEqual([c["vencimento"] for c in est.cobertura],
                         ["2026-01-02", "2026-02-27", "2026-06-01", "2026-12-01"])
        estreita = estruturar(_ts(cap=1.0), self.e, **CUSTOS)  # cap de 100%: k acima do último strike
        self.assertIsNone(estreita.prazo_cobertura)
        self.assertTrue(any(a.startswith("Vol do cap (nível de 200% do S0) fora dos strikes") for a in estreita.avisos))
        objetos = dict(self.rodada.objetos)
        sup = objetos["surface_data"]
        objetos["surface_data"] = sup.loc[(sup["tenor_bd"] != 252) | (sup["log_moneyness"] == sup["log_moneyness"].min())]
        com_descarte = estruturar(_ts(), estado_ibov(objetos, spread_emissor_bp=100.0), **CUSTOS)
        self.assertIn("Vencimentos com menos de 3 pontos ficam fora da regra da vol: 252 DU (1 ponto).",
                      com_descarte.avisos)
        self.assertEqual([c["entra"] for c in com_descarte.cobertura], [True, True, True, False])

    def test_data_do_vencimento_separa_o_mesmo_du(self):
        # O S&P 500 vence em 23/12 e em 24/12 (sem pregão na B3): os dois contam 18 DU; a data os separa.
        from ibov_barrier.coe.estruturacao import _com_data

        linhas = _com_data([{"du": 18, "t": 26 / 365}, {"du": 18, "t": 26.73 / 365}], date(2026, 11, 27))
        self.assertEqual([c["vencimento"] for c in linhas], ["2026-12-23", "2026-12-24"])
        self.assertEqual(_com_data([{"du": 18, "t": 0.1}], None), [{"du": 18, "t": 0.1}])

    def test_limpeza_no_relatorio_e_nos_avisos(self):
        objetos = dict(self.rodada.objetos)
        sup = objetos["surface_data"].copy()
        sup["option_type"] = np.where(sup["log_moneyness"] < 0, "PUT", "CALL")
        sup["trades"] = 1
        longo = sup["tenor_bd"] == 252
        sup.loc[longo & np.isclose(sup["log_moneyness"], -0.10), "option_type"] = "CALL"  # dentro do dinheiro
        sup.loc[longo & np.isclose(sup["log_moneyness"], 0.10), "implied_vol"] += 0.15  # a call sobe
        objetos["surface_data"] = sup
        est = estruturar(_ts(), estado_ibov(objetos, spread_emissor_bp=100.0), **CUSTOS)
        linha = est.cobertura[-1]
        self.assertEqual((linha["du"], linha["pontos"], linha["pontos_dados"], linha["dentro_do_dinheiro"],
                          linha["call_subia"]), (252, 11, 13, 1, 1))
        aviso = [a for a in est.avisos if "fora porque a call subia" in a]
        self.assertEqual(len(aviso), 1)
        self.assertTrue(aviso[0].startswith("Vencimento de 252 DU: 1 ponto fora porque a call subia com o strike "
                                            "(arbitragem estática): "))
        self.assertIn("(call, vol ", aviso[0])
        texto = est.texto()
        self.assertIn(" 252 DU | 01/12/2026 |  11 pontos (de 13: 1 dentro do dinheiro, 1 com a call subindo) | "
                      "strikes ", texto)
        self.assertIn("depois da limpeza: só fora do dinheiro", texto)
        dados = json.loads(json.dumps(est.como_dict(), allow_nan=False))
        self.assertIn("fora do dinheiro", dados["superficie"]["limpeza"])
        self.assertEqual(dados["superficie"]["vencimentos"][-1]["call_subia"], 1)
        # A rodada sem o tipo (o fixture original) não tira nada.
        self.assertTrue(all(c["call_subia"] == 0 and c["dentro_do_dinheiro"] == 0 for c in
                            estruturar(_ts(), self.e, **CUSTOS).cobertura))

    def test_custos_e_margem_por_ano_de_prazo(self):
        # Prazo de 0,75 ano: 1,5% a.a. de distribuição são 1,125% do nominal na emissão.
        ao_ano = dict(custo_distribuicao=0.015, custo_operacional=0.0025, reservas=0.0025)
        est = estruturar(_ts(), self.e, parametro="participacao", margem_alvo=0.015, por_ano=True, **ao_ano)
        ref = estruturar(_ts(), self.e, parametro="participacao", margem_alvo=0.015 * 0.75,
                         **{k: v * 0.75 for k, v in ao_ano.items()})
        c = est.custos
        self.assertEqual((c["base"], c["prazo_anos"]), ("ao_ano", 0.75))
        for campo, valor in ao_ano.items():
            self.assertAlmostEqual(c[campo], valor * 0.75, places=15)
            self.assertAlmostEqual(c[f"{campo}_ao_ano"], valor, places=15)
        self.assertAlmostEqual(c["margem_alvo"], 0.01125, places=15)
        self.assertAlmostEqual(c["margem_alvo_ao_ano"], 0.015, places=15)
        self.assertAlmostEqual(est.decomposicao.margem, ref.decomposicao.margem, places=6)
        self.assertAlmostEqual(est.solucao.valor, ref.solucao.valor, places=10)
        self.assertAlmostEqual(est.decomposicao_final.margem, 0.01125 * 1_000_000.0, delta=1e-4)
        self.assertAlmostEqual(est.decomposicao_final.margem_ao_ano, 0.015, places=10)
        self.assertEqual(ref.custos["base"], "total")
        self.assertAlmostEqual(ref.custos["custo_distribuicao_ao_ano"], 0.015, places=15)
        texto = est.texto()
        for trecho in ("Custos por ano de prazo (% do nominal, pagos na emissão; prazo de 0,75 ano): distribuição "
                       "1,5% a.a. = ", "total 2% a.a. = 1,5%", "Solver: participação para margem de 1,5% a.a. × 0,75 "
                       "ano = ", "Margem por ano de prazo: 1,5% a.a. (0,75 ano)"):
            self.assertIn(trecho, texto)
        self.assertIn("(total 1,5%, ou 2% a.a. no prazo)", ref.texto())
        dados = json.loads(json.dumps(est.como_dict(), allow_nan=False))
        self.assertEqual(dados["custos"]["base"], "ao_ano")
        self.assertAlmostEqual(dados["custos"]["margem_alvo_ao_ano"], 0.015, places=15)
        self.assertAlmostEqual(dados["decomposicao_final"]["margem_ao_ano"], 0.015, places=10)
        self.assertEqual(dados["decomposicao"]["prazo_anos"], 0.75)

    def test_custos_no_prazo(self):
        c = custos_no_prazo(3.0, custo_distribuicao=0.015, reservas=0.0025, margem_alvo=0.015, por_ano=True)
        self.assertAlmostEqual(c["custo_distribuicao"], 0.045, places=15)
        self.assertAlmostEqual(c["reservas"], 0.0075, places=15)
        self.assertEqual(c["custo_operacional"], 0.0)
        self.assertAlmostEqual(c["margem_alvo"], 0.045, places=15)
        total = custos_no_prazo(2.0, custo_distribuicao=0.03)
        self.assertEqual((total["base"], total["custo_distribuicao"], total["custo_distribuicao_ao_ano"]),
                         ("total", 0.03, 0.015))
        self.assertIsNone(total["margem_alvo"])
        self.assertIsNone(total["margem_alvo_ao_ano"])
        with self.assertRaisesRegex(ValueError, "passa de 100% do nominal"):
            custos_no_prazo(3.0, custo_distribuicao=0.4, por_ano=True)
        for campos in (dict(reservas=-0.001), dict(custo_operacional=float("nan")), dict(margem_alvo=1.5)):
            with self.subTest(**campos), self.assertRaises(ValueError):
                custos_no_prazo(1.0, por_ano=True, **campos)
        with self.assertRaises(ValueError):
            custos_no_prazo(0.0)

    def test_parametro_e_margem_juntos(self):
        with self.assertRaises(ValueError):
            estruturar(_ts(), self.e, parametro="cap")
        with self.assertRaises(ValueError):
            estruturar(_ts(), self.e, margem_alvo=0.02)

    def test_texto(self):
        est = estruturar(_ts(), self.e, parametro="cap", margem_alvo=0.025, **CUSTOS)
        texto = est.texto(proveniencia=self.rodada.proveniencia(), agora=datetime(2026, 11, 26, 15, 30))
        linhas = texto.splitlines()
        self.assertEqual(linhas[0], "RELATÓRIO COE ESTRUTURAÇÃO | 2026-11-26 15:30 (Brasília)")
        self.assertEqual(linhas[-1], "FIM DO RELATÓRIO")
        for trecho in ("Rodada: VALIDATION_superficieVol_20261124_190000.json", "spread do emissor 100 bp",
                       "Vol cotada: strike 100%", "Vol no pricer (prazo em DU", "Cobertura da superfície",
                       " 252 DU | 01/12/2026 |  13 pontos | strikes ",
                       "Vencimento mais longo que cobre strike e cap: 252 DU",
                       "Preço de emissão", "Título (proteção)", "Margem", "Solver: cap para margem de 2,5%",
                       "Termsheet resolvido:", "Delta:", "CS01", "Theta:", "Avisos:", "(nenhum)"):
            self.assertIn(trecho, texto)
        self.assertNotIn("nan", texto.lower())

    def test_como_dict_serializavel(self):
        est = estruturar(_ts(), self.e, parametro="participacao", margem_alvo=0.02, **CUSTOS)
        dados = json.loads(json.dumps(est.como_dict(), allow_nan=False))
        self.assertEqual(dados["termsheet"]["tipo"], "Participacao")
        self.assertEqual(dados["solver"]["situacao"], "resolvido")
        self.assertAlmostEqual(dados["decomposicao_final"]["margem_pct"], 0.02, places=10)
        self.assertEqual(set(dados["gregas"]), {"COE", "Título", "Opções"})
        self.assertEqual(dados["market_date"], "2025-11-24")
        self.assertEqual(dados["schema_version"], 6)
        self.assertEqual(dados["superficie"]["prazo_por_cobertura_du"], 252)
        self.assertEqual(len(dados["superficie"]["vencimentos"]), 4)
        self.assertEqual(set(dados["mercado"]["vols"][0]), {"rotulo", "nivel", "fracao", "vol", "regra", "vol_pricer",
                                                            "t_superficie"})

    def test_mercado_plano_sem_superficie_nem_vertices(self):
        e = EstadoMercado(ativos={"IBOV": MercadoAtivo(spot=SPOT, vol=0.22, dividendos=0.03)},
                          curvas={"BRL": CurvaPlana(log(1.14))}, spread_emissor_bp=80.0)
        est = estruturar(_ts(), e, **CUSTOS)
        self.assertEqual(est.dv01_vertices, {})
        self.assertEqual({v.regra for v in est.vols}, {"plana"})
        self.assertEqual(est.cobertura, ())
        self.assertIsNone(est.prazo_cobertura)
        self.assertIn("FIM DO RELATÓRIO", est.texto())


class TestNotebook12(unittest.TestCase):
    def setUp(self):
        self.fonte = NOTEBOOK.read_text(encoding="utf-8")

    def test_compila(self):
        compile(self.fonte, str(NOTEBOOK), "exec")

    def test_cabecalho_pip_e_restart(self):
        celulas = self.fonte.split("# COMMAND ----------")
        self.assertIn('environment_version = "6"', celulas[0])
        self.assertTrue(celulas[1].strip().startswith("# MAGIC %pip install"))
        for lib in ('"exchange-calendars==4.13.2"', '"lxml>=6.0"', "scipy", "numpy", "pandas"):
            self.assertIn(lib, celulas[1])
        self.assertEqual(celulas[2].strip(), "dbutils.library.restartPython()")

    def test_conferencia_e_cobertura(self):
        self.assertIn('"vol no strike (regra do 01)": 1e-3', self.fonte)
        self.assertIn("superficie.cobertura()", self.fonte)
        self.assertIn("prazo_por_cobertura(superficie, niveis_termsheet)", self.fonte)
        self.assertIn('"schema_version": 6', self.fonte)

    def test_superficie_ajustada(self):
        self.assertIn('dbutils.widgets.dropdown("superficie", "ajustada", ["ajustada", "dia"]', self.fonte)
        # A conferência com o 01 vem antes da troca: é sobre a superfície do dia.
        conferencia = self.fonte.index("conferencia = conferir_referencia(estado, rodada.metadata)")
        troca = self.fonte.index("forma_recente(results_root, ate=rodada.data_mercado)")
        self.assertLess(conferencia, troca)
        for trecho in ("estado_ibov(rodada, spread_emissor_bp=SPREAD_BP, forma_sorriso=forma)",
                       "decompor_em(est, estado_dia)", '"comparacao_superficie_do_dia": comparacao_dia',
                       "o preço usa a superfície do dia"):
            self.assertIn(trecho, self.fonte)

    def test_caminho_do_spx_em_reais(self):
        self.assertIn('dbutils.widgets.dropdown("ativo", "ibov", ["ibov", "spx"]', self.fonte)
        for trecho in ('ultima_rodada_aprovada(results_root, "spx_superficie"', "insumos_quanto(results_root",
                       "sprd_mais_recente(PASTA_DADOS", "curva_di_longa(sprd, data_b3)", "estado_spx_brl(",
                       "conferir_curva_di(curva_brl", "quanto=QUANTO", "dias_uteis_b3(DATA_EMISSAO",
                       'expected_market_date(market=BOLSA)', "CHAVE_CONFERENCIA: conferencia"):
            self.assertIn(trecho, self.fonte)

    def test_custos_por_ano_de_prazo(self):
        for widget in ('"custo_distribuicao_aa", "1.5"', '"custo_operacional_aa", "0.25"', '"reservas_aa", "0.25"',
                       '"margem_alvo_aa", "1.5"'):
            self.assertIn(f"dbutils.widgets.text({widget}", self.fonte)
        self.assertIn("por_ano=True", self.fonte)
        self.assertNotIn('dbutils.widgets.text("custo_distribuicao",', self.fonte)

    def test_relatorio_e_gravacao_atomica(self):
        self.assertIn("gravar_atomico(", self.fonte)
        self.assertIn('ZoneInfo("America/Sao_Paulo")', self.fonte)
        self.assertIn("print(est.texto(", self.fonte.split("# COMMAND ----------")[-1])


if __name__ == "__main__":
    unittest.main()
