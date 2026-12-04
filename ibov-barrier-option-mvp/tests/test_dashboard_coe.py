"""Página "Estruturação de COE" do app (etapa A7 do plano de COE; marco M3).

- A cópia do motor em ``dashboard/ibov_barrier`` é igual à do ``src`` (o app não tem outra fonte).
- ``PastaWorkspace`` e ``leitor_workspace`` sobre um cliente falso do SDK; o SPRD mais recente na pasta data.
- A página no AppTest, sobre rodadas sintéticas do IBOV e do S&P 500 em reais: o solver da tela dá o mesmo
  número que o ``estruturar`` do motor, com custos e margem por ano de prazo; erro de termsheet e mercado
  indisponível aparecem como mensagem, sem exceção.
- ``app.py``, ``app.yaml`` e ``requirements.txt`` têm a página, a pasta data e as bibliotecas do calendário.
"""
from __future__ import annotations

import filecmp
import hashlib
import importlib.util
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DASHBOARD = RAIZ / "dashboard"
sys.path.append(str(DASHBOARD))  # no fim: dashboard/ibov_barrier não pode esconder src/

HAS_DEPS = all(importlib.util.find_spec(m) is not None
               for m in ("streamlit", "plotly", "scipy", "exchange_calendars", "lxml"))
# O que a página de COE usa do motor, além dos pricers que o Desk já copiava.
COPIADOS = ("results_bundle.py", "produtos", "coe", "di_curve")

if HAS_DEPS:
    from ibov_barrier.coe import Participacao, estruturar
    from ibov_barrier.coe.estrutura import _pct
    from ibov_barrier.produtos import PastaLocal, ultima_rodada_aprovada
    from ibov_barrier.results_bundle import write_bundle
    from tests.test_produtos_rodada import _gravar_rodada
    from tests.test_produtos_spx import CAMBIO, DATA, RHO, VOL_CAMBIO, _objetos_spx, _sprd

    import coe_tela


def _montar_pastas(raiz: Path, com_sprd: bool = True) -> tuple[Path, Path]:
    """Pasta de resultados com uma rodada aprovada do IBOV e uma do SPX (com o Quanto), e a pasta data com o SPRD."""
    res, dados = raiz / "ibov-barrier-results", raiz / "data"
    res.mkdir()
    _gravar_rodada(res, "20261124_190000")
    results = res / "RESULTS_spx_superficie_20261128_100500.csv"
    write_bundle(results, _objetos_spx())
    (res / "VALIDATION_spx_superficie_20261128_100500.json").write_text(json.dumps({
        "schema_version": 1, "results_file": results.name, "market_date": DATA.isoformat(),
        "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest(), "decision": "APROVADO COM RESSALVAS",
        "approved_for_risk": True, "fail_count": 0, "warn_count": 1, "warnings": ["cortes"]}), encoding="utf-8")
    write_bundle(res / "RESULTS_quanto_20261128_101000.csv",
                 {"metadata": {"market_date": DATA, "X0": CAMBIO, "vol_fx": VOL_CAMBIO, "rho": RHO,
                               "janela_rho": "completo", "ptax_source": "SGS"}})
    if com_sprd:
        _sprd(dados)
    else:
        dados.mkdir()
    return res, dados


def _ler_local(dados: Path):
    return lambda relativo: (dados / relativo).read_bytes()


class TestCopiaDoMotor(unittest.TestCase):
    def test_copia_igual_ao_src(self):
        src, copia = RAIZ / "src" / "ibov_barrier", DASHBOARD / "ibov_barrier"
        for item in COPIADOS:
            if item.endswith(".py"):
                self.assertTrue(filecmp.cmp(src / item, copia / item, shallow=False), item)
                continue
            nomes_src = sorted(p.name for p in (src / item).glob("*.py"))
            self.assertEqual(sorted(p.name for p in (copia / item).glob("*.py")), nomes_src, item)
            for nome in nomes_src:
                with self.subTest(arquivo=f"{item}/{nome}"):
                    self.assertTrue(filecmp.cmp(src / item / nome, copia / item / nome, shallow=False))
        for pricer in sorted((src).glob("pricing*.py")):
            self.assertTrue(filecmp.cmp(pricer, copia / pricer.name, shallow=False), pricer.name)


class TestArquivosDoApp(unittest.TestCase):
    def test_pagina_pasta_data_e_bibliotecas(self):
        app = (DASHBOARD / "app.py").read_text(encoding="utf-8")
        for trecho in ('"label": "Estruturação de COE"', '"slug": "coe"', "coe_tela.render(mercado_coe)",
                       "coe_tela.PastaWorkspace(w, RESULTS_BASE_PATH)", "coe_tela.leitor_workspace(w, DADOS_BASE_PATH)",
                       "mercado_coe_cache.clear()"):
            self.assertIn(trecho, app)
        self.assertIn("name: DADOS_BASE_PATH", (DASHBOARD / "app.yaml").read_text(encoding="utf-8"))
        requisitos = (DASHBOARD / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("exchange-calendars==4.13.2", requisitos)
        self.assertIn("lxml>=6.0", requisitos)


class _Objeto:
    def __init__(self, path, object_type):
        self.path, self.object_type = path, object_type


class _Download:
    def __init__(self, dados):
        self.dados = dados

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.dados


class NotFound(Exception):
    """Mesmo nome da exceção do SDK."""


class _ClienteFalso:
    """``WorkspaceClient`` falso: ``workspace.list`` e ``workspace.download`` sobre um dicionário caminho -> bytes."""

    def __init__(self, arquivos: dict, pastas=()):
        self.arquivos, self.pastas, self.baixados = arquivos, pastas, []
        self.workspace = self

    def list(self, base):
        itens = [_Objeto(p, "ObjectType.FILE") for p in self.arquivos if p.rsplit("/", 1)[0] == base]
        return itens + [_Objeto(f"{base}/{p}", "ObjectType.DIRECTORY") for p in self.pastas]

    def download(self, caminho):
        self.baixados.append(caminho)
        if caminho not in self.arquivos:
            raise NotFound(f"Path ({caminho}) doesn't exist.")
        return _Download(self.arquivos[caminho])


@unittest.skipUnless(HAS_DEPS, "streamlit, plotly, scipy, exchange_calendars ou lxml ausente")
class TestLeituraPeloSdk(unittest.TestCase):
    def test_pasta_workspace_e_rodada(self):
        with tempfile.TemporaryDirectory() as tmp:
            res, _ = _montar_pastas(Path(tmp))
            base = "/Workspace/Users/eu/ibov-barrier-results"
            cliente = _ClienteFalso({f"{base}/{p.name}": p.read_bytes() for p in res.iterdir()}, pastas=("antigos",))
            pasta = coe_tela.PastaWorkspace(cliente, base)
            self.assertNotIn("antigos", pasta.nomes())
            with self.assertRaises(FileNotFoundError):
                pasta.ler("nao_existe.csv")
            r = ultima_rodada_aprovada(pasta)
            self.assertEqual(r.proveniencia(), ultima_rodada_aprovada(res).proveniencia())
            self.assertEqual(str(r.results_path), f"{base}/RESULTS_superficieVol_20261124_190000.csv")
            m = coe_tela.carregar_ibov(pasta)
            self.assertEqual((m.chave, m.ativo, m.quanto, m.prazo_padrao), ("ibov", "IBOV", None, 252))
            # O preço usa a superfície ajustada (forma de 20 pregões, lida pelo SDK); a do dia fica para comparar.
            self.assertEqual(m.proveniencia["superficie"], "ajustada")
            self.assertEqual(m.proveniencia["forma_ate"], r.proveniencia()["market_date"])
            self.assertIsNotNone(m.estado_dia)
            self.assertTrue(any(a.startswith("Superfície ajustada") for a in m.estado.ativo("IBOV").vol.avisos))
            self.assertFalse(any(a.startswith("Superfície ajustada") for a in m.estado_dia.ativo("IBOV").vol.avisos))
            self.assertEqual(m.nota_prazo, "Padrão de hoje: 252 DU, o vencimento mais longo com pelo menos 3 pontos "
                                           "na superfície.")

    def test_sprd_mais_recente_volta_ate_achar(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, dados = _montar_pastas(Path(tmp))
            base = "/Workspace/x/data"
            cliente = _ClienteFalso({f"{base}/{p.relative_to(dados).as_posix()}": p.read_bytes()
                                     for p in dados.rglob("*.zip")})
            ler = coe_tela.leitor_workspace(cliente, base)
            d, arquivo = coe_tela.sprd_mais_recente(ler, DATA.replace(day=30))
            self.assertEqual((d, arquivo.name), (DATA, f"SPRD{DATA:%y%m%d}.zip"))
            self.assertEqual(len(cliente.baixados), 4)  # 30, 29, 28 e 27/11
            with self.assertRaisesRegex(FileNotFoundError, "Nenhum SPRD"):
                coe_tela.sprd_mais_recente(ler, DATA.replace(day=10), dias=3)

    def test_leitor_repassa_outros_erros(self):
        class Proibido(Exception):
            pass

        class Cliente:
            class workspace:
                @staticmethod
                def download(caminho):
                    raise Proibido("PERMISSION_DENIED")

        with self.assertRaises(Proibido):
            coe_tela.leitor_workspace(Cliente, "/x")("2026-11-27/SPRD261127.zip")

    def test_spx_carregado(self):
        with tempfile.TemporaryDirectory() as tmp:
            res, dados = _montar_pastas(Path(tmp))
            m = coe_tela.carregar_spx(PastaLocal(res), _ler_local(dados))
            self.assertEqual((m.chave, m.ativo, m.quanto), ("spx", "SPX", "USDBRL"))
            self.assertEqual(m.proveniencia["sprd_file"], f"SPRD{DATA:%y%m%d}.zip")
            self.assertIn("A rodada herda 1 ressalva(s) da validação (WARN).", m.avisos)
            with self.assertRaises(FileNotFoundError):
                coe_tela.carregar_spx(PastaLocal(res), _ler_local(Path(tmp) / "vazia"))


@unittest.skipUnless(HAS_DEPS, "streamlit, plotly, scipy, exchange_calendars ou lxml ausente")
class TestGraficoENotaDoPrazo(unittest.TestCase):
    def test_cascata_mostra_o_orcamento_alem_do_titulo(self):
        # Os números do Ibovespa de 30/11 no app: título 96,21%, opções 2,80%, custos 0,56%, margem 0,42%.
        from types import SimpleNamespace

        d = SimpleNamespace(nominal=1_000_000.0, preco_emissao=1_000_000.0, titulo=962_133.19, opcoes=28_005.70,
                            custo_distribuicao=4_226.19, custo_operacional=704.37, reservas=704.37, margem=4_226.18)
        fig = coe_tela._cascata(d)
        barras = fig.data[0]
        self.assertEqual(barras.orientation, "h")
        self.assertEqual(list(barras.y), ["Emissão menos título", "Opções", "Distribuição", "Operacional", "Reservas",
                                          "Margem"])
        self.assertAlmostEqual(barras.x[0], 3.786681, places=6)
        self.assertAlmostEqual(sum(barras.x[:-1]), barras.x[-1], places=9)  # o que sobra do título vira a margem
        self.assertEqual(fig.layout.xaxis.title.text, "% do nominal (título: 96,21%)")
        baixo, alto = fig.layout.xaxis.range
        self.assertEqual(baixo, 0.0)
        self.assertGreater(alto, barras.x[0])  # espaço para o valor fora da barra

    def test_nota_do_prazo_padrao_lista_os_longos_fora(self):
        # 30/11: o vencimento de 90 DU ficou com 1 ponto e o de 109 DU com 2; o padrão caiu para 71 DU.
        from types import SimpleNamespace as NS

        def venc(du, t, pontos):
            return NS(dias_uteis=du, t=t, pontos=pontos)

        vol = NS(vencimentos=(venc(25, 0.10, 13), venc(71, 0.29, 8)),
                 descartados=(venc(2, 0.01, 1), venc(90, 0.36, 1), venc(109, 0.44, 2)), min_pontos=3)
        estado = NS(ativo=lambda nome: NS(vol=vol))
        self.assertEqual(coe_tela._prazo_padrao(estado, "IBOV"), 71)
        self.assertEqual(coe_tela._nota_prazo(estado, "IBOV"),
                         "Padrão de hoje: 71 DU, o vencimento mais longo com pelo menos 3 pontos na superfície. Mais "
                         "longos, fora por falta de pontos: 90 DU (1 ponto), 109 DU (2 pontos).")
        self.assertEqual(coe_tela._nota_prazo(NS(ativo=lambda nome: NS(vol=0.2)), "IBOV"), "")  # vol número

def _esperado(m, *, prazo_du, cap, parametro="participacao", margem=0.015, spread=100.0, **campos):
    ts = Participacao(ativo=m.ativo, nivel_inicial=m.spot, vencimento=prazo_du / 252, nominal=1_000_000.0, cap=cap,
                      quanto=m.quanto, **campos)
    return estruturar(ts, m.estado.com_spread(spread), custo_distribuicao=0.015, custo_operacional=0.0025,
                      reservas=0.0025, parametro=parametro, margem_alvo=margem, por_ano=True)


@unittest.skipUnless(HAS_DEPS, "streamlit, plotly, scipy, exchange_calendars ou lxml ausente")
class TestPaginaNoAppTest(unittest.TestCase):
    """A página de verdade (coe_tela.render) no AppTest, com o formato brasileiro do app instalado."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.res, self.dados = _montar_pastas(Path(self._tmp.name))

    def app(self, dados: Path | None = None):
        from streamlit.testing.v1 import AppTest

        script = textwrap.dedent(f"""
            import sys
            from pathlib import Path
            sys.path.insert(0, r"{DASHBOARD}")
            import streamlit as st
            import formato_br
            formato_br.instalar(st)
            import coe_tela
            from ibov_barrier.produtos import PastaLocal

            RES, DADOS = Path(r"{self.res}"), Path(r"{dados or self.dados}")

            def carregar(chave):
                if chave == "ibov":
                    return coe_tela.carregar_ibov(PastaLocal(RES))
                return coe_tela.carregar_spx(PastaLocal(RES), lambda rel: (DADOS / rel).read_bytes())

            coe_tela.render(carregar)
        """)
        # arquivo em UTF-8 + from_file: no Streamlit 1.38 o from_string não lê os acentos de volta no Windows
        arq = Path(self._tmp.name) / "coe_app.py"
        arq.write_text(script, encoding="utf-8")
        return AppTest.from_file(str(arq), default_timeout=300).run()

    @staticmethod
    def estruturar_na_tela(at):
        next(b for b in at.button if b.label == "Estruturar COE").click().run()
        return at

    def test_ibov_padrao_resolve_a_participacao(self):
        at = self.app()
        self.assertFalse(at.exception)
        m = coe_tela.carregar_ibov(PastaLocal(self.res))
        esperado = _esperado(m, prazo_du=252, cap=0.2)
        self.assertTrue(esperado.solucao.viavel)
        sucesso = at.success[0].value
        self.assertIn(f"Participação de {_pct(esperado.solucao.valor)} dá a margem de", sucesso)
        self.assertIn("cap 20%, 252 DU", sucesso)
        metricas = {x.label: x.value for x in at.metric}
        final = esperado.decomposicao_final
        self.assertEqual(metricas["Margem"], _pct_br(final.margem / final.nominal))
        self.assertTrue(any("Rodada aprovada: VALIDATION_superficieVol_20261124_190000.json" in c.value
                            for c in at.caption))
        self.assertTrue(any("Superfície ajustada: forma do sorriso de" in c.value for c in at.caption))
        self.assertTrue(any("Com a superfície do dia, o mesmo termsheet" in c.value for c in at.caption))
        self.assertEqual(len(at.get("plotly_chart")), 2)

    def test_spx_em_reais(self):
        at = self.app()
        at.radio(key="coe_ativo").set_value("spx").run()
        self.assertFalse(at.exception)
        m = coe_tela.carregar_spx(PastaLocal(self.res), _ler_local(self.dados))
        esperado = _esperado(m, prazo_du=m.prazo_padrao, cap=0.2)
        self.assertEqual(at.number_input(key="coe_prazo_spx").value, m.prazo_padrao)
        self.assertIn(f"Participação de {_pct(esperado.solucao.valor)}", at.success[0].value)
        self.assertIn("COE SPX em reais (Quanto USDBRL)", at.success[0].value)
        self.assertTrue(any("Quanto: RESULTS_quanto_20261128_101000.csv" in c.value for c in at.caption))

    def test_outros_parametros_e_solver(self):
        at = self.app()
        at.number_input(key="coe_prazo_ibov").set_value(189)
        at.checkbox(key="coe_sem_cap").check()
        at.selectbox(key="coe_parametro").set_value("protecao")
        at.number_input(key="coe_margem").set_value(2.0)
        self.estruturar_na_tela(at)
        self.assertFalse(at.exception)
        m = coe_tela.carregar_ibov(PastaLocal(self.res))
        esperado = _esperado(m, prazo_du=189, cap=None, parametro="protecao", margem=0.02)
        self.assertIn(f"Proteção de {_pct(esperado.solucao.valor)}", at.success[0].value)
        # sem solver: só a decomposição do digitado
        at.selectbox(key="coe_parametro").set_value("nenhum")
        self.estruturar_na_tela(at)
        self.assertEqual(len(at.success), 0)
        self.assertIn("Termsheet: COE IBOV: proteção 100%, participação 100% na alta, 189 DU", at.info[0].value)

    def test_erros_viram_mensagem(self):
        at = self.app()
        at.number_input(key="coe_strike").set_value(150.0)  # cap de 20% abaixo do strike
        self.estruturar_na_tela(at)
        self.assertFalse(at.exception)
        self.assertIn("o cap deve ficar acima do strike", at.error[0].value)
        sem_sprd = self.app(dados=Path(self._tmp.name) / "sem_data")
        sem_sprd.radio(key="coe_ativo").set_value("spx").run()
        self.assertFalse(sem_sprd.exception)
        self.assertIn("Mercado do S&P 500 em reais (Quanto) indisponível", sem_sprd.error[0].value)


def _pct_br(fracao: float) -> str:
    """A métrica da tela: "{:.2%}" convertido pelo formato_br."""
    import formato_br
    return formato_br.br_texto(f"{fracao:.2%}")


if __name__ == "__main__":
    unittest.main()
