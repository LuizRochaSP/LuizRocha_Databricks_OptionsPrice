"""A pasta do pipeline como protocolo (etapa A7 do plano de COE): o app lê o Workspace pelo SDK, os notebooks
leem a pasta local, e a rodada aprovada, o Quanto e a curva DI saem iguais nos dois caminhos.

- `PastaMemoria` faz o papel da pasta do SDK: nomes e bytes, sem sistema de arquivos.
- As exigências da rodada aprovada (SHA-256, validação não encontrada) valem também na pasta em memória.
- O SPRD em memória (o app baixa o zip) dá a mesma curva DI longa que o zip em disco.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath

from ibov_barrier.results_bundle import write_bundle
from tests.test_produtos_rodada import HAS_DEPS as HAS_DEPS_IBOV, _gravar_rodada
from tests.test_produtos_spx import CAMBIO, DATA, HAS_DEPS as HAS_DEPS_SPX, RHO, VOL_CAMBIO, _objetos_spx, _sprd

if HAS_DEPS_IBOV:
    from ibov_barrier.produtos import (Pasta, PastaLocal, como_pasta, estado_ibov, ultima_rodada_aprovada)
if HAS_DEPS_SPX:
    from ibov_barrier.produtos import curva_di_longa, insumos_quanto


@dataclass
class PastaMemoria:
    """Nomes e bytes, como o Workspace lido pelo SDK."""

    arquivos: dict
    base: str = "/Workspace/Users/eu/ibov-barrier-results"

    @classmethod
    def de(cls, pasta: Path) -> "PastaMemoria":
        return cls({p.name: p.read_bytes() for p in pasta.iterdir() if p.is_file()})

    def nomes(self) -> list[str]:
        return sorted(self.arquivos)

    def ler(self, nome: str) -> bytes:
        if nome not in self.arquivos:
            raise FileNotFoundError(nome)
        return self.arquivos[nome]

    def caminho(self, nome: str) -> PurePosixPath:
        return PurePosixPath(self.base) / nome


@unittest.skipUnless(HAS_DEPS_IBOV, "scipy ou exchange_calendars ausente")
class TestPastaIbov(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.pasta = Path(self._tmp.name)
        _gravar_rodada(self.pasta, "20261124_190000")
        _gravar_rodada(self.pasta, "20261125_190000", decisao="REPROVADO", fail=1)

    def tearDown(self):
        self._tmp.cleanup()

    def test_protocolo(self):
        self.assertIsInstance(PastaLocal(self.pasta), Pasta)
        self.assertIsInstance(PastaMemoria({}), Pasta)
        self.assertEqual(como_pasta(str(self.pasta)), PastaLocal(self.pasta))
        memoria = PastaMemoria({})
        self.assertIs(como_pasta(memoria), memoria)
        with self.assertRaises(FileNotFoundError):
            PastaLocal(self.pasta).ler("nao_existe.csv")
        with self.assertRaises(FileNotFoundError):
            PastaLocal(self.pasta).ler("")

    def test_mesma_rodada_nos_dois_caminhos(self):
        local = ultima_rodada_aprovada(self.pasta)
        memoria = ultima_rodada_aprovada(PastaMemoria.de(self.pasta))
        self.assertEqual(local.results_path, self.pasta / "RESULTS_superficieVol_20261124_190000.csv")
        self.assertEqual(str(memoria.results_path),
                         "/Workspace/Users/eu/ibov-barrier-results/RESULTS_superficieVol_20261124_190000.csv")
        self.assertEqual(local.proveniencia(), memoria.proveniencia())
        self.assertEqual(local.ignoradas, memoria.ignoradas)
        self.assertEqual(len(local.ignoradas), 1)
        a, b = estado_ibov(local, spread_emissor_bp=100.0), estado_ibov(memoria, spread_emissor_bp=100.0)
        for strike in (140_000.0, 160_000.0, 190_000.0):
            self.assertEqual(a.ativo("IBOV").vol_em(strike, 0.5), b.ativo("IBOV").vol_em(strike, 0.5))
        self.assertEqual(a.curva("BRL").fator_desconto(0.5), b.curva("BRL").fator_desconto(0.5))

    def test_integridade_na_pasta_em_memoria(self):
        memoria = PastaMemoria.de(self.pasta)
        nome = "RESULTS_superficieVol_20261124_190000.csv"
        memoria.arquivos[nome] = memoria.arquivos[nome] + b"\n"
        with self.assertRaisesRegex(RuntimeError, "SHA-256 divergente"):
            ultima_rodada_aprovada(memoria)
        del memoria.arquivos[nome]
        with self.assertRaisesRegex(RuntimeError, "RESULTS aprovado não encontrado: /Workspace/"):
            ultima_rodada_aprovada(memoria)
        with self.assertRaisesRegex(RuntimeError, "Validação não encontrada"):
            ultima_rodada_aprovada(PastaMemoria.de(self.pasta), arquivo_validacao="VALIDATION_superficieVol_x.json")
        with self.assertRaisesRegex(RuntimeError, "Nenhuma validação VALIDATION_superficieVol"):
            ultima_rodada_aprovada(PastaMemoria({}))

    def test_backfill_pelo_nome(self):
        r = ultima_rodada_aprovada(PastaMemoria.de(self.pasta),
                                   arquivo_validacao="VALIDATION_superficieVol_20261124_190000.json")
        self.assertEqual(r.validacao_path.name, "VALIDATION_superficieVol_20261124_190000.json")
        with self.assertRaisesRegex(RuntimeError, "não está aprovada"):
            ultima_rodada_aprovada(PastaMemoria.de(self.pasta),
                                   arquivo_validacao="VALIDATION_superficieVol_20261125_190000.json")


@unittest.skipUnless(HAS_DEPS_SPX, "scipy, exchange_calendars ou lxml ausente")
class TestPastaSpx(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.pasta = Path(self._tmp.name)
        write_bundle(self.pasta / "RESULTS_quanto_20261128_101000.csv",
                     {"metadata": {"market_date": DATA, "X0": CAMBIO, "vol_fx": VOL_CAMBIO, "rho": RHO,
                                   "janela_rho": "completo", "ptax_source": "SGS"}})
        write_bundle(self.pasta / "RESULTS_quanto_20261127_101000.csv",
                     {"metadata": {"market_date": "2026-11-26", "X0": 5.0, "vol_fx": 0.1, "rho": 0.0}})

    def tearDown(self):
        self._tmp.cleanup()

    def test_mesmo_quanto_nos_dois_caminhos(self):
        local = insumos_quanto(self.pasta, DATA)
        memoria = insumos_quanto(PastaMemoria.de(self.pasta), DATA)
        self.assertEqual(local.proveniencia(), memoria.proveniencia())
        self.assertEqual((memoria.cambio, memoria.vol_cambio, memoria.correlacao), (CAMBIO, VOL_CAMBIO, RHO))
        self.assertEqual(memoria.sha256,
                         hashlib.sha256((self.pasta / "RESULTS_quanto_20261128_101000.csv").read_bytes()).hexdigest())
        with self.assertRaisesRegex(RuntimeError, "é de 2026-11-26"):
            insumos_quanto(PastaMemoria.de(self.pasta), DATA, arquivo="RESULTS_quanto_20261127_101000.csv")
        with self.assertRaisesRegex(RuntimeError, "não encontrado"):
            insumos_quanto(PastaMemoria.de(self.pasta), DATA, arquivo="RESULTS_quanto_x.csv")

    def test_sprd_em_memoria(self):
        caminho = _sprd(self.pasta)
        em_disco = curva_di_longa(caminho, DATA)
        em_memoria = curva_di_longa(BytesIO(caminho.read_bytes()), DATA)
        self.assertEqual(em_disco.vertices, em_memoria.vertices)
        for du in (21, 252, 504, 1000):
            self.assertEqual(em_disco.fator_desconto(du / 252), em_memoria.fator_desconto(du / 252))
        with self.assertRaisesRegex(ValueError, "SPRD em memória sem XML"):
            vazio = BytesIO()
            from zipfile import ZipFile
            with ZipFile(vazio, "w") as z:
                z.writestr("leia.txt", "nada")
            curva_di_longa(BytesIO(vazio.getvalue()), DATA)

    def test_rodada_spx_em_memoria(self):
        results = self.pasta / "RESULTS_spx_superficie_20261128_100500.csv"
        write_bundle(results, _objetos_spx())
        (self.pasta / "VALIDATION_spx_superficie_20261128_100500.json").write_text(json.dumps({
            "schema_version": 1, "results_file": results.name, "market_date": DATA.isoformat(),
            "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest(), "decision": "APROVADO",
            "approved_for_risk": True, "fail_count": 0, "warn_count": 0, "warnings": []}), encoding="utf-8")
        r = ultima_rodada_aprovada(PastaMemoria.de(self.pasta), "spx_superficie")
        self.assertEqual(r.data_mercado, DATA)
        self.assertEqual(r.proveniencia(), ultima_rodada_aprovada(self.pasta, "spx_superficie").proveniencia())


if __name__ == "__main__":
    unittest.main()
