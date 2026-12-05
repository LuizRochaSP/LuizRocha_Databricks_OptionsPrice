"""Testes do autocall (etapa C1 do plano de COE).

Referências independentes:
- **Gatilho inalcançável:** sobra o título até o vencimento mais a perda europeia abaixo da barreira, que tem fórmula
  fechada: (B − R)⁺ + (1 − B)·1{R < B} − (p − R)⁺, com put e digital de Black-Scholes (adaptadores do A1). Com vol
  que muda com o prazo, isso confere a variância total no vencimento. No Quanto, a mesma conta com os adaptadores
  Quanto.
- **Gatilho zero:** resgate certo na primeira observação: título até essa data mais o cupom do período, sem ruído.
- **Uma observação só:** o cupom é uma digital call no gatilho, e o valor sai sem ruído (o último passo é a
  esperança condicional, com put e digital de Black).
- **Phoenix sem memória e sem resgate:** cada cupom é uma digital na data da observação, com a vol daquele prazo.
  Confere a variância total em cada data.
- **Monte Carlo independente:** passos diários, outro gerador e o payoff escrito caminho a caminho, num termsheet com
  degrau, Phoenix, memória e perda. Os dois têm de concordar dentro de 4 erros-padrão.

Propriedades: o cupom entra de forma afim; com memória vale pelo menos o mesmo que sem; a barreira mais alta só
aumenta a perda; o spread do emissor só mexe no título; o estado vetorial dá o mesmo que os cenários um a um.
"""
from __future__ import annotations

import unittest
from dataclasses import replace
from math import exp, log

import numpy as np

from ibov_barrier.coe import COE, Autocall, fator_desconto_emissor, resolver
from ibov_barrier.produtos import CurvaPlana, Digital, EstadoMercado, MercadoAtivo, MercadoCambio, Quanto, Vanilla
from ibov_barrier.produtos.gregas import gregas

S0 = 130_000.0
R_BRL = log(1.14)
Q = 0.04
CUSTOS = dict(custo_distribuicao=0.03, custo_operacional=0.005, reservas=0.005)


def _vol_prazo(strike, prazo):
    """Estrutura a termo sem sorriso: as fórmulas fechadas (lidas no strike) e o Monte Carlo (lido no nível de vol)
    usam a mesma vol."""
    return 0.18 + 0.04 * min(prazo, 3.0)


def _estado(spot=S0, vol=_vol_prazo, spread_bp=120.0) -> EstadoMercado:
    return EstadoMercado(ativos={"IBOV": MercadoAtivo(spot=spot, vol=vol, dividendos=Q)},
                         curvas={"BRL": CurvaPlana(R_BRL)}, spread_emissor_bp=spread_bp)


def _ts(**campos) -> Autocall:
    base = dict(ativo="IBOV", nivel_inicial=S0, vencimento=2.0, n_observacoes=4, nominal=1_000.0, cupom=0.12,
                protecao=0.0, barreira_protecao=0.7)
    base.update(campos)
    return Autocall.periodico(**base)


def _perda_europeia(ts: Autocall, estado: EstadoMercado) -> float:
    """Valor presente da perda no vencimento sem resgate: nominal × [(B − R)⁺ + (1 − B)·1{R < B} − (p − R)⁺]."""
    s0, b, p, liq = ts.nivel_inicial, ts.barreira_efetiva, ts.protecao, ts._liquidacao()
    put = lambda k: float(Vanilla(ts.ativo, k * s0, ts.vencimento, "put", liq).valor(estado)) / s0  # noqa: E731
    digital = float(Digital(ts.ativo, b * s0, ts.vencimento, "put", quanto=liq).valor(estado))
    return ts.nominal * (put(b) + (1.0 - b) * digital - (put(p) if p > 0 else 0.0))


def _dentro(caso: unittest.TestCase, valor: float, referencia: float, erro: float, sigmas: float = 4.0):
    caso.assertLessEqual(abs(valor - referencia), sigmas * erro + 1e-9,
                         f"{valor:.6f} contra {referencia:.6f} (erro-padrão {erro:.6f})")


class TestCasosLimite(unittest.TestCase):
    def test_gatilho_inalcancavel_e_titulo_mais_perda_europeia(self):
        for spot in (S0, 0.9 * S0):
            for protecao, barreira in ((0.0, 0.7), (0.5, 0.75), (0.0, None)):
                with self.subTest(spot=spot, protecao=protecao, barreira=barreira):
                    estado = _estado(spot=spot)
                    ts = _ts(gatilho=10.0, protecao=protecao, barreira_protecao=barreira)
                    r = ts.avaliar(estado)
                    df_emissor = fator_desconto_emissor(estado.curva("BRL"), ts.vencimento, 120.0)
                    self.assertAlmostEqual(r.titulo, ts.nominal * df_emissor, places=9)
                    self.assertEqual(r.prob_vencimento, 1.0)
                    # O cupom do vencimento é a digital no gatilho de 1000%: quase zero, mas não zero.
                    cupom = ts.nominal * ts.cupom * ts.vencimento * float(
                        Digital("IBOV", 10.0 * S0, ts.vencimento, "call").valor(estado))
                    _dentro(self, r.cupons, cupom, r.erro_opcoes)
                    _dentro(self, r.opcoes, cupom - _perda_europeia(ts, estado), r.erro_opcoes)

    def test_gatilho_zero_resgata_na_primeira_observacao(self):
        estado = _estado()
        for memoria in (True, False):
            ts = _ts(gatilho=1e-6, memoria=memoria)
            r = ts.avaliar(estado)
            t1 = ts.tempos_observacao[0]
            self.assertAlmostEqual(r.titulo, ts.nominal * fator_desconto_emissor(estado.curva("BRL"), t1, 120.0), 9)
            self.assertAlmostEqual(r.opcoes, ts.nominal * ts.cupom * t1 * exp(-R_BRL * t1), places=9)
            self.assertAlmostEqual(r.erro_valor, 0.0, places=12)
            self.assertEqual(r.prob_resgate[0], 1.0)
            self.assertAlmostEqual(r.prazo_esperado, t1, places=12)
            self.assertEqual(r.perda, 0.0)

    def test_uma_observacao_e_digital_mais_perda(self):
        estado = _estado()
        ts = _ts(n_observacoes=1, vencimento=1.5, gatilho=1.05, cupom=0.15, protecao=0.6, barreira_protecao=0.8)
        r = ts.avaliar(estado)
        digital = float(Digital("IBOV", 1.05 * S0, ts.vencimento, "call").valor(estado))
        esperado = ts.nominal * ts.cupom * ts.vencimento * digital - _perda_europeia(ts, estado)
        self.assertAlmostEqual(r.opcoes, esperado, places=9)
        self.assertAlmostEqual(r.erro_opcoes, 0.0, places=12)
        self.assertEqual(r.prob_resgate, ())

    def test_phoenix_sem_memoria_e_soma_de_digitais(self):
        estado = _estado()
        ts = _ts(n_observacoes=6, vencimento=3.0, gatilho=10.0, barreira_cupom=0.9, memoria=False, protecao=1.0,
                 barreira_protecao=None)
        r = ts.avaliar(estado)
        esperado = sum(ts.nominal * c * float(Digital("IBOV", 0.9 * S0, t, "call").valor(estado))
                       for c, t in zip(ts.cupom_por_observacao(), ts.tempos_observacao))
        _dentro(self, r.cupons, esperado, r.erro_opcoes)
        self.assertEqual(r.perda, 0.0)


def _referencia(ts: Autocall, estado: EstadoMercado, caminhos: int = 40_000, semente: int = 7):
    """Monte Carlo independente: passos diários, outro gerador, payoff caminho a caminho. (título, opções, erros)."""
    s0, spot = ts.nivel_inicial, float(estado.ativo("IBOV").spot)
    vol = estado.ativo("IBOV").vol
    dias_obs = [int(round(t * 252)) for t in ts.tempos_observacao]
    dias = np.arange(1, dias_obs[-1] + 1) / 252.0
    w = np.maximum.accumulate([vol(ts.nivel_vol * s0, t) ** 2 * t for t in dias])
    dw = np.diff(w, prepend=0.0)
    passo = (R_BRL - Q) / 252.0 - 0.5 * dw
    rng = np.random.default_rng(semente)
    log_r = []
    for _ in range(caminhos // 5_000):
        z = rng.standard_normal((5_000, len(dias)))
        trajetoria = log(spot / s0) + np.cumsum(passo + np.sqrt(dw) * z, axis=1)
        log_r.append(trajetoria[:, [d - 1 for d in dias_obs]])
    retornos = np.exp(np.vstack(log_r))
    curva = estado.curva("BRL")
    df_em = [fator_desconto_emissor(curva, t, float(estado.spread_emissor_bp)) for t in ts.tempos_observacao]
    tempos, n = ts.tempos_observacao, ts.n_observacoes
    titulos, opcoes = np.zeros(len(retornos)), np.zeros(len(retornos))
    for k, linha in enumerate(retornos):
        ultimo_cupom = 0.0
        for i, (t, g, r) in enumerate(zip(tempos, ts.gatilhos, linha)):
            paga = r >= g or (ts.barreira_cupom is not None and r >= ts.barreira_cupom)
            if paga:
                inicio = ultimo_cupom if ts.memoria else (tempos[i - 1] if i else 0.0)
                opcoes[k] += ts.nominal * ts.cupom * (t - inicio) * exp(-R_BRL * t)
                ultimo_cupom = t
            if i < n - 1 and r >= g:
                titulos[k] = ts.nominal * df_em[i]
                break
            if i == n - 1:
                titulos[k] = ts.nominal * df_em[i]
                if ts.barreira_efetiva is not None and r < ts.barreira_efetiva:
                    opcoes[k] -= ts.nominal * (1.0 - max(r, ts.protecao)) * exp(-R_BRL * t)
    erro = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))  # noqa: E731
    return titulos.mean(), opcoes.mean(), erro(titulos), erro(opcoes)


class TestMonteCarloIndependente(unittest.TestCase):
    def test_contra_passos_diarios_e_payoff_caminho_a_caminho(self):
        casos = {
            "degrau, Phoenix, memória e perda": dict(n_observacoes=6, vencimento=3.0, gatilho=1.0, degrau=0.03,
                                                     barreira_cupom=0.75, protecao=0.0, barreira_protecao=0.65),
            "sem memória, proteção parcial, spot abaixo": dict(n_observacoes=4, gatilho=1.02, memoria=False,
                                                               barreira_cupom=0.85, protecao=0.6,
                                                               barreira_protecao=0.8),
            "clássico, cupom só com o resgate": dict(n_observacoes=8, gatilho=1.0),
        }
        for nome, campos in casos.items():
            with self.subTest(nome):
                estado = _estado(spot=0.95 * S0 if "abaixo" in nome else S0)
                ts = _ts(**campos)
                r = ts.avaliar(estado)
                titulo, opcoes, erro_titulo, erro_opcoes = _referencia(ts, estado)
                _dentro(self, r.titulo, titulo, float(np.hypot(r.erro_titulo, erro_titulo)))
                _dentro(self, r.opcoes, opcoes, float(np.hypot(r.erro_opcoes, erro_opcoes)))


class TestQuanto(unittest.TestCase):
    def test_sp500_em_reais_gatilho_inalcancavel(self):
        estado = EstadoMercado(
            ativos={"SPX": MercadoAtivo(spot=7_000.0, vol=0.17, dividendos=0.013, moeda="USD")},
            curvas={"USD": CurvaPlana(0.042), "BRL": CurvaPlana(0.138)},
            cambios={"USDBRL": MercadoCambio(spot=5.35, vol=0.16)},
            correlacoes={("SPX", "USDBRL"): -0.3}, spread_emissor_bp=100.0,
        )
        ts = Autocall.periodico(ativo="SPX", nivel_inicial=7_000.0, vencimento=2.0, n_observacoes=4, quanto="USDBRL",
                                gatilho=10.0, cupom=0.1, protecao=0.0, barreira_protecao=0.7)
        r = ts.avaliar(estado)
        _dentro(self, r.opcoes, -_perda_europeia(ts, estado), r.erro_opcoes)
        self.assertAlmostEqual(r.titulo, 1_000.0 * fator_desconto_emissor(estado.curva("BRL"), 2.0, 100.0), 9)


class TestPropriedades(unittest.TestCase):
    def test_cupom_entra_de_forma_afim(self):
        estado = _estado()
        base = _ts(barreira_cupom=0.8)
        v = {c: replace(base, cupom=c).avaliar(estado) for c in (0.0, 0.1, 0.25)}
        inclinacao = (v[0.1].opcoes - v[0.0].opcoes) / 0.1
        self.assertAlmostEqual(v[0.25].opcoes, v[0.0].opcoes + 0.25 * inclinacao, places=9)
        self.assertAlmostEqual(v[0.25].titulo, v[0.0].titulo, places=12)

    def test_memoria_vale_pelo_menos_o_mesmo(self):
        estado = _estado()
        com = _ts(barreira_cupom=0.8, memoria=True).avaliar(estado)
        sem = _ts(barreira_cupom=0.8, memoria=False).avaliar(estado)
        self.assertGreater(com.cupons, sem.cupons)
        self.assertEqual(com.titulo, sem.titulo)

    def test_barreira_mais_alta_so_aumenta_a_perda(self):
        estado = _estado()
        perdas = [_ts(barreira_protecao=b).avaliar(estado).perda for b in (0.6, 0.7, 0.8, 1.0)]
        self.assertTrue(all(a < b for a, b in zip(perdas, perdas[1:])), perdas)

    def test_spread_do_emissor_so_mexe_no_titulo(self):
        ts = _ts()
        baixo, alto = ts.avaliar(_estado(spread_bp=0.0)), ts.avaliar(_estado(spread_bp=200.0))
        self.assertLess(alto.titulo, baixo.titulo)
        self.assertEqual(alto.opcoes, baixo.opcoes)

    def test_probabilidades_somam_um(self):
        r = _ts(n_observacoes=6, vencimento=3.0).avaliar(_estado())
        self.assertAlmostEqual(sum(r.prob_resgate) + r.prob_vencimento, 1.0, places=12)
        self.assertLessEqual(r.prob_perda, r.prob_vencimento)
        self.assertTrue(0.5 < r.prazo_esperado < 3.0)


class TestInterface(unittest.TestCase):
    def test_coe_soma_as_pernas_e_nao_tem_payoff_europeu(self):
        estado, ts = _estado(), _ts(caminhos=20_000)
        coe = COE(ts)
        r = ts.avaliar(estado)
        self.assertAlmostEqual(float(coe.valor(estado)), r.valor, places=9)
        d = coe.decompor(estado, **CUSTOS)
        self.assertAlmostEqual(d.titulo, r.titulo, places=9)
        self.assertAlmostEqual(d.opcoes, r.opcoes, places=9)
        with self.assertRaises(TypeError):
            coe.payoff({"IBOV": np.array([S0])})
        self.assertEqual(len(coe.observacoes()), ts.n_observacoes)
        self.assertEqual([o.tipo for o in coe.observacoes()][-1], "vencimento")

    def test_estado_vetorial_igual_aos_cenarios(self):
        ts = _ts(caminhos=20_000)
        spots = np.array([0.9, 1.0, 1.1]) * S0
        vetor = COE(ts).valor(_estado(spot=spots))
        um_a_um = [float(COE(ts).valor(_estado(spot=s))) for s in spots]
        np.testing.assert_allclose(vetor, um_a_um, rtol=0, atol=1e-9)

    def test_tempo_antes_e_depois_da_primeira_observacao(self):
        ts = _ts(caminhos=20_000)
        estado = _estado()
        self.assertTrue(np.isfinite(float(COE(ts).valor(estado.avancar(10 / 252)))))
        with self.assertRaises(ValueError):
            COE(ts).valor(estado.com_tempo(ts.tempos_observacao[0]))

    def test_gregas_pelo_coe(self):
        ts = _ts(caminhos=20_000)
        g = gregas(COE(ts), _estado())
        self.assertGreater(g.delta["IBOV"], 0.0)   # vendido na put da barreira: ganha com a alta
        self.assertLess(g.cs01, 0.0)                # spread maior, título mais barato
        self.assertTrue(np.isfinite(g.theta))

    def test_periodico_em_dias_uteis_inteiros(self):
        ts = _ts(n_observacoes=6, vencimento=3.0)
        self.assertEqual([round(t * 252, 9) for t in ts.tempos_observacao], [126, 252, 378, 504, 630, 756])
        self.assertEqual(ts.gatilhos, (1.0,) * 6)
        self.assertEqual(_ts(degrau=0.05).gatilhos, (1.0, 0.95, 0.9, 0.85))

    def test_validacoes(self):
        ruins = {
            "observação depois do vencimento": dict(tempos_observacao=(0.5, 1.5), vencimento=1.0),
            "observações fora de ordem": dict(tempos_observacao=(1.0, 0.5, 2.0), vencimento=2.0),
            "barreira de proteção com proteção 100%": dict(tempos_observacao=(1.0,), vencimento=1.0, protecao=1.0,
                                                           barreira_protecao=0.7),
            "barreira abaixo da proteção": dict(tempos_observacao=(1.0,), vencimento=1.0, protecao=0.8,
                                                barreira_protecao=0.7),
            "barreira do cupom acima do gatilho": dict(tempos_observacao=(1.0,), vencimento=1.0, gatilho=1.0,
                                                       barreira_cupom=1.05),
            "degrau zera o gatilho": dict(tempos_observacao=(0.5, 1.0, 1.5), vencimento=1.5, gatilho=0.2,
                                          degrau=0.1),
            "cupom em percentual": dict(tempos_observacao=(1.0,), vencimento=1.0, cupom=12.0),
            "proteção acima de 100%": dict(tempos_observacao=(1.0,), vencimento=1.0, protecao=1.05),
        }
        for nome, campos in ruins.items():
            with self.subTest(nome), self.assertRaises(ValueError):
                Autocall(ativo="IBOV", nivel_inicial=S0, **campos)


class TestSolver(unittest.TestCase):
    def test_cupom_resolve_direto(self):
        estado = _estado()
        ts = _ts(caminhos=20_000, barreira_cupom=0.8)
        sol = resolver(ts, estado, "cupom", margem_alvo=0.03, **CUSTOS)
        self.assertEqual(sol.situacao, "resolvido")
        self.assertEqual(sol.metodo, "direto")
        self.assertAlmostEqual(sol.decomposicao.margem / ts.nominal, 0.03, places=8)
        self.assertGreater(sol.valor, 0.0)

    def test_barreira_de_protecao_por_raiz(self):
        estado = _estado()
        ts = _ts(caminhos=20_000, cupom=0.16)
        sol = resolver(ts, estado, "barreira_protecao", margem_alvo=0.015, **CUSTOS)
        self.assertEqual(sol.situacao, "resolvido", sol.mensagem)
        self.assertAlmostEqual(sol.decomposicao.margem / ts.nominal, 0.015, places=7)
        self.assertTrue(0.0 < sol.valor <= 1.0)


if __name__ == "__main__":
    unittest.main()
