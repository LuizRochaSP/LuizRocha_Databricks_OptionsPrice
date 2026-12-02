"""Uma rodada de estruturação (etapa A5 do plano de COE): o que o notebook 12 calcula, grava e reporta.

    est = estruturar(ts, estado, custo_distribuicao=0.015, custo_operacional=0.0025, reservas=0.0025,
                     parametro="participacao", margem_alvo=0.015, por_ano=True)
    print(est.texto(proveniencia=rodada.proveniencia()))

- Custos, reservas e margem alvo: por ano de prazo (`por_ano=True`, a política decidida em 30/11/2026) ou valores
  totais. Por ano, cada rubrica vale taxa × prazo (anos DU/252) do nominal, paga na emissão: é como o mercado cobra.
  Os DIEs públicos de COEs de S&P 500 em reais declaram a distribuição de 0,75% a 2% ao ano e deixam de 3,2% a 3,9%
  ao ano para custos e margem (conferência do A6). O relatório mostra as duas formas.
- A decomposição do termsheet como foi digitado.
- O solver, quando há parâmetro e margem alvo: o termsheet resolvido e a decomposição dele (ou, fora do alcance, a
  do extremo mais próximo, com a mensagem do solver).
- As gregas iniciais do COE final (o resolvido, se houver; senão o digitado), por perna, e o DV01 por vértice.
  Sinal do investidor: o emissor está vendido no COE.
- A vol lida em cada nível do pacote (strike e cap), com a regra da superfície: a vol cotada (ACT/365 no IBOV), a
  do pricer (reescalada para o prazo em DU/252) e a regra (interpolada, fora dos strikes, fora dos vencimentos).
- A cobertura da superfície: por vencimento, os pontos (os que ficam e o que a limpeza tirou), a faixa de strikes
  com dados e se ela cobre o strike e o cap; e o prazo pela regra da cobertura (o vencimento mais longo que cobre os
  dois).
- Avisos: prazo além da superfície ou do último vértice DI, vol fora dos strikes com dados, vencimentos descartados
  por falta de pontos, pontos tirados porque a call subia com o strike e perda de convexidade nos vencimentos do
  prazo, margem fora do alcance.
- No S&P 500 em reais (termsheet com `quanto`): câmbio, vol do câmbio, correlação, o ajuste Quanto do drift no
  strike e o forward, o r USD e o q do SPX no prazo (ACT/365). O DV01 sai por moeda: DI pré e juros em USD.

`texto()` é o relatório para enviar; `como_dict()` é o JSON que o notebook grava.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta

import numpy as np

from ibov_barrier.coe.estrutura import COE, Decomposicao, TermsheetBase, _finito_positivo, _fracao, _pct
from ibov_barrier.coe.solver import Solucao, resolver
from ibov_barrier.coe.titulo import percentual_cdi_de_spread
from ibov_barrier.produtos.gregas import Gregas, dv01_por_vertice, gregas, vega_por_vencimento
from ibov_barrier.produtos.mercado import EstadoMercado

# 2 (A6): vol cotada e do pricer, regra por vencimento, cobertura; 3: limpeza dos pontos; 4: S&P 500 em reais
# (termsheet.quanto, mercado.quanto, DV01 por moeda nas gregas); 5: custos e margem por ano de prazo (custos.base,
# *_ao_ano, prazo_anos; decomposicao.prazo_anos e margem_ao_ano); 6: vega por vencimento e, nas gregas, as
# sensibilidades do câmbio (delta, vega e correlação; B3 do plano).
SCHEMA_ESTRUTURACAO = 6

# Rubricas de custo que podem vir por ano de prazo (a margem alvo também).
_RUBRICAS_DE_CUSTO = ("custo_distribuicao", "custo_operacional", "reservas")


LIMPEZA_DA_SUPERFICIE = ("só opções fora do dinheiro; sai o menor conjunto de pontos para a call não subir com o "
                         "strike; a perda de convexidade só é reportada")


def _br(x: float, casas: int = 2) -> str:
    """1234567.891 -> '1.234.567,89'."""
    return f"{x:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _brl(x: float) -> str:
    return ("-R$ " if x < 0 else "R$ ") + _br(abs(x))


def _anos(t: float) -> str:
    """1.5238 -> '1,5238 ano'; 3.0 -> '3 anos'."""
    numero = _br(t, 4).rstrip("0").rstrip(",")
    return f"{numero} {'ano' if t < 2 else 'anos'}"


@dataclass(frozen=True)
class NivelVol:
    """Vol lida num nível do pacote de opções.

    - `vol`: a vol cotada na superfície (por ano ACT/365 no IBOV), com o choque de vol do estado.
    - `vol_pricer`: a vol que o pricer usa, no prazo do ativo (DU/252): mesma variância total.
    - `regra`: "interpolada", "fora dos strikes (vol plana em k)", "... (vol plana em T)" ou "plana" (vol número).
    - `t_superficie`: o T da superfície em que a vol foi lida.
    """

    rotulo: str
    nivel: float
    fracao: float     # do nível inicial
    vol: float
    regra: str
    vol_pricer: float
    t_superficie: float


@dataclass(frozen=True)
class Estruturacao:
    termsheet: TermsheetBase
    decomposicao: Decomposicao
    solucao: Solucao | None
    custos: dict
    gregas: dict[str, Gregas]
    dv01_vertices: dict[float, float]
    vols: tuple[NivelVol, ...]
    taxa_pre: float
    percentual_cdi: float | None
    avisos: tuple[str, ...]
    spot: float
    data_mercado: date | None
    cobertura: tuple[dict, ...] = ()
    prazo_cobertura: int | None = None
    min_pontos: int | None = None
    quanto: dict | None = None
    vega_vencimentos: tuple[dict, ...] = ()   # vega do COE final por vencimento da superfície (só os não nulos)

    @property
    def termsheet_final(self) -> TermsheetBase:
        """O resolvido, quando o solver resolveu; senão o digitado."""
        return self.solucao.termsheet if self.solucao is not None and self.solucao.viavel else self.termsheet

    @property
    def decomposicao_final(self) -> Decomposicao:
        return self.solucao.decomposicao if self.solucao is not None and self.solucao.viavel else self.decomposicao

    # ------------------------------------------------------------------------------------------ saída

    def como_dict(self) -> dict:
        """JSON do notebook 12 (tipos puros)."""
        def termsheet(ts: TermsheetBase) -> dict:
            dados = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in asdict(ts).items()}
            return dict(dados, tipo=type(ts).__name__, descricao=ts.descricao(), dias_uteis=ts.dias_uteis)

        d = self.decomposicao
        return {
            "schema_version": SCHEMA_ESTRUTURACAO,
            "market_date": self.data_mercado.isoformat() if self.data_mercado else None,
            "spot": self.spot,
            "termsheet": termsheet(self.termsheet),
            "custos": dict(self.custos),
            "mercado": {"spread_emissor_bp": d.spread_emissor_bp, "taxa_pre": self.taxa_pre,
                        "taxa_emissor": d.taxa_emissor, "percentual_cdi": self.percentual_cdi,
                        "vols": [asdict(v) for v in self.vols], "quanto": self.quanto},
            "decomposicao": d.como_dict(),
            "solver": None if self.solucao is None else self.solucao.como_dict(),
            "termsheet_final": termsheet(self.termsheet_final),
            "decomposicao_final": self.decomposicao_final.como_dict(),
            "gregas": {perna: g.como_dict() for perna, g in self.gregas.items()},
            "dv01_por_vertice": {str(int(du)): v for du, v in self.dv01_vertices.items()},
            "vega_por_vencimento": [dict(linha) for linha in self.vega_vencimentos],
            "superficie": {"regra": "por vencimento: linear em k, plana além dos strikes; variância total linear em T",
                           "limpeza": LIMPEZA_DA_SUPERFICIE,
                           "min_pontos": self.min_pontos, "prazo_por_cobertura_du": self.prazo_cobertura,
                           "vencimentos": [dict(linha) for linha in self.cobertura]},
            "avisos": list(self.avisos),
        }

    def _cascata(self, d: Decomposicao) -> list[str]:
        largura = max(len(rotulo) for rotulo, _, _ in d.linhas())
        linhas = [f"  {rotulo:<{largura}}  {_brl(reais):>20}  {_pct(fracao):>8}" for rotulo, reais, fracao in d.linhas()]
        if d.margem_ao_ano is not None:
            linhas.append(f"  Margem por ano de prazo: {_pct(d.margem_ao_ano)} a.a. ({_anos(d.prazo)})")
        return linhas

    def _linha_custos(self) -> str:
        c = self.custos
        total = sum(c[campo] for campo in _RUBRICAS_DE_CUSTO)
        if c.get("base") == "ao_ano":
            partes = ", ".join(f"{rotulo} {_pct(c[f'{campo}_ao_ano'])} a.a. = {_pct(c[campo])}" for campo, rotulo in
                               zip(_RUBRICAS_DE_CUSTO, ("distribuição", "operacional", "reservas")))
            return (f"Custos por ano de prazo (% do nominal, pagos na emissão; prazo de {_anos(c['prazo_anos'])}): "
                    f"{partes}; total {_pct(total / c['prazo_anos'])} a.a. = {_pct(total)}; preço de emissão "
                    f"{_pct(c['preco_emissao'])}")
        ao_ano = f" (total {_pct(total)}, ou {_pct(total / c['prazo_anos'])} a.a. no prazo)" if c.get("prazo_anos") else ""
        return (f"Custos (% do nominal): distribuição {_pct(c['custo_distribuicao'])}, operacional "
                f"{_pct(c['custo_operacional'])}, reservas {_pct(c['reservas'])}{ao_ano}; preço de emissão "
                f"{_pct(c['preco_emissao'])}")

    def _alvo(self, s: Solucao) -> str:
        """'2,5%' ou, por ano de prazo, '1,5% a.a. × 1,5238 ano = 2,29%'."""
        c = self.custos
        if c.get("base") == "ao_ano" and c.get("margem_alvo_ao_ano") is not None:
            return f"{_pct(c['margem_alvo_ao_ano'])} a.a. × {_anos(c['prazo_anos'])} = {_pct(s.margem_alvo)}"
        return _pct(s.margem_alvo)

    def texto(self, *, proveniencia: dict | None = None, agora: datetime | None = None) -> str:
        """Relatório em texto para enviar (o padrão dos notebooks: abre com o título e fecha com FIM)."""
        ts, d = self.termsheet, self.decomposicao
        quando = f" | {agora:%Y-%m-%d %H:%M} (Brasília)" if agora else ""
        linhas = [f"RELATÓRIO COE ESTRUTURAÇÃO{quando}"]
        if proveniencia:
            p = proveniencia
            linhas.append(f"Rodada: {p['validation_file']} | {p['results_file']} | SHA-256 {p['results_sha256'][:12]}… "
                          f"| mercado {p['market_date']} | {p['validation_decision']} "
                          f"(WARN {p['validation_warn_count']})")
            if "quanto_file" in p:
                linhas.append(f"Câmbio e correlação: {p['quanto_file']} (janela {p.get('janela') or '?'}) | curva DI: "
                              f"{p.get('sprd_file')} de {p.get('sprd_date')}, até {p.get('curva_di_ultimo_du')} DU")
            if p.get("superficie") == "ajustada":
                n = p["forma_pregoes"]
                linhas.append(f"Vol: superfície ajustada, com a forma do sorriso pela mediana de {n} "
                              f"{'pregão' if n == 1 else 'pregões'} ({p['forma_de']} a {p['forma_ate']}; b "
                              f"{_br(p['forma_b'], 4)}, c {_br(p['forma_c'], 4)}) e o nível de cada vencimento do dia")
        cdi ="" if self.percentual_cdi is None else f" ({_br(self.percentual_cdi, 1)}% do CDI)"
        spread = _br(d.spread_emissor_bp, 1).removesuffix(",0")
        linhas.append(f"Mercado: {ts.ativo} {_br(self.spot)} | DI pré no prazo {_pct(self.taxa_pre)} a.a. | spread do "
                      f"emissor {spread} bp{cdi}, informado à mão (decisão 2 da seção 8) | "
                      f"taxa do emissor {_pct(d.taxa_emissor)} a.a.")
        if self.quanto:
            q = self.quanto
            linhas.append(f"Quanto ({q['par']}): câmbio {_br(q['cambio'], 4)} | vol do câmbio {_pct(q['vol_cambio'])} | "
                          f"correlação {ts.ativo} x câmbio {_br(q['correlacao'], 3)} | ajuste do drift no strike "
                          f"{_pct(q['ajuste_drift'])} a.a. (−ρ·σ_{ts.ativo}·σ_câmbio)")
            linhas.append(f"{ts.ativo} no prazo (ACT/365, T {_br(q['t'], 4)}): forward {_br(q['forward'])} | r "
                          f"{q['moeda_ativo']} {_pct(q['taxa_ativo'])} | dividendos {_pct(q['dividendos'])} "
                          f"(taxas contínuas)")
        if self.vols:
            linhas.append("Vol cotada: " + " | ".join(
                f"{v.rotulo} {_pct(v.fracao)} ({_br(v.nivel)}) {_pct(v.vol)}, {v.regra}" for v in self.vols))
            linhas.append(f"Vol no pricer (prazo em DU, mesma variância total; T da superfície "
                          f"{_br(self.vols[0].t_superficie, 4)}): "
                          + " | ".join(f"{v.rotulo} {_pct(v.vol_pricer)}" for v in self.vols))
        if self.cobertura:
            rotulos = [v.rotulo for v in self.vols]
            linhas.append(f"Cobertura da superfície (depois da limpeza: só fora do dinheiro e sem a call subindo com "
                          f"o strike; vencimentos com pelo menos {self.min_pontos} pontos entram na regra):")
            for c in self.cobertura:
                cobre = ", ".join(f"{r} {'sim' if c.get(f'cobre_{r}') else 'não'}" for r in rotulos)
                entra = "" if c["entra"] else " | fora da regra"
                faixa = ("sem pontos" if c.get("strike_min_pct") is None else
                         f"strikes {_pct(c['strike_min_pct'])} a {_pct(c['strike_max_pct'])} do spot")
                quando = f" | {date.fromisoformat(c['vencimento']):%d/%m/%Y}" if c.get("vencimento") else ""
                linhas.append(f"  {c['du']:>4} DU{quando} | {c['pontos']:>3} pontos{_limpeza(c)} | {faixa} | "
                              f"{cobre}{entra}")
            prazo = "nenhum" if self.prazo_cobertura is None else f"{self.prazo_cobertura} DU"
            linhas.append(f"  Vencimento mais longo que cobre {' e '.join(rotulos)}: {prazo}")
        linhas.append(self._linha_custos())
        linhas += ["", f"Termsheet digitado: {ts.descricao()} | nominal {_brl(ts.nominal)}",
                   "Decomposição (R$ e % do nominal):", *self._cascata(d)]

        if self.solucao is not None:
            s = self.solucao
            linhas += ["", f"Solver: {s.rotulo} para margem de {self._alvo(s)} -> {s.situacao} ({s.metodo}; a "
                           f"margem vai de {_pct(s.margem_minima)} a {_pct(s.margem_maxima)} no intervalo)",
                       f"  {s.mensagem}"]
            titulo = "Termsheet resolvido" if s.viavel else "Extremo mais próximo do alvo"
            linhas += [f"{titulo}: {s.termsheet.descricao()}", "Decomposição:", *self._cascata(s.decomposicao)]

        g = self.gregas["COE"]
        ativo = ts.ativo
        delta, gamma, vega = g.delta.get(ativo, 0.0), g.gamma.get(ativo, 0.0), g.vega.get(ativo, 0.0)
        um_pct = 0.01 * self.spot
        qual = "resolvido" if self.termsheet_final is not ts else "digitado"
        linhas += ["", f"Gregas iniciais do COE {qual} (sinal do investidor; o emissor está vendido):",
                   f"  Delta: {_brl(delta)} por ponto | {_brl(delta * um_pct)} por +1% do {ativo}",
                   f"  Gamma: P&L de 2ª ordem para ±1% do {ativo}: {_brl(0.5 * gamma * um_pct ** 2)}",
                   f"  Vega: {_brl(vega)} por +1 ponto de vol"]
        if self.vega_vencimentos:
            soma = sum(v["vega"] for v in self.vega_vencimentos)
            linhas.append("  Vega por vencimento (+1 ponto de vol só nele): " + " | ".join(
                f"{v['du']} DU" + (f" ({date.fromisoformat(v['vencimento']):%d/%m/%Y})" if v.get("vencimento") else "")
                + f" {_brl(v['vega'])}" for v in self.vega_vencimentos) + f" | soma {_brl(soma)}")
        linhas.append(f"  DV01 (DI pré, paralelo): {_brl(g.dv01.get(ts.moeda, 0.0))} por +1 bp")
        linhas += [f"  DV01 (juros em {moeda}, paralelo): {_brl(valor)} por +1 bp" for moeda, valor in g.dv01.items()
                   if moeda != ts.moeda]
        maiores = [kv for kv in sorted(self.dv01_vertices.items(), key=lambda kv: -abs(kv[1]))[:3]
                   if abs(kv[1]) >= 0.005]
        if maiores:
            linhas.append("  DV01 nos maiores vértices: " + ", ".join(f"{int(du)} DU {_brl(v)}" for du, v in maiores))
        if g.cs01 is not None:
            linhas.append(f"  CS01 (spread do emissor): {_brl(g.cs01)} por +1 bp")
        linhas.append(f"  Theta: {_brl(g.theta)} por dia útil")
        for par, dc in g.delta_cambio.items():
            cambio = float(self.quanto["cambio"]) if self.quanto and self.quanto.get("par") == par else None
            delta_pct = f"{_brl(dc * cambio * 0.01)} por +1% do câmbio" if cambio else f"{_brl(dc)} por +1 do câmbio"
            linhas.append(f"  Câmbio ({par}): delta {delta_pct} | vega do câmbio {_brl(g.vega_cambio.get(par, 0.0))} "
                          f"por +1 ponto de vol | correlação {ativo} x {par} "
                          f"{_brl(g.correlacao.get(f'{ativo},{par}', 0.0))} por +0,01")
        linhas.append("  Por perna (delta por +1% | vega | DV01 | CS01): " + " ; ".join(
            f"{perna} {_brl(x.delta.get(ativo, 0.0) * um_pct)} | {_brl(x.vega.get(ativo, 0.0))} | "
            f"{_brl(x.dv01.get(ts.moeda, 0.0))} | {_brl(x.cs01 or 0.0)}" for perna, x in self.gregas.items()
            if perna != "COE"))

        linhas += ["", "Avisos:"] + ([f"  - {a}" for a in self.avisos] or ["  (nenhum)"])
        linhas.append("FIM DO RELATÓRIO")
        return "\n".join(linhas)


# --------------------------------------------------------------------------------------------- montagem

def _com_data(cobertura: list[dict], data: date | None) -> list[dict]:
    """Acrescenta a data de cada vencimento (data de mercado + T em dias corridos, ACT/365). Dois vencimentos podem
    ter o mesmo DU: o S&P 500 vence em dias sem pregão na B3 (24/12, 31/12), que contam como o dia útil anterior."""
    if data is None:
        return list(cobertura)
    return [{**c, "vencimento": (data + timedelta(days=round(c["t"] * 365))).isoformat()} for c in cobertura]


def _limpeza(c: dict) -> str:
    """" (de 6: 1 dentro do dinheiro, 1 com a call subindo; convexidade perdida em 2)" para a linha da cobertura."""
    partes = []
    if c.get("dentro_do_dinheiro"):
        partes.append(f"{c['dentro_do_dinheiro']} dentro do dinheiro")
    if c.get("call_subia"):
        partes.append(f"{c['call_subia']} com a call subindo")
    dados = c.get("pontos_dados")
    texto = f"de {dados}: " + ", ".join(partes) if partes and dados is not None else ", ".join(partes)
    if c.get("perdas_de_convexidade"):
        texto += ("; " if texto else "") + f"convexidade perdida em {c['perdas_de_convexidade']}"
    return f" ({texto})" if texto else ""


def _niveis(ts: TermsheetBase) -> dict[str, float]:
    """Os níveis do pacote de opções com strike: {"strike": ..., "cap": ...} (o cap só quando há)."""
    niveis = {}
    for rotulo, atributo in (("strike", "nivel_strike"), ("cap", "nivel_cap")):
        nivel = getattr(ts, atributo, None)
        if nivel is not None:
            niveis[rotulo] = float(nivel)
    return niveis


def _vols(ts: TermsheetBase, estado: EstadoMercado) -> tuple[NivelVol, ...]:
    mercado = estado.ativo(ts.ativo)
    saida = []
    for rotulo, nivel in _niveis(ts).items():
        vol_pricer = float(mercado.vol_em(nivel, ts.vencimento))
        if hasattr(mercado.vol, "cotada"):
            t = mercado.vol.tempo_superficie(ts.vencimento)
            vol, regra = mercado.vol.cotada(nivel, ts.vencimento, t_sup=t)
            vol += float(mercado.choque_vol)
        else:
            t, vol, regra = ts.vencimento, vol_pricer, "plana"
        saida.append(NivelVol(rotulo, nivel, nivel / ts.nivel_inicial, float(vol), regra, vol_pricer, float(t)))
    return tuple(saida)


def _quanto(ts: TermsheetBase, estado: EstadoMercado, vols) -> dict | None:
    """Os números do Quanto no prazo do COE, por ano corrido (a base em que as vols foram medidas)."""
    par = getattr(ts, "quanto", None)
    if not par:
        return None
    mercado = estado.ativo(ts.ativo)
    cambio = estado.cambio(par)
    rho = estado.correlacao(ts.ativo, par)
    superficie = mercado.vol
    prazo = ts.vencimento
    t = float(superficie.tempo_superficie(prazo)) if hasattr(superficie, "tempo_superficie") else prazo
    vol_cambio = float(getattr(cambio.vol, "vol_anual", cambio.vol_em(prazo)))
    vol_strike = next((v.vol for v in vols if v.rotulo == "strike"), float(mercado.vol_em(ts.nivel_inicial, prazo)))
    taxa = float(estado.curva(mercado.moeda).taxa_em(prazo)) * prazo / t
    dividendos = float(mercado.dividendos_em(prazo)) * prazo / t
    forward = (float(superficie.forward(prazo, t)) if hasattr(superficie, "forward")
               else float(mercado.spot) * math.exp((taxa - dividendos) * t))
    return {"par": par, "cambio": float(np.asarray(cambio.spot)), "vol_cambio": vol_cambio, "correlacao": rho,
            "vol_ativo_strike": float(vol_strike), "ajuste_drift": -rho * float(vol_strike) * vol_cambio, "t": t,
            "moeda_ativo": mercado.moeda, "taxa_ativo": taxa, "dividendos": dividendos, "forward": forward}


def _avisos(ts: TermsheetBase, estado: EstadoMercado, vols, solucao) -> list[str]:
    avisos = []
    superficie = estado.ativo(ts.ativo).vol
    avisos += list(getattr(superficie, "avisos", ()))
    descartados = getattr(superficie, "descartados", ())
    if descartados:
        avisos.append(f"Vencimentos com menos de {superficie.min_pontos} pontos ficam fora da regra da vol: "
                      + ", ".join(f"{v.dias_uteis} DU ({v.pontos} ponto{'s' if v.pontos > 1 else ''})"
                                  for v in descartados) + ".")
    if hasattr(superficie, "vencimentos_usados"):
        for v in superficie.vencimentos_usados(superficie.tempo_superficie(ts.vencimento)):
            if v.removidos:
                f = superficie.forward(v.prazo, v.t)
                n = len(v.removidos)
                lista = ", ".join(f"{_br(f * math.exp(k), 0)} ({tipo.lower() or 'opção'}, vol {_pct(vol)})"
                                  for k, vol, tipo in v.removidos)
                avisos.append(f"Vencimento de {v.dias_uteis} DU: {n} ponto{'s' if n > 1 else ''} fora porque a call "
                              f"subia com o strike (arbitragem estática): {lista}.")
            if v.convexidade:
                avisos.append(f"Vencimento de {v.dias_uteis} DU: a call perde a convexidade em {v.convexidade} "
                              f"trecho(s) entre os pontos que ficam (arbitragem de borboleta, só reportada).")
    alem_da_superficie = hasattr(superficie, "prazo_maximo") and ts.vencimento > superficie.prazo_maximo + 1e-12
    if alem_da_superficie:
        ultimo = superficie.vencimentos[-1].dias_uteis if hasattr(superficie, "vencimentos") else None
        onde = f"{ultimo} DU" if ultimo is not None else f"{_br(superficie.prazo_maximo, 2)} ano"
        avisos.append(f"O prazo do COE ({ts.dias_uteis} DU) passa do último vencimento da regra da vol ({onde}): "
                      f"a vol fica plana em T a partir dele, sem estrutura a termo (reserva de modelo na etapa C5).")
    curva = estado.curva(ts.moeda)
    vertices = getattr(curva, "vertices", ())
    if vertices and ts.dias_uteis > max(vertices):
        avisos.append(f"O prazo do COE ({ts.dias_uteis} DU) passa do último vértice DI ({int(max(vertices))} DU): a "
                      f"taxa segue o forward do último segmento.")
    for v in vols:
        if "fora dos strikes" in v.regra:
            avisos.append(f"Vol do {v.rotulo} (nível de {_pct(v.fracao)} do S0) fora dos strikes com dados: plana "
                          f"em k a partir do strike mais próximo do vencimento.")
    if solucao is not None and not solucao.viavel:
        avisos.append(f"Solver: {solucao.mensagem}")
    return avisos


def custos_no_prazo(prazo: float, *, preco_emissao: float = 1.0, custo_distribuicao: float = 0.0,
                    custo_operacional: float = 0.0, reservas: float = 0.0, margem_alvo: float | None = None,
                    por_ano: bool = False) -> dict:
    """Custos, reservas e margem alvo na emissão e por ano de prazo, a partir do que foi digitado.

    - `por_ano=True`: custos, reservas e margem alvo vêm em fração do nominal por ano de prazo; o valor na emissão é
      taxa × `prazo` (anos DU/252). `por_ano=False`: vêm em fração do nominal, valores na emissão.
    - O preço de emissão é sempre na emissão.

    Devolve {"base", "prazo_anos", "preco_emissao", "custo_distribuicao", ..., "custo_distribuicao_ao_ano", ...,
    "margem_alvo", "margem_alvo_ao_ano"}: os valores na emissão vão para `COE.decompor` e `resolver`.
    """
    _finito_positivo("prazo", prazo)
    digitados = dict(custo_distribuicao=custo_distribuicao, custo_operacional=custo_operacional, reservas=reservas)
    fator = prazo if por_ano else 1.0
    saida = {"base": "ao_ano" if por_ano else "total", "prazo_anos": float(prazo), "preco_emissao": preco_emissao}
    for campo, valor in digitados.items():
        if por_ano:
            _fracao(f"{campo} ao ano", valor, 0.0, 1.0)
            if valor * prazo > 1.0:
                raise ValueError(f"{campo}: {_pct(valor)} ao ano × {_anos(prazo)} passa de 100% do nominal")
        saida[campo] = valor * fator
        saida[f"{campo}_ao_ano"] = valor * fator / prazo
    if margem_alvo is None:
        saida["margem_alvo"] = saida["margem_alvo_ao_ano"] = None
    else:
        if por_ano:
            _fracao("margem_alvo ao ano", margem_alvo, -1.0, 1.0)
        saida["margem_alvo"] = margem_alvo * fator
        saida["margem_alvo_ao_ano"] = margem_alvo * fator / prazo
    return saida


def decompor_em(est: Estruturacao, estado: EstadoMercado) -> Decomposicao:
    """A decomposição do termsheet final de `est` noutro mercado, com o mesmo preço de emissão e os mesmos custos e
    reservas na emissão. Serve para comparar superfícies: no IBOV, a ajustada (a do preço) contra a do dia."""
    na_emissao = {campo: est.custos[campo] for campo in ("preco_emissao", *_RUBRICAS_DE_CUSTO)}
    return COE(est.termsheet_final).decompor(estado, **na_emissao)


def estruturar(termsheet: TermsheetBase, estado: EstadoMercado, *, preco_emissao: float = 1.0,
               custo_distribuicao: float = 0.0, custo_operacional: float = 0.0, reservas: float = 0.0,
               parametro: str | None = None, margem_alvo: float | None = None, por_ano: bool = False,
               avisos: tuple[str, ...] | list[str] = ()) -> Estruturacao:
    """Decomposição, solver (se `parametro` e `margem_alvo`), gregas iniciais, vols e avisos.

    Percentuais em fração do nominal. Com `por_ano=True`, custos, reservas e margem alvo são por ano de prazo
    (`custos_no_prazo`). `avisos`: os da rodada (data de mercado, ressalvas), somados aos daqui.
    """
    if (parametro is None) != (margem_alvo is None):
        raise ValueError("informe parametro e margem_alvo juntos (ou nenhum dos dois)")
    custos = custos_no_prazo(termsheet.vencimento, preco_emissao=preco_emissao, custo_distribuicao=custo_distribuicao,
                             custo_operacional=custo_operacional, reservas=reservas, margem_alvo=margem_alvo,
                             por_ano=por_ano)
    na_emissao = {campo: custos[campo] for campo in ("preco_emissao", *_RUBRICAS_DE_CUSTO)}
    coe = COE(termsheet)
    decomposicao = coe.decompor(estado, **na_emissao)
    solucao = None if parametro is None else resolver(termsheet, estado, parametro,
                                                      margem_alvo=custos["margem_alvo"], **na_emissao)
    final = solucao.termsheet if solucao is not None and solucao.viavel else termsheet
    coe_final = COE(final)
    pernas = {"COE": coe_final, "Título": coe_final.titulo(), "Opções": coe_final.opcoes()}
    gregas_pernas = {nome: gregas(produto, estado) for nome, produto in pernas.items()}
    vega_vencimentos = ()
    if hasattr(estado.ativo(final.ativo).vol, "com_choque_no_vencimento"):
        linhas = [v for v in vega_por_vencimento(coe_final, estado, final.ativo) if abs(v["vega"]) >= 1e-6]
        vega_vencimentos = tuple(_com_data(linhas, estado.data))
    try:
        vertices = dv01_por_vertice(coe_final, estado, final.moeda)
    except TypeError:  # curva sem vértices (CurvaPlana)
        vertices = {}

    curva = estado.curva(termsheet.moeda)
    prazo = termsheet.vencimento
    taxa_pre = float(np.asarray(curva.fator_desconto(prazo))) ** (-1.0 / prazo) - 1.0
    try:
        cdi = percentual_cdi_de_spread(curva, float(estado.spread_emissor_bp), prazo)
    except ValueError:
        cdi = None
    vols = _vols(final, estado)
    superficie = estado.ativo(termsheet.ativo).vol
    cobertura, prazo_cobertura, min_pontos = (), None, None
    if hasattr(superficie, "cobertura"):
        from ibov_barrier.produtos.rodada import prazo_por_cobertura

        niveis = _niveis(final)
        cobertura = tuple(_com_data(superficie.cobertura(niveis), estado.data))
        prazo_cobertura = prazo_por_cobertura(superficie, list(niveis.values()))
        min_pontos = int(superficie.min_pontos)
    return Estruturacao(termsheet=termsheet, decomposicao=decomposicao, solucao=solucao, custos=custos,
                        gregas=gregas_pernas, dv01_vertices=vertices, vols=vols, taxa_pre=taxa_pre,
                        percentual_cdi=cdi, avisos=tuple(list(avisos) + _avisos(final, estado, vols, solucao)),
                        spot=float(estado.ativo(termsheet.ativo).spot), data_mercado=estado.data,
                        cobertura=cobertura, prazo_cobertura=prazo_cobertura, min_pontos=min_pontos,
                        quanto=_quanto(final, estado, vols), vega_vencimentos=vega_vencimentos)
