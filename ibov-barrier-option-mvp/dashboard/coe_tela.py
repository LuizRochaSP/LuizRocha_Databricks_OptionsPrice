"""Estruturação de COE no app (etapa A7 do plano de COE): o notebook 12 numa tela.

O mercado é o da última rodada aprovada, com as mesmas regras do notebook 12 (o motor é o mesmo, copiado em
``dashboard/ibov_barrier``):

- **Ibovespa:** a evidência ``VALIDATION_superficieVol_*`` aprovada da data de mercado mais recente (02) e o RESULTS
  dela (01), com o SHA-256 conferido; curva DI, q(T) e superfície do RESULTS. A vol é a da superfície ajustada (B4,
  02/12/2026): a forma do sorriso pela mediana dos últimos 20 pregões aprovados (``forma_recente``) e o nível de cada
  vencimento do dia com pelo menos 3 pontos. A tela mostra também a margem do mesmo termsheet com a superfície do dia.
  O prazo padrão continua o da superfície do dia (o vencimento mais longo com pelo menos 3 pontos).
- **S&P 500 em reais (Quanto):** a ``VALIDATION_spx_superficie_*`` aprovada mais recente (11) e o RESULTS dela (07);
  câmbio, vol do câmbio e correlação do ``RESULTS_quanto_*`` do 09 da mesma data; a curva DI1 inteira do SPRD da
  B3 (notebook 00), lida da pasta ``data`` do Git folder de produção.

A pasta de resultados é lida pelo SDK (``PastaWorkspace``), que cumpre o protocolo ``Pasta`` do motor: a
aprovação e a conferência do SHA-256 são as mesmas do notebook.

Custos, reservas e margem alvo são por ano de prazo (decisão 3 do plano, 30/11/2026); o valor na emissão é a taxa
ao ano × o prazo em anos (DU/252). Padrões: distribuição 1,5%, operacional 0,25%, reservas 0,25% e margem 1,5%,
todos ao ano, dentro dos 3,2% a 3,9% a.a. dos COEs públicos de S&P 500 em reais (DIEs, A6).

Os textos do motor (termsheet, mensagem do solver, avisos, relatório) já vêm no padrão brasileiro. O
``formato_br`` troca vírgula e ponto entre dígitos em tudo o que vai para a tela; a troca é uma involução, então
``_do_motor`` troca antes, e o texto chega à tela como o motor escreveu.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from io import BytesIO
from pathlib import PurePosixPath

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import formato_br
import multiativos
from ibov_barrier.coe import COE, Estruturacao, Participacao, decompor_em, estruturar
from ibov_barrier.produtos import (ATIVO_SPX, PAR_QUANTO, EstadoMercado, curva_di_longa, estado_ibov,
                                   estado_spx_brl, forma_recente, insumos_quanto, ultima_rodada_aprovada)

DU_ANO = 252
ATIVOS = {"ibov": "Ibovespa", "spx": "S&P 500 em reais (Quanto)"}
PARAMETROS = {"nenhum": "Nenhum (só a decomposição)", "participacao": "Participação", "protecao": "Proteção",
              "cap": "Cap", "strike": "Strike"}
# Custos e margem por ano de prazo (% a.a.), os padrões do notebook 12.
PADROES = {"distribuicao": 1.5, "operacional": 0.25, "reservas": 0.25, "margem": 1.5, "spread": 100.0}


# ------------------------------------------------------------------------------------- leitura

@dataclass
class PastaWorkspace:
    """Uma pasta do Workspace lida pelo SDK (protocolo ``Pasta`` do motor). ``cliente``: o ``WorkspaceClient``."""

    cliente: object
    base: str
    _nomes: list | None = field(default=None, init=False, repr=False)

    def nomes(self) -> list[str]:
        if self._nomes is None:
            self._nomes = sorted(PurePosixPath(o.path).name for o in self.cliente.workspace.list(self.base)
                                 if str(getattr(o, "object_type", "FILE")).endswith("FILE"))
        return self._nomes

    def ler(self, nome: str) -> bytes:
        if not nome or nome not in self.nomes():
            raise FileNotFoundError(f"{self.base}/{nome}")
        with self.cliente.workspace.download(f"{self.base}/{nome}") as f:
            return f.read()

    def caminho(self, nome: str) -> PurePosixPath:
        return PurePosixPath(self.base) / nome


def leitor_workspace(cliente, base: str) -> Callable[[str], bytes]:
    """``ler(caminho relativo)`` numa pasta com subpastas (a ``data`` do 00): ``FileNotFoundError`` se não existe."""
    def ler(relativo: str) -> bytes:
        try:
            with cliente.workspace.download(f"{base}/{relativo}") as f:
                return f.read()
        except Exception as exc:  # o SDK levanta NotFound / ResourceDoesNotExist
            if type(exc).__name__ in ("NotFound", "ResourceDoesNotExist") or "does not exist" in str(exc).lower():
                raise FileNotFoundError(f"{base}/{relativo}") from None
            raise
    return ler


def sprd_mais_recente(ler: Callable[[str], bytes], ate: date, *, dias: int = 10) -> tuple[date, BytesIO]:
    """O SPRD mais recente em ``<data>/<AAAA-MM-DD>/SPRD<aammdd>.zip`` com data até ``ate`` (a regra do 00 e do 12)."""
    for k in range(dias + 1):
        d = ate - timedelta(days=k)
        relativo = f"{d.isoformat()}/SPRD{d:%y%m%d}.zip"
        try:
            dados = ler(relativo)
        except FileNotFoundError:
            continue
        arquivo = BytesIO(dados)
        arquivo.name = PurePosixPath(relativo).name
        return d, arquivo
    raise FileNotFoundError(f"Nenhum SPRD entre {ate - timedelta(days=dias)} e {ate} na pasta data (notebook 00).")


@dataclass(frozen=True)
class MercadoCOE:
    """O mercado de um ativo para a tela: estado (spread zero), proveniência, avisos e o prazo padrão."""

    chave: str                 # "ibov" ou "spx"
    ativo: str                 # nome no EstadoMercado
    quanto: str | None
    estado: EstadoMercado
    proveniencia: dict
    avisos: tuple[str, ...]
    prazo_padrao: int          # DU: o último vencimento da regra da vol
    nota_prazo: str = ""       # por que o padrão é esse (e os vencimentos mais longos que ficaram fora)
    estado_dia: EstadoMercado | None = None  # IBOV com a superfície ajustada: o mercado com a superfície do dia

    @property
    def spot(self) -> float:
        return float(self.estado.ativo(self.ativo).spot)


def _prazo_padrao(estado: EstadoMercado, ativo: str) -> int:
    vencimentos = getattr(estado.ativo(ativo).vol, "vencimentos", ())
    return int(vencimentos[-1].dias_uteis) if vencimentos else DU_ANO


def _nota_prazo(estado: EstadoMercado, ativo: str) -> str:
    """O padrão muda com a liquidez do dia: um vencimento longo com menos pontos que o mínimo sai da regra da vol, e o
    padrão cai para o anterior. A nota diz qual é o padrão de hoje e quais vencimentos mais longos ficaram fora."""
    vol = estado.ativo(ativo).vol
    usados = getattr(vol, "vencimentos", ())
    if not usados:
        return ""
    ultimo = usados[-1]
    nota = (f"Padrão de hoje: {ultimo.dias_uteis} DU, o vencimento mais longo com pelo menos {vol.min_pontos} pontos "
            f"na superfície.")
    fora = [v for v in getattr(vol, "descartados", ()) if v.t > ultimo.t]
    if fora:
        nota += (" Mais longos, fora por falta de pontos: "
                 + ", ".join(f"{v.dias_uteis} DU ({v.pontos} ponto{'s' if v.pontos != 1 else ''})" for v in fora)
                 + ".")
    return nota


def _avisos_da_rodada(rodada) -> list[str]:
    avisos = []
    if rodada.ignoradas:
        avisos.append("Evidências mais novas puladas (não aprovadas): " + "; ".join(rodada.ignoradas))
    if rodada.ressalvas:
        avisos.append(f"A rodada herda {len(rodada.ressalvas)} ressalva(s) da validação (WARN).")
    return avisos


def carregar_ibov(pasta) -> MercadoCOE:
    """O mercado do IBOV com a superfície ajustada; sem ajuste possível, a superfície do dia, com aviso."""
    rodada = ultima_rodada_aprovada(pasta)
    dia = estado_ibov(rodada)
    avisos = _avisos_da_rodada(rodada)
    proveniencia = {**rodada.proveniencia(), "superficie": "dia"}
    estado, estado_dia = dia, None
    try:
        forma, info = forma_recente(pasta, ate=rodada.data_mercado)
        estado, estado_dia = estado_ibov(rodada, forma_sorriso=forma), dia
        proveniencia.update({k: v for k, v in info.items() if k != "forma_pulados"})
    except ValueError as exc:
        avisos.append(f"Superfície ajustada indisponível ({exc}); o preço usa a superfície do dia.")
    # O prazo padrão é o da superfície do dia (o vencimento mais longo com pelo menos 3 pontos).
    return MercadoCOE("ibov", "IBOV", None, estado, proveniencia, tuple(avisos), _prazo_padrao(dia, "IBOV"),
                      _nota_prazo(dia, "IBOV"), estado_dia)


def carregar_spx(pasta, ler_dados: Callable[[str], bytes]) -> MercadoCOE:
    rodada = ultima_rodada_aprovada(pasta, "spx_superficie")
    quanto = insumos_quanto(pasta, rodada.data_mercado)
    data_b3, sprd = sprd_mais_recente(ler_dados, rodada.data_mercado)
    curva = curva_di_longa(sprd, data_b3)
    estado = estado_spx_brl(rodada, quanto, curva, data_b3=data_b3)
    avisos = _avisos_da_rodada(rodada)
    if data_b3 != rodada.data_mercado:
        avisos.append(f"O SPX é de {rodada.data_mercado}; a curva DI e o prazo em DU são de {data_b3} (SPRD mais "
                      f"recente até a data do SPX).")
    proveniencia = {**rodada.proveniencia(), **quanto.proveniencia(), "sprd_file": sprd.name,
                    "sprd_date": data_b3.isoformat(), "curva_di_ultimo_du": int(max(curva.vertices))}
    return MercadoCOE("spx", ATIVO_SPX, PAR_QUANTO, estado, proveniencia, tuple(avisos),
                      _prazo_padrao(estado, ATIVO_SPX), _nota_prazo(estado, ATIVO_SPX))


# ------------------------------------------------------------------------------------- conta

def termsheet(m: MercadoCOE, *, nominal: float, prazo_du: int, protecao: float, participacao: float,
              cap: float | None, strike: float, direcao: str) -> Participacao:
    """Percentuais em fração (100% = 1,0). Nível inicial = spot da rodada."""
    return Participacao(ativo=m.ativo, nivel_inicial=m.spot, vencimento=prazo_du / DU_ANO, nominal=nominal,
                        protecao=protecao, participacao=participacao, cap=cap, strike=strike, direcao=direcao,
                        quanto=m.quanto, nome="app")


def calcular(m: MercadoCOE, ts: Participacao, *, spread_bp: float, preco_emissao: float, distribuicao: float,
             operacional: float, reservas: float, parametro: str | None, margem_alvo: float | None) -> Estruturacao:
    """``estruturar`` do notebook 12, com custos, reservas e margem alvo por ano de prazo (frações ao ano)."""
    return estruturar(ts, m.estado.com_spread(spread_bp), preco_emissao=preco_emissao,
                      custo_distribuicao=distribuicao, custo_operacional=operacional, reservas=reservas,
                      parametro=parametro, margem_alvo=margem_alvo if parametro else None, por_ano=True,
                      avisos=m.avisos)


def curva_payoff(ts: Participacao, pontos: int = 241) -> tuple[np.ndarray, np.ndarray]:
    """Pagamento no vencimento (fração do nominal) contra o nível final do subjacente (fração do inicial)."""
    topo = max(1.6, 1.15 * (1.0 + ts.cap) if ts.cap is not None and ts.direcao == "alta" else 1.6, 1.3 * ts.strike)
    x = np.linspace(0.4, topo, pontos)
    return x, COE(ts).payoff({ts.ativo: x * ts.nivel_inicial}) / ts.nominal


# ------------------------------------------------------------------------------------- tela

def _do_motor(texto: str) -> str:
    """Texto do motor (padrão brasileiro) para as funções que o ``formato_br`` converte (ver o docstring)."""
    from streamlit.delta_generator import DeltaGenerator

    return formato_br.br_texto(texto) if getattr(DeltaGenerator, "_formato_br", False) else texto


def md(texto: str) -> str:
    """"$" escapado: dois "$" na mesma linha viram fórmula LaTeX no Streamlit."""
    return texto.replace("$", "\\$")


def _cascata(d) -> go.Figure:
    """O orçamento além do título: o preço de emissão menos o título, repartido em opções, custos, reservas e margem.

    O título leva 80% a 97% do nominal; na escala dele, o resto (o que o estruturador decide) ficava ilegível. O
    título está no cartão ao lado, no eixo e na tabela. Barras deitadas: os rótulos cabem em qualquer largura.
    """
    n = d.nominal
    rotulos = ["Emissão menos título", "Opções", "Distribuição", "Operacional", "Reservas", "Margem"]
    valores = [100 * (d.preco_emissao - d.titulo) / n, -100 * d.opcoes / n, -100 * d.custo_distribuicao / n,
               -100 * d.custo_operacional / n, -100 * d.reservas / n, 100 * d.margem / n]
    fim = np.cumsum(valores[:-1]).tolist() + [valores[-1]]  # onde cada barra termina; a margem sai do zero
    inicio = [0.0] + fim[:-2] + [0.0]
    baixo, alto = min(0.0, *fim), max(0.0, *fim)
    folga = 0.3 * (alto - baixo or 1.0)  # espaço para os valores à direita das barras
    fig = go.Figure(go.Waterfall(
        orientation="h", y=rotulos, x=valores, measure=["absolute"] + ["relative"] * 4 + ["total"],
        textposition="none", connector=dict(line=dict(color=multiativos.MUTED, width=1)),
        increasing=dict(marker=dict(color=multiativos.WARM[1])),
        decreasing=dict(marker=dict(color=multiativos.WARM[3])),
        totals=dict(marker=dict(color=multiativos.WARM[0])),
        hovertemplate="%{y}<br>%{x:.2f}% do nominal<extra></extra>"))
    multiativos.style(fig, "Orçamento além do título (% do nominal)", height=420)
    # O valor sempre à direita da barra: nas barras que descem, "outside" o punha à esquerda, em cima do rótulo.
    for rotulo, v, a, b in zip(rotulos, valores, inicio, fim):
        fig.add_annotation(x=max(a, b), y=rotulo, text=f"{v:.2f}%", showarrow=False, xanchor="left", xshift=4,
                           font=dict(color="white", size=12))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(range=[baixo - (0.05 * folga if baixo < 0 else 0.0), alto + folga],
                     title_text=formato_br.br_texto(f"% do nominal (título: {100 * d.titulo / n:.2f}%)"))
    return fig


def _payoff(ts: Participacao) -> go.Figure:
    x, y = curva_payoff(ts)
    fig = go.Figure(go.Scatter(x=100 * x, y=100 * y, mode="lines", line=multiativos._line(1, 2.5),
                               name="COE", hovertemplate="final %{x:.1f}% do inicial<br>paga %{y:.2f}%<extra></extra>"))
    fig.add_hline(y=100 * ts.protecao, line=dict(color=multiativos.MUTED, dash="dot", width=1))
    fig.add_vline(x=100 * ts.strike, line=dict(color=multiativos.MUTED, dash="dot", width=1))
    multiativos.style(fig, "Pagamento no vencimento (% do nominal)", height=420)
    fig.update_xaxes(title_text=f"{ts.ativo} no vencimento (% do nível inicial)")
    fig.update_yaxes(title_text="% do nominal")
    fig.update_layout(showlegend=False)
    return fig


def _formatada(df: pd.DataFrame, formatos: dict):
    """Styler no padrão brasileiro com o formato de cada coluna (o ``formato_br`` respeita um Styler pronto)."""
    return df.style.format(formatos, decimal=",", thousands=".", na_rep="—")


def _tabela_cascata(est: Estruturacao):
    linhas = {"Rubrica": [r for r, _, _ in est.decomposicao.linhas()],
              "Digitado (R$)": [v for _, v, _ in est.decomposicao.linhas()],
              "Digitado (%)": [100 * f for _, _, f in est.decomposicao.linhas()]}
    if est.solucao is not None:
        linhas["Resolvido (R$)"] = [v for _, v, _ in est.solucao.decomposicao.linhas()]
        linhas["Resolvido (%)"] = [100 * f for _, _, f in est.solucao.decomposicao.linhas()]
    df = pd.DataFrame(linhas)
    return _formatada(df, {c: "{:,.2f}" if "R$" in c else "{:.2f}" for c in df.columns if c != "Rubrica"})


def _tabela_gregas(est: Estruturacao) -> pd.DataFrame:
    """Gregas por perna em texto: R$ com 2 casas; a gama (R$ por ponto²) em notação científica."""
    dados = {perna: g.como_dict() for perna, g in est.gregas.items()}
    linhas = list(dict.fromkeys(k for g in dados.values() for k in g))  # na ordem em que aparecem

    def texto(chave, valor):
        if valor is None or (isinstance(valor, float) and np.isnan(valor)):
            return "—"
        return formato_br.br_texto(f"{valor:.3e}" if chave.startswith("gamma") else f"{valor:,.2f}")

    return pd.DataFrame({perna: [texto(k, g.get(k)) for k in linhas] for perna, g in dados.items()}, index=linhas)


def _proveniencia(m: MercadoCOE) -> str:
    p = m.proveniencia
    texto = (f"Rodada aprovada: {p['validation_file']} | mercado {p['market_date']} | {p['validation_decision']} "
             f"({p['validation_warn_count']} WARN) | SHA-256 {p['results_sha256'][:12]}")
    if m.quanto:
        texto += (f" | Quanto: {p['quanto_file']} (câmbio {p['cambio']:.4f}, vol {p['vol_cambio']:.2%}, correlação "
                  f"{p['correlacao']:+.3f}) | curva DI: {p['sprd_file']}, até {p['curva_di_ultimo_du']} DU")
    if p.get("superficie") == "ajustada":
        n = p["forma_pregoes"]
        texto += (f" | Superfície ajustada: forma do sorriso de {n} {'pregão' if n == 1 else 'pregões'} "
                  f"({p['forma_de']} a {p['forma_ate']}; b {p['forma_b']:+.4f}, c {p['forma_c']:+.4f})")
    return texto


def _comparacao_dia(m: MercadoCOE, est: Estruturacao) -> str:
    """A margem e as opções do mesmo termsheet com a superfície do dia (só no IBOV com a superfície ajustada)."""
    if m.estado_dia is None:
        return ""
    final = est.decomposicao_final
    dia = decompor_em(est, m.estado_dia.com_spread(final.spread_emissor_bp))
    n = final.nominal
    return (f"Com a superfície do dia, o mesmo termsheet: opções {dia.opcoes / n:.2%} e margem {dia.margem / n:.2%} "
            f"do nominal (diferença na margem: {(final.margem - dia.margem) / n:+.2%}).")


def render(carregar: Callable[[str], MercadoCOE]):
    """Desenha a página. ``carregar(chave)`` devolve o ``MercadoCOE`` do ativo ou levanta com o motivo."""
    st.header("Estruturação de COE")
    st.markdown("Monte o COE (título com proteção + opções), veja a decomposição do preço de emissão e resolva um "
                "parâmetro para a margem alvo, sobre o mercado da última rodada aprovada. Custos e margem são "
                "cobrados por ano de prazo.")
    chave = st.radio("Ativo", list(ATIVOS), format_func=ATIVOS.get, horizontal=True, key="coe_ativo")
    try:
        m = carregar(chave)
    except Exception as exc:
        st.error(f"Mercado do {ATIVOS[chave]} indisponível: {exc}")
        return
    st.caption(md(_proveniencia(m)))

    col_esq, col_dir = st.columns([1, 2])
    with col_esq, st.form("coe_form"):
        st.subheader("Termsheet")
        nominal = st.number_input("Nominal (R$)", min_value=1_000.0, value=1_000_000.0, step=100_000.0,
                                  key="coe_nominal")
        prazo = st.number_input("Prazo (dias úteis)", min_value=1, max_value=2_520, value=m.prazo_padrao, step=1,
                                key=f"coe_prazo_{chave}",
                                help=f"Padrão: o vencimento mais longo da regra da vol ({m.prazo_padrao} DU).")
        if m.nota_prazo:
            st.caption(m.nota_prazo)
        direcao = st.radio("Direção", ["alta", "baixa"], horizontal=True, key="coe_direcao")
        protecao = st.number_input("Proteção (% do nominal)", 0.0, 150.0, 100.0, 0.5, key="coe_protecao")
        participacao = st.number_input("Participação (%)", 0.0, 1_000.0, 100.0, 5.0, key="coe_participacao")
        strike = st.number_input("Strike (% do nível inicial)", 1.0, 300.0, 100.0, 1.0, key="coe_strike")
        sem_cap = st.checkbox("Sem cap", value=False, key="coe_sem_cap")
        cap = st.number_input("Cap (% de alta ou queda que conta)", 0.1, 1_000.0, 20.0, 1.0, key="coe_cap")
        st.subheader("Custos e margem (% ao ano de prazo)")
        distribuicao = st.number_input("Distribuição", 0.0, 20.0, PADROES["distribuicao"], 0.05, key="coe_dist")
        operacional = st.number_input("Operacional", 0.0, 20.0, PADROES["operacional"], 0.05, key="coe_oper")
        reservas = st.number_input("Reservas", 0.0, 20.0, PADROES["reservas"], 0.05, key="coe_res")
        spread = st.number_input("Spread do emissor sobre o DI (bp)", -500.0, 2_000.0, PADROES["spread"], 5.0,
                                 key="coe_spread")
        preco = st.number_input("Preço de emissão (% do nominal)", 50.0, 150.0, 100.0, 0.5, key="coe_preco")
        st.subheader("Solver")
        parametro = st.selectbox("Parâmetro a resolver", list(PARAMETROS), index=1, format_func=PARAMETROS.get,
                                 key="coe_parametro")
        margem = st.number_input("Margem alvo (% ao ano de prazo)", -20.0, 50.0, PADROES["margem"], 0.05,
                                 key="coe_margem")
        enviado = st.form_submit_button("Estruturar COE")

    resultado = f"coe_resultado_{chave}_{m.proveniencia['results_file']}"
    if enviado or resultado not in st.session_state:
        try:
            ts = termsheet(m, nominal=nominal, prazo_du=int(prazo), protecao=protecao / 100,
                           participacao=participacao / 100, cap=None if sem_cap else cap / 100, strike=strike / 100,
                           direcao=direcao)
            est = calcular(m, ts, spread_bp=spread, preco_emissao=preco / 100, distribuicao=distribuicao / 100,
                           operacional=operacional / 100, reservas=reservas / 100,
                           parametro=None if parametro == "nenhum" else parametro, margem_alvo=margem / 100)
            st.session_state[resultado] = ("ok", est)
        except Exception as exc:
            st.session_state[resultado] = ("erro", str(exc))

    with col_dir:
        situacao, valor = st.session_state[resultado]
        if situacao == "erro":
            st.error(_do_motor(f"Não foi possível estruturar: {valor}"))
            return
        _resultado(m, valor)


def _resultado(m: MercadoCOE, est: Estruturacao):
    d, ts = est.decomposicao_final, est.termsheet_final
    n = d.nominal
    c = st.columns(4)
    c[0].metric("Margem", f"{d.margem / n:.2%}", f"{d.margem_ao_ano:.2%} ao ano", delta_color="off")
    c[1].metric("Título (proteção)", f"{d.titulo / n:.2%}")
    c[2].metric("Opções", f"{d.opcoes / n:.2%}")
    custos = est.custos
    c[3].metric("Custos e reservas", f"{(d.custos + d.reservas) / n:.2%}",
                f"{(custos['custo_distribuicao_ao_ano'] + custos['custo_operacional_ao_ano'] + custos['reservas_ao_ano']):.2%} ao ano",
                delta_color="off")
    comparacao = _comparacao_dia(m, est)
    if comparacao:
        st.caption(comparacao)
    s = est.solucao
    if s is not None and s.viavel:
        st.success(_do_motor(f"Solver: {s.mensagem} Termsheet resolvido: {ts.descricao()}."))
    elif s is not None:
        st.warning(_do_motor(f"Solver ({s.situacao}): {s.mensagem}"))
    else:
        st.info(_do_motor(f"Termsheet: {ts.descricao()}."))

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(_cascata(d), use_container_width=True, theme=None, config=multiativos.PLOT_CONFIG)
    with g2:
        st.plotly_chart(_payoff(ts), use_container_width=True, theme=None, config=multiativos.PLOT_CONFIG)
    st.dataframe(_tabela_cascata(est), use_container_width=True, hide_index=True)

    with st.expander("Mercado e volatilidade", expanded=False):
        cdi = "—" if est.percentual_cdi is None else f"{est.percentual_cdi:.1f}% do CDI"
        st.markdown(md(f"Spot {est.spot:,.2f} | DI pré no prazo {est.taxa_pre:.4%} a.a. | taxa do emissor "
                       f"{d.taxa_emissor:.4%} a.a. ({cdi}) | prazo {ts.dias_uteis} DU = {ts.vencimento:.4f} ano"))
        vols = pd.DataFrame([{"Nível": v.rotulo, "% do S0": 100 * v.fracao, "Vol cotada (%)": 100 * v.vol,
                              "Vol do pricer (%)": 100 * v.vol_pricer, "T da superfície": v.t_superficie,
                              "Regra": v.regra} for v in est.vols])
        st.dataframe(_formatada(vols, {"% do S0": "{:.1f}", "Vol cotada (%)": "{:.2f}", "Vol do pricer (%)": "{:.2f}",
                                       "T da superfície": "{:.4f}"}), use_container_width=True, hide_index=True)
        if est.quanto:
            q = est.quanto
            st.markdown(md(f"Quanto {q['par']}: câmbio {q['cambio']:.4f} | vol do câmbio {q['vol_cambio']:.2%} | "
                           f"correlação {q['correlacao']:+.3f} | ajuste do drift {q['ajuste_drift']:+.2%} a.a. | "
                           f"forward {q['forward']:,.2f} | r {q['moeda_ativo']} {q['taxa_ativo']:.3%} | "
                           f"dividendos {q['dividendos']:.3%} (ACT/365, T {q['t']:.4f})"))
    with st.expander("Gregas iniciais (sinal do investidor; o emissor está vendido)", expanded=False):
        st.dataframe(_tabela_gregas(est), use_container_width=True)
        st.caption(md("Delta em R$ por ponto do ativo; vega em R$ por ponto de vol; DV01 e CS01 em R$ por +1 bp; theta "
                      "em R$ por dia útil. No Quanto: delta do câmbio em R$ por +1 R$/US$, vega do câmbio por ponto "
                      "de vol e correlação por +0,01."))
        if est.vega_vencimentos:
            vegas = pd.DataFrame([{"DU": v["du"], "Vencimento": v.get("vencimento") or "—", "Vega (R$)": v["vega"]}
                                  for v in est.vega_vencimentos])
            st.markdown("**Vega por vencimento** (+1 ponto de vol só naquele vencimento da superfície)")
            st.dataframe(_formatada(vegas, {"Vega (R$)": "{:,.2f}"}), use_container_width=True, hide_index=True)
            paralela = est.gregas["COE"].vega.get(est.termsheet_final.ativo, 0.0)
            st.caption(md(f"Soma {sum(v['vega'] for v in est.vega_vencimentos):,.2f} | vega paralela {paralela:,.2f}. "
                          "Só os vencimentos que a regra da vol usa no prazo do COE têm vega."))
    with st.expander(f"Cobertura da superfície ({len(est.cobertura)} vencimentos)", expanded=False):
        if est.cobertura:
            cobertura = pd.DataFrame(est.cobertura)
            if "vencimento" in cobertura:  # a data logo depois do DU: dois vencimentos podem ter o mesmo DU
                cobertura.insert(1, "vencimento", cobertura.pop("vencimento"))
            st.dataframe(cobertura, use_container_width=True, hide_index=True)
        prazo = "nenhum" if est.prazo_cobertura is None else f"{est.prazo_cobertura} DU"
        st.caption(f"Vencimento mais longo que cobre o strike e o cap: {prazo}")
    with st.expander(f"Avisos ({len(est.avisos)})", expanded=bool(est.avisos)):
        for aviso in est.avisos or ("(nenhum)",):
            st.markdown(md(_do_motor(f"- {aviso}")))

    prov = m.proveniencia
    b1, b2 = st.columns(2)
    b1.download_button("Relatório (texto)", est.texto(proveniencia=prov), f"COE_estruturacao_{m.chave}.txt",
                       "text/plain", key="coe_baixar_texto")
    b2.download_button("Estruturação (JSON)",
                       json.dumps({"ativo": m.chave, **prov, "estruturacao": est.como_dict()}, ensure_ascii=False,
                                  indent=2, allow_nan=False),
                       f"COE_estruturacao_{m.chave}.json", "application/json", key="coe_baixar_json")
