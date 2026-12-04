# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 12 — Estruturação de COE (visão do estruturador)
# MAGIC
# MAGIC Monta um COE com o termsheet dos widgets, sobre o mercado da última rodada aprovada do ativo (IBOV ou S&P 500
# MAGIC em reais), e reporta:
# MAGIC
# MAGIC - a **decomposição do preço de emissão**: título + opções + custos + reservas + margem, em R$ e em % do nominal;
# MAGIC - o **parâmetro resolvido** para a margem alvo (participação, proteção, cap ou strike), quando pedido, ou o
# MAGIC   aviso de margem inviável;
# MAGIC - as **gregas iniciais** do COE (sinal do investidor; o emissor está vendido), por perna, e o DV01 por vértice
# MAGIC   da curva DI.
# MAGIC
# MAGIC **Mercado.** A evidência `VALIDATION_superficieVol_*.json` aprovada mais recente (notebook 02) e o RESULTS dela
# MAGIC (notebook 01), com a conferência do SHA-256, como no notebook 03. A curva DI pré, o q(T) e a superfície de vol
# MAGIC são os do RESULTS. A conferência com o 01 mostra r, q e vol no contrato de referência do pricer.
# MAGIC
# MAGIC **Regra da vol (A6).** Por vencimento: linear em ln(K/F) entre os strikes com dados e plana além deles;
# MAGIC entre vencimentos, linear na variância total. Vencimentos com menos de 3 pontos ficam fora. A vol é lida no
# MAGIC T ACT/365 da superfície (o prazo em DU vira data pelo calendário da B3) e entra no pricer com a mesma
# MAGIC variância total. A seção 1 mostra a cobertura de cada vencimento e o prazo pela regra da cobertura.
# MAGIC
# MAGIC **Limpeza dos pontos (A6, 29/11).** Antes da regra, em cada vencimento: só opções fora do dinheiro (puts com
# MAGIC K < F, calls com K ≥ F) e sai o menor conjunto de pontos para a call não subir com o strike (arbitragem
# MAGIC estática). A perda de convexidade só é reportada. A tabela de cobertura mostra o que saiu.
# MAGIC
# MAGIC **Superfície ajustada do IBOV (B4, 02/12/2026; widget `superficie`, padrão `ajustada`).** No prazo dos COEs, a
# MAGIC superfície do dia tem um vencimento só, com 3 a 6 pontos de último negócio, e o cap costuma ficar além do último
# MAGIC strike: a vol dos strikes do produto pulava e voltava no dia seguinte. A ajustada usa os pontos de todos os
# MAGIC vencimentos do dia: vol = a(vencimento) + b·x + c·x², x = ln(K/F)/√T, com a forma (b, c) pela mediana dos
# MAGIC últimos 20 pregões aprovados (`forma_recente`) e o nível de cada vencimento com pelo menos 3 pontos no dia. No
# MAGIC histórico até 01/12/2026, ela cortou o resíduo da explicação do P&L de 49,5% para 12,3% e a oscilação diária
# MAGIC do valor do COE de 2.786 para 936 R$ por milhão. A conferência com o 01 usa a superfície do dia, e a seção 3
# MAGIC mostra a decomposição do mesmo termsheet nas duas superfícies.
# MAGIC
# MAGIC **S&P 500 em reais (`ativo = spx`, A6, segundo caso).** O COE paga em reais o retorno do SPX, sem câmbio (Quanto):
# MAGIC - SPX: a evidência `VALIDATION_spx_superficie_*.json` aprovada mais recente (notebook 11) e o RESULTS dela
# MAGIC   (notebook 07), com o SHA-256 conferido: spot, forward e r de cada vencimento e os pontos da superfície;
# MAGIC - câmbio, vol do câmbio e correlação: o `RESULTS_quanto_*.csv` do notebook 09 da mesma data;
# MAGIC - juros em reais: a curva DI1 inteira do SPRD da B3 (notebook 00), lida da pasta `data` do Git folder de
# MAGIC   produção (só leitura). A curva do RESULTS do 01 para em um ano; esta vai até o último DI1, com o calendário
# MAGIC   da B3 estendido. Quando há rodada aprovada do IBOV da mesma data, a conferência compara as duas nos vértices
# MAGIC   de até um ano.
# MAGIC
# MAGIC O prazo do COE é em DU/252 (título na curva DI); o SPX entra com a mesma variância total e o mesmo forward no
# MAGIC T ACT/365 dele, contado da data do SPX.
# MAGIC
# MAGIC **Widgets em %** (100 = 100%). O spread do emissor sobre o DI é digitado (decisão 2 da seção 8 do plano).
# MAGIC
# MAGIC **Custos, reservas e margem alvo por ano de prazo** (decisão 3 da seção 8, 30/11/2026). Cada rubrica, paga na
# MAGIC emissão, vale a taxa ao ano × o prazo em anos (DU/252): 1,5% a.a. num COE de 3 anos são 4,5% do nominal. Os
# MAGIC padrões (distribuição 1,5%, operacional 0,25%, reservas 0,25% e margem 1,5%, todos ao ano: 3,5% a.a.) ficam
# MAGIC dentro dos 3,2% a 3,9% a.a. que os COEs públicos de S&P 500 em reais deixam para custos e margem (DIEs, A6).
# MAGIC
# MAGIC Grava `COE_estruturacao_<carimbo>.json` na pasta de resultados (gravação atômica) e imprime o relatório para
# MAGIC enviar.

# COMMAND ----------

# MAGIC %pip install "exchange-calendars==4.13.2" "lxml>=6.0" scipy numpy pandas

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Termsheet, custos e solver (widgets)
dbutils.widgets.dropdown("ativo", "ibov", ["ibov", "spx"], "Ativo (ibov; spx = S&P 500 em reais, Quanto)")
dbutils.widgets.dropdown("superficie", "ajustada", ["ajustada", "dia"],
                         "ibov: superfície da vol (ajustada = forma de 20 pregões; dia = pontos do 01)")
dbutils.widgets.text("validacao", "", "Validação VALIDATION_*.json do ativo (vazio = a mais recente aprovada)")
dbutils.widgets.text("quanto", "", "spx: RESULTS_quanto_*.csv (vazio = o mais recente da data do SPX)")
dbutils.widgets.text("pasta_dados", "", "spx: pasta data com o SPRD (vazio = a do Git folder de produção)")
dbutils.widgets.text("nominal", "1000000", "Nominal (R$)")
dbutils.widgets.text("nivel_inicial", "", "Nível inicial S0 (vazio = spot da rodada)")
dbutils.widgets.text("prazo_du", "252", "Prazo (DU)")
dbutils.widgets.text("data_vencimento", "", "Vencimento AAAA-MM-DD (vazio = usa o prazo em DU)")
dbutils.widgets.dropdown("direcao", "alta", ["alta", "baixa"], "Direção")
dbutils.widgets.text("protecao", "100", "Proteção (%)")
dbutils.widgets.text("participacao", "100", "Participação (%)")
dbutils.widgets.text("cap", "20", "Cap (%; vazio = sem cap)")
dbutils.widgets.text("strike", "100", "Strike (% de S0)")
dbutils.widgets.text("spread_bp", "100", "Spread do emissor sobre o DI (bp)")
dbutils.widgets.text("preco_emissao", "100", "Preço de emissão (%)")
dbutils.widgets.text("custo_distribuicao_aa", "1.5", "Custo de distribuição (% ao ano de prazo)")
dbutils.widgets.text("custo_operacional_aa", "0.25", "Custo operacional (% ao ano de prazo)")
dbutils.widgets.text("reservas_aa", "0.25", "Reservas (% ao ano de prazo)")
dbutils.widgets.dropdown("resolver", "nenhum", ["nenhum", "participacao", "protecao", "cap", "strike"],
                         "Parâmetro a resolver")
dbutils.widgets.text("margem_alvo_aa", "1.5", "Margem alvo (% ao ano de prazo)")
dbutils.widgets.dropdown("gravar", "sim", ["sim", "não"], "Gravar o JSON da estruturação")

# COMMAND ----------

# DBTITLE 1,Código do projeto e leitura dos widgets
import importlib
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
if not notebook_path.startswith("/Workspace"):
    notebook_path = "/Workspace" + notebook_path
project_dir = os.path.dirname(os.path.dirname(os.path.dirname(notebook_path)))
SRC = os.path.join(project_dir, "src")
# Remove qualquer ibov_barrier carregado de outro Git folder antes de apontar para o deste.
for name in [m for m in sys.modules if m == "ibov_barrier" or m.startswith("ibov_barrier.")]:
    del sys.modules[name]
while SRC in sys.path:
    sys.path.remove(SRC)
sys.path.insert(0, SRC)
importlib.invalidate_caches()

from ibov_barrier.b3_arquivos import gravar_atomico
from ibov_barrier.coe import Participacao, decompor_em, estruturar
from ibov_barrier.market_date import expected_market_date
from ibov_barrier.produtos import (ATIVO_SPX, PAR_QUANTO, conferir_curva_di, conferir_referencia, curva_di_longa,
                                   dias_uteis_b3, estado_ibov, estado_spx_brl, forma_recente, insumos_quanto,
                                   prazo_por_cobertura, sprd_mais_recente, ultima_rodada_aprovada)

user_home = "/".join(notebook_path.split("/")[:4])          # /Workspace/Users/<usuário>
results_root = Path(user_home) / "ibov-barrier-results"
ATIVO = dbutils.widgets.get("ativo")
SUPERFICIE = dbutils.widgets.get("superficie")
PASTA_DADOS = Path(dbutils.widgets.get("pasta_dados").strip()
                   or f"{user_home}/LuizRocha_Databricks_OptionsPrice/ibov-barrier-option-mvp/data")


def numero(nome: str) -> float | None:
    """Valor do widget: aceita "0,5" e "1.000.000"; vazio = None."""
    texto = dbutils.widgets.get(nome).strip().replace(" ", "").replace("_", "")
    if not texto:
        return None
    if "," in texto:
        texto = texto.replace(".", "").replace(",", ".")
    elif texto.count(".") > 1:
        texto = texto.replace(".", "")
    try:
        return float(texto)
    except ValueError:
        raise ValueError(f"widget {nome!r}: {dbutils.widgets.get(nome)!r} não é um número") from None


def obrigatorio(nome: str) -> float:
    valor = numero(nome)
    if valor is None:
        raise ValueError(f"widget {nome!r} vazio")
    return valor


def percentual(nome: str) -> float | None:
    valor = numero(nome)
    return None if valor is None else valor / 100.0


PARAMETRO = dbutils.widgets.get("resolver")
PARAMETRO = None if PARAMETRO == "nenhum" else PARAMETRO
# Custos, reservas e margem alvo por ano de prazo; o preço de emissão é na emissão.
MARGEM_ALVO = percentual("margem_alvo_aa") if PARAMETRO else None
if PARAMETRO and MARGEM_ALVO is None:
    raise ValueError("Informe a margem alvo para resolver o parâmetro.")
CUSTOS = dict(preco_emissao=obrigatorio("preco_emissao") / 100.0,
              custo_distribuicao=obrigatorio("custo_distribuicao_aa") / 100.0,
              custo_operacional=obrigatorio("custo_operacional_aa") / 100.0,
              reservas=obrigatorio("reservas_aa") / 100.0)
SPREAD_BP = obrigatorio("spread_bp")
print("Código de:", SRC, "| resultados em:", results_root, "| ativo:", ATIVO)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Rodada aprovada e mercado

# COMMAND ----------

validacao_widget = dbutils.widgets.get("validacao").strip() or None
avisos_rodada = []
estado_dia = None  # IBOV com a superfície ajustada: o mercado com a superfície do dia, para comparar
if ATIVO == "ibov":
    rodada = ultima_rodada_aprovada(results_root, arquivo_validacao=validacao_widget)
    estado = estado_ibov(rodada, spread_emissor_bp=SPREAD_BP)
    NOME_ATIVO, QUANTO, BOLSA, DATA_EMISSAO = "IBOV", None, "B3", rodada.data_mercado
    proveniencia = {**rodada.proveniencia(), "superficie": "dia"}
    CHAVE_CONFERENCIA = "conferencia_01"
    # A conferência com o 01 é sobre a superfície do dia (os pontos que o 01 gravou).
    conferencia = conferir_referencia(estado, rodada.metadata)
    if SUPERFICIE == "ajustada":
        try:
            forma, info_forma = forma_recente(results_root, ate=rodada.data_mercado)
            estado_dia, estado = estado, estado_ibov(rodada, spread_emissor_bp=SPREAD_BP, forma_sorriso=forma)
            proveniencia.update({k: v for k, v in info_forma.items() if k != "forma_pulados"})
            print(f"Superfície ajustada: forma b = {forma.b:+.4f}, c = {forma.c:+.4f}, mediana de "
                  f"{info_forma['forma_pregoes']} pregões ({info_forma['forma_de']} a {info_forma['forma_ate']})")
            for pulado in info_forma["forma_pulados"]:
                print("  pregão fora da forma:", pulado)
        except ValueError as exc:
            avisos_rodada.append(f"Superfície ajustada indisponível ({exc}); o preço usa a superfície do dia.")
    # 0,01 bp, 1 bp, 0,1 ponto de vol. A "regra do COE" não entra: a diferença dela para o 01 é de modelo.
    limites = {"r(T)": 1e-6, "q(T)": 1e-4, "vol no strike (regra do 01)": 1e-3}
    for linha in conferencia:
        limite = limites.get(linha["grandeza"])
        if limite is not None and linha["diferenca"] is not None and abs(linha["diferenca"]) > limite:
            avisos_rodada.append(f"Conferência com o 01: {linha['grandeza']} reconstruído difere do 01 em "
                                 f"{1e4 * linha['diferenca']:+.2f} bp no contrato de referência.")
else:
    rodada = ultima_rodada_aprovada(results_root, "spx_superficie", arquivo_validacao=validacao_widget)
    quanto = insumos_quanto(results_root, rodada.data_mercado,
                            arquivo=dbutils.widgets.get("quanto").strip() or None)
    data_b3, sprd = sprd_mais_recente(PASTA_DADOS, rodada.data_mercado)
    curva_brl = curva_di_longa(sprd, data_b3)
    estado = estado_spx_brl(rodada, quanto, curva_brl, data_b3=data_b3, spread_emissor_bp=SPREAD_BP)
    NOME_ATIVO, QUANTO, BOLSA, DATA_EMISSAO = ATIVO_SPX, PAR_QUANTO, "NYSE", data_b3
    proveniencia = {**rodada.proveniencia(), **quanto.proveniencia(), "sprd_file": sprd.name,
                    "sprd_date": data_b3.isoformat(), "curva_di_ultimo_du": int(max(curva_brl.vertices))}
    CHAVE_CONFERENCIA = "conferencia_curva_di"
    if data_b3 != rodada.data_mercado:
        avisos_rodada.append(f"O SPX é de {rodada.data_mercado}; a curva DI e o prazo em DU são de {data_b3} "
                             f"(SPRD mais recente até a data do SPX).")
    # A curva longa nos vértices da curva do 01 (mesmo SPRD): devem ser iguais.
    conferencia = []
    try:
        rodada_ibov = ultima_rodada_aprovada(results_root)
    except RuntimeError as exc:
        rodada_ibov = None
        avisos_rodada.append(f"Sem conferência da curva DI com o 01: {exc}")
    if rodada_ibov is not None and rodada_ibov.data_mercado != data_b3:
        avisos_rodada.append(f"Sem conferência da curva DI com o 01: a rodada aprovada do IBOV é de "
                             f"{rodada_ibov.data_mercado}, e o SPRD é de {data_b3}.")
    elif rodada_ibov is not None:
        c = conferir_curva_di(curva_brl, rodada_ibov.objetos)
        conferencia = [{"grandeza": "r contínua da curva DI longa menos a do 01", "rodada_ibov":
                        rodada_ibov.results_path.name, **c}]
        if abs(c["max_diferenca"]) > 1e-8:
            avisos_rodada.append(f"Conferência da curva DI: a curva longa difere da do 01 em "
                                 f"{1e4 * c['max_diferenca']:+.4f} bp no vértice de {c['du_max_diferenca']} DU.")
    print(f"Câmbio {quanto.cambio:.4f} | vol do câmbio {quanto.vol_cambio:.2%} | correlação SPX x câmbio "
          f"{quanto.correlacao:+.3f} (janela {quanto.janela}) | {quanto.arquivo.name}")
    print(f"SPRD: {sprd} | curva DI até {int(max(curva_brl.vertices))} DU")

superficie = estado.ativo(NOME_ATIVO).vol
d1 = expected_market_date(market=BOLSA)
if rodada.data_mercado < d1:
    avisos_rodada.append(f"A rodada aprovada é de {rodada.data_mercado}; o D-1 da {BOLSA} é {d1}: o mercado está "
                         f"defasado.")
if rodada.ignoradas:
    avisos_rodada.append("Evidências mais novas puladas (não aprovadas): " + "; ".join(rodada.ignoradas))
if rodada.ressalvas:
    avisos_rodada.append(f"A rodada herda {len(rodada.ressalvas)} ressalva(s) da validação (WARN).")

for chave, valor in proveniencia.items():
    print(f"{chave}: {valor}")
print(f"Spot: {estado.ativo(NOME_ATIVO).spot:,.2f} | vencimentos da regra da vol: "
      f"{superficie.vencimentos[0].dias_uteis} a {superficie.vencimentos[-1].dias_uteis} DU | curva DI até "
      f"{int(max(estado.curva('BRL').vertices))} DU")
display(pd.DataFrame(conferencia))
for aviso in avisos_rodada:
    print("AVISO:", aviso)

# Cobertura de cada vencimento: strikes com dados, em % do spot. A tabela do termsheet sai na seção 3.
display(pd.DataFrame(superficie.cobertura()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Termsheet

# COMMAND ----------

nivel_inicial = numero("nivel_inicial") or float(estado.ativo(NOME_ATIVO).spot)
campos = dict(ativo=NOME_ATIVO, nivel_inicial=nivel_inicial, nominal=obrigatorio("nominal"),
              protecao=obrigatorio("protecao") / 100.0, participacao=obrigatorio("participacao") / 100.0,
              cap=percentual("cap"), strike=obrigatorio("strike") / 100.0, direcao=dbutils.widgets.get("direcao"),
              quanto=QUANTO, nome="notebook 12")
vencimento_txt = dbutils.widgets.get("data_vencimento").strip()
if vencimento_txt and ATIVO == "ibov":
    # Prazo em DU da B3 entre a data de mercado da rodada e o vencimento.
    termsheet = Participacao.por_datas(data_emissao=DATA_EMISSAO,
                                       data_vencimento=date.fromisoformat(vencimento_txt), **campos)
elif vencimento_txt:
    # S&P 500: DU da B3 no calendário estendido (o COE passa de um ano).
    vencimento_data = date.fromisoformat(vencimento_txt)
    termsheet = Participacao(vencimento=dias_uteis_b3(DATA_EMISSAO, vencimento_data) / 252.0,
                             data_emissao=DATA_EMISSAO, data_vencimento=vencimento_data, **campos)
else:
    termsheet = Participacao(vencimento=obrigatorio("prazo_du") / 252.0, **campos)
print(termsheet.descricao())
print(f"Nominal R$ {termsheet.nominal:,.2f} | S0 {termsheet.nivel_inicial:,.2f} | {termsheet.dias_uteis} DU | T da "
      f"superfície {superficie.tempo_superficie(termsheet.vencimento):.4f} (ACT/365)")
niveis_termsheet = [n for n in (termsheet.nivel_strike, termsheet.nivel_cap) if n is not None]
print("Vencimento mais longo que cobre strike e cap:", prazo_por_cobertura(superficie, niveis_termsheet), "DU")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Decomposição, solver e gregas iniciais

# COMMAND ----------

est = estruturar(termsheet, estado, parametro=PARAMETRO, margem_alvo=MARGEM_ALVO, por_ano=True, avisos=avisos_rodada,
                 **CUSTOS)
c = est.custos
print(f"Prazo {c['prazo_anos']:.4f} ano(s) DU/252 | na emissão: distribuição {c['custo_distribuicao']:.4%}, operacional "
      f"{c['custo_operacional']:.4%}, reservas {c['reservas']:.4%}"
      + ("" if c["margem_alvo"] is None else f", margem alvo {c['margem_alvo']:.4%}"))


def cascata(d):
    return pd.DataFrame([(rotulo, reais, 100.0 * fracao) for rotulo, reais, fracao in d.linhas()],
                        columns=["Rubrica", "R$", "% do nominal"])


display(pd.DataFrame(est.cobertura))
display(cascata(est.decomposicao))
if est.solucao is not None:
    print(f"Solver ({est.solucao.situacao}): {est.solucao.mensagem}")
    display(cascata(est.solucao.decomposicao))
comparacao_dia = None
if estado_dia is not None:
    # O termsheet final na superfície do dia, com os mesmos custos: quanto a superfície ajustada muda o preço.
    final, dia = est.decomposicao_final, decompor_em(est, estado_dia)
    comparacao_dia = {"superficie_dia": dia.como_dict(), "diferenca_opcoes": final.opcoes - dia.opcoes,
                      "diferenca_margem": final.margem - dia.margem}
    print(f"Superfície do dia, mesmo termsheet: opções {dia.opcoes / dia.nominal:.4%} e margem "
          f"{dia.margem / dia.nominal:.4%} do nominal (ajustada: {final.opcoes / final.nominal:.4%} e "
          f"{final.margem / final.nominal:.4%}; diferença na margem {comparacao_dia['diferenca_margem']:+,.2f} R$)")
    display(pd.DataFrame({"Rubrica": [r for r, _, _ in final.linhas()],
                          "Ajustada (% do nominal)": [100 * f for _, _, f in final.linhas()],
                          "Do dia (% do nominal)": [100 * f for _, _, f in dia.linhas()]}))
display(pd.DataFrame({perna: g.como_dict() for perna, g in est.gregas.items()}))
display(pd.DataFrame({"DU": [int(du) for du in est.dv01_vertices], "DV01 (R$ por +1 bp)": list(est.dv01_vertices.values())}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Gravação

# COMMAND ----------

agora = datetime.now(ZoneInfo("America/Sao_Paulo"))
if dbutils.widgets.get("gravar") == "sim":
    destino = results_root / f"COE_estruturacao_{agora:%Y%m%d_%H%M%S}.json"
    payload = {"schema_version": 6, "timestamp": agora.isoformat(), "notebook": "12_coe_estruturacao",
               "ativo": ATIVO, **proveniencia, CHAVE_CONFERENCIA: conferencia, "estruturacao": est.como_dict(),
               "comparacao_superficie_do_dia": comparacao_dia}
    gravar_atomico(destino, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))
    print("Gravado:", destino.name)
else:
    print("Gravação desligada no widget.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Relatório para enviar

# COMMAND ----------

print(est.texto(proveniencia=proveniencia, agora=agora))
