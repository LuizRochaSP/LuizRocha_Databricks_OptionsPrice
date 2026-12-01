# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# dependencies = [
#   "exchange-calendars==4.13.2",
#   "lxml>=6.0",
# ]
# ///
# MAGIC %md
# MAGIC # 03 — Análise de risco da opção com barreira
# MAGIC
# MAGIC Consome exclusivamente um resultado aprovado pela validação e calcula gregas,
# MAGIC DV01, convexidade de taxa, VaR e Expected Shortfall.
# MAGIC
# MAGIC Parâmetro `ativo`: `ibov` (padrão; RESULTS do 01 aprovado pelo 02) ou `spx` (RESULTS do 07 aprovado
# MAGIC pelo 11, data de mercado no calendário da NYSE). O cálculo é o mesmo para os dois.
# MAGIC
# MAGIC Parâmetro `metodo_var`: `delta_gamma` (padrão, o VaR de sempre) ou `reprecificacao` (B1 do plano de COE).
# MAGIC Os dois são calculados nos mesmos cenários e gravados lado a lado em `var_comparacao`; o parâmetro só
# MAGIC escolhe qual vai para `metrics`.

# COMMAND ----------

# DBTITLE 1,Parâmetros de risco
RISK_HORIZON_DAYS = 1
RISK_CONFIDENCE_LEVEL = 0.99
RISK_SCENARIOS = 100_000
RISK_SEED = 42
RISK_ANNUAL_DRIFT = 0.0

# Ativo: ibov (job opcoes-pipeline-ibov, sem parâmetro) ou spx (job opcoes-pipeline-spx)
dbutils.widgets.dropdown("ativo", "ibov", ["ibov", "spx"], "Ativo")
ATIVO = dbutils.widgets.get("ativo")
# Método do VaR em metrics: delta_gamma (padrão até a validação da reprecificação) ou reprecificacao.
dbutils.widgets.dropdown("metodo_var", "delta_gamma", ["delta_gamma", "reprecificacao"], "Método do VaR")
METODO_VAR = dbutils.widgets.get("metodo_var")
PREFIXO = {"ibov": "superficieVol", "spx": "spx_superficie"}[ATIVO]
BOLSA = {"ibov": "B3", "spx": "NYSE"}[ATIVO]
VALIDADOR = {"ibov": "02", "spx": "11"}[ATIVO]

# COMMAND ----------

# DBTITLE 1,Dependência explícita da validação
# Backfill: setar BACKFILL_VALIDATION_FILE para processar uma validação histórica específica.
BACKFILL_VALIDATION_FILE = None

import hashlib
import json
import re
import sys
from dataclasses import asdict
from datetime import datetime
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


def find_project_root() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        # o SPX não usa a pasta data/ (fotografia da B3): basta o src
        if (candidate / "src").exists() and ((candidate / "data").exists() or ATIVO != "ibov"):
            return candidate
    raise FileNotFoundError("Não encontrei a raiz do projeto contendo data e src.")


project_root = find_project_root()
import sys
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))
from ibov_barrier.market_date import expected_market_date, require_market_date, validate_snapshot

results_root = project_root.parents[1] / "ibov-barrier-results"
validation_pattern = re.compile(rf"^VALIDATION_{PREFIXO}_(\d{{8}})_(\d{{6}})\.json$")
validation_candidates = []
for path in results_root.glob(f"VALIDATION_{PREFIXO}_*.json"):
    match = validation_pattern.match(path.name)
    if match:
        stamp = datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")
        validation_candidates.append((stamp, path))

if not validation_candidates:
    raise RuntimeError(f"Nenhuma evidência de validação encontrada. Execute primeiro o notebook {VALIDADOR}.")

today = datetime.now(ZoneInfo("America/Sao_Paulo")).date()
if BACKFILL_VALIDATION_FILE is not None:
    validation_path = results_root / BACKFILL_VALIDATION_FILE
    if not validation_path.is_file():
        raise RuntimeError(f"Backfill: arquivo não encontrado: {validation_path}")
    match = validation_pattern.match(BACKFILL_VALIDATION_FILE)
    validation_stamp = datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S") if match else datetime.now()
else:
    validation_stamp, validation_path = max(validation_candidates, key=lambda item: item[0])
    if validation_stamp.date() != today:
        raise RuntimeError("A validação mais recente não foi gerada hoje. Execute os notebooks "
                           + ("01 e 02." if ATIVO == "ibov" else "07 e 11."))

validation = json.loads(validation_path.read_text(encoding="utf-8"))
if validation.get("schema_version") != 1:
    raise RuntimeError("Versão incompatível da evidência de validação.")
if validation.get("fail_count") != 0 or not validation.get("approved_for_risk"):
    raise RuntimeError("O resultado não foi aprovado para análise de risco.")
if validation.get("decision") not in {"APROVADO", "APROVADO COM RESSALVAS"}:
    raise RuntimeError("Decisão de validação incompatível com a análise de risco.")

results_path = results_root / validation["results_file"]
if not results_path.is_file():
    raise RuntimeError(f"RESULTS aprovado não encontrado: {results_path}")
actual_sha256 = hashlib.sha256(results_path.read_bytes()).hexdigest()
if actual_sha256 != validation.get("results_sha256"):
    raise RuntimeError("O RESULTS foi alterado depois da validação (SHA-256 divergente).")

print(f"✓ Validação: {validation_path.name}")
print(f"✓ RESULTS aprovado: {results_path.name}")
print(f"✓ Decisão: {validation['decision']} | WARN={validation['warn_count']} | FAIL=0")

# COMMAND ----------

# DBTITLE 1,Reconstrói mercado, contrato e simulação
bundle = pd.read_csv(results_path)


def json_object(name: str) -> dict:
    rows = bundle.loc[bundle["object_name"].eq(name), "payload_json"]
    if len(rows) != 1:
        raise RuntimeError(f"Objeto {name!r} ausente ou duplicado no RESULTS.")
    return json.loads(rows.iloc[0])


metadata = json_object("metadata")
pricing_result = json_object("pricing_result")
simulation = json_object("simulation_diagnostics")
from ibov_barrier.results_bundle import SCHEMA_VERSION as SCHEMA_MULTIATIVOS

SCHEMA_ESPERADO = 2 if ATIVO == "ibov" else SCHEMA_MULTIATIVOS
if metadata.get("schema_version") != SCHEMA_ESPERADO:
    raise RuntimeError(f"O notebook 03 exige RESULTS schema_version={SCHEMA_ESPERADO} para {ATIVO}.")

src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from ibov_barrier import BarrierContract, MarketData, RiskConfig, calculate_risk_metrics

if BACKFILL_VALIDATION_FILE is None:
    require_market_date(metadata["market_date"], today, market=BOLSA)
if validation.get("market_date") != metadata["market_date"]:
    raise RuntimeError("Data de mercado divergente entre RESULTS e VALIDATION.")

market_values = pricing_result["market"]
contract_values = pricing_result["contract"]
market = MarketData(
    spot=float(market_values["spot"]),
    rate=float(market_values["rate"]),
    dividend_yield=float(market_values["dividend_yield"]),
    volatility=float(market_values["volatility"]),
)
contract = BarrierContract(
    strike=float(contract_values["strike"]),
    barrier=float(contract_values["barrier"]),
    maturity=float(contract_values["maturity"]),
)

# Snapshot para proteção contra interferência de auto-execução
# Estes valores são capturados após o carregamento correto e usados
# pela célula de persistência, evitando que a auto-execução da célula 3
# sobrescreva validation_path, results_path, etc. entre as duas etapas.
barrier_validation_path = validation_path
barrier_results_path = results_path
barrier_actual_sha256 = actual_sha256
barrier_metadata = dict(metadata)
barrier_validation = dict(validation)

# COMMAND ----------

# DBTITLE 1,Calcula gregas, DV01, convexidade, VaR e ES
risk_config = RiskConfig(
    horizon_days=RISK_HORIZON_DAYS,
    confidence_level=RISK_CONFIDENCE_LEVEL,
    scenarios=RISK_SCENARIOS,
    seed=RISK_SEED,
    annual_drift=RISK_ANNUAL_DRIFT,
)
risk_result = calculate_risk_metrics(
    market,
    contract,
    paths=int(simulation["paths"]),
    steps=int(simulation["steps"]),
    seed=int(simulation["seed"]),
    monitoring=str(simulation["monitoring"]),
    config=risk_config,
)

risk_table = pd.DataFrame([{
    "data_mercado": metadata["market_date"],
    "arquivo_results": results_path.name,
    "decisao_validacao": validation["decision"],
    "warn_validacao": validation["warn_count"],
    **asdict(risk_result),
}])
display(risk_table)

if risk_result.expected_shortfall + 1e-12 < risk_result.var:
    raise AssertionError("Expected Shortfall não pode ser inferior ao VaR.")

print("✓ Métricas de risco calculadas.")
print(f"✓ VaR {100 * risk_result.confidence_level:.2f}%: {risk_result.var:,.2f}")
print(f"✓ Expected Shortfall: {risk_result.expected_shortfall:,.2f}")

# COMMAND ----------

# DBTITLE 1,VaR por reprecificação completa e comparação com o delta-gamma (B1 do plano de COE)
from dataclasses import replace

from ibov_barrier.risco import var_contrato_referencia

# Com metodo_var=delta_gamma (padrão), uma falha aqui não derruba o RISK do dia: o erro vai para var_comparacao e o
# VaR de sempre segue. Com metodo_var=reprecificacao, a falha para o notebook (o VaR escolhido não existe).
try:
    var_comparacao, var_cheio, var_taylor = var_contrato_referencia(
        market, contract, delta=risk_result.delta, gamma=risk_result.gamma,
        paths=int(simulation["paths"]), steps=int(simulation["steps"]), seed=int(simulation["seed"]),
        monitoring=str(simulation["monitoring"]), horizon_days=RISK_HORIZON_DAYS,
        confidence_level=RISK_CONFIDENCE_LEVEL, scenarios=RISK_SCENARIOS, risk_seed=RISK_SEED,
        annual_drift=RISK_ANNUAL_DRIFT, ativo=ATIVO.upper(),
    )
    # Os cenários são os mesmos: o delta-gamma daqui tem de repetir o VaR de sempre.
    if abs(var_taylor.var - risk_result.var) > 1e-9 * max(1.0, abs(risk_result.var)):
        raise AssertionError(f"Delta-gamma da comparação ({var_taylor.var}) difere do VaR do 03 ({risk_result.var}).")
    if var_cheio.es + 1e-12 < var_cheio.var:
        raise AssertionError("Expected Shortfall da reprecificação inferior ao VaR.")
except Exception as exc:
    if METODO_VAR == "reprecificacao":
        raise
    var_comparacao = {"erro": f"{type(exc).__name__}: {exc}"}
    print(f"⚠ Reprecificação não calculada ({var_comparacao['erro']}); o RISK segue com o delta-gamma.")
else:
    display(pd.DataFrame([var_comparacao["delta_gamma"], var_comparacao["reprecificacao"]]))
    print(f"✓ {var_comparacao['cenarios']}")
    print(f"✓ VaR por reprecificação: {var_cheio.var:,.2f} | delta-gamma: {var_taylor.var:,.2f} | diferença "
          f"{var_comparacao['diferenca_var']:+,.2f}")
    if METODO_VAR == "reprecificacao":
        risk_result = replace(risk_result, var=var_cheio.var, expected_shortfall=var_cheio.es,
                              pnl_mean=var_cheio.pnl_medio, pnl_std=var_cheio.pnl_desvio,
                              methodology=f"reprecificação completa: {var_cheio.avaliacao}")
        print("✓ metrics usa a reprecificação completa (metodo_var=reprecificacao).")

# COMMAND ----------

# DBTITLE 1,Ressalvas herdadas do notebook 02
warnings_table = pd.DataFrame(validation.get("warnings", []))
if warnings_table.empty:
    print("✓ A validação não registrou ressalvas.")
else:
    print(f"⚠ A análise herda {len(warnings_table)} ressalva(s) de qualidade de mercado.")
    display(warnings_table)

# COMMAND ----------

# DBTITLE 1,Persiste resultado de risco
risk_filename = barrier_validation_path.name.replace("VALIDATION_", "RISK_")
risk_path = results_root / risk_filename
risk_payload = {
    "schema_version": 1,
    "risk_timestamp": datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
    "validation_file": barrier_validation_path.name,
    "results_file": barrier_results_path.name,
    "results_sha256": barrier_actual_sha256,
    "market_date": barrier_metadata["market_date"],
    "validation_decision": barrier_validation["decision"],
    "validation_warn_count": int(barrier_validation["warn_count"]),
    "metrics": asdict(risk_result),
    "metodo_var": METODO_VAR,
    "var_comparacao": var_comparacao,
    "limitations": [
        ("VaR e ES model-based por aproximação delta-gamma do risco de spot." if METODO_VAR == "delta_gamma" else
         "VaR e ES model-based por reprecificação completa no risco de spot (grade de spots e PCHIP, toque da "
         "barreira dentro do horizonte pela ponte browniana)."),
        "Não inclui choques conjuntos de volatilidade e curva de juros.",
        "var_comparacao traz os dois métodos nos mesmos cenários; o delta-gamma pode perder precisão perto da "
        "barreira.",
    ],
}
risk_path.write_text(json.dumps(risk_payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"✓ Resultado de risco salvo em: {risk_path}")