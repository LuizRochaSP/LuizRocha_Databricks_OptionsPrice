"""Interface de produtos: estado de mercado, protocolo `Produto`, adaptadores dos pricers e gregas genéricas.

Etapa A1 do plano de COE (`PLANO_COE_PRICING_RISCO.md`). Os pricers do motor não mudam: cada adaptador
reproduz o número do pricer original. `rodada` (etapa A5) monta o `EstadoMercado` de uma rodada aprovada do
pipeline; `rodada_spx` (A6, segundo caso) monta o do S&P 500 em reais (Quanto).
"""
from ibov_barrier.produtos.adaptadores import (
    BarreiraSimples,
    CallSpread,
    Digital,
    DuplaNoTouch,
    NoTouch,
    OneTouch,
    Quanto,
    RangeAccrual,
    Vanilla,
    black_scholes,
    digital_cash,
)
from ibov_barrier.produtos.base import Carteira, Composicao, Fluxo, Observacao, Produto
from ibov_barrier.produtos.gregas import Gregas, dv01_por_vertice, gregas, vega_por_vencimento
from ibov_barrier.produtos.mercado import (
    Curva,
    CurvaChocada,
    CurvaDI,
    CurvaPlana,
    EstadoMercado,
    MercadoAtivo,
    MercadoCambio,
)
from ibov_barrier.produtos.rodada import (
    Pasta,
    PastaLocal,
    Rodada,
    SuperficieVol,
    Vencimento,
    como_pasta,
    conferir_referencia,
    estado_ibov,
    forma_recente,
    prazo_por_cobertura,
    rodadas_aprovadas,
    tempo_act365_b3,
    ultima_rodada_aprovada,
)
from ibov_barrier.produtos.sorriso import (
    AjusteSorriso,
    FormaSorriso,
    ajustar_sorriso,
    forma_mediana,
    superficie_ajustada,
)
from ibov_barrier.produtos.rodada_spx import (
    ATIVO_SPX,
    PAR_QUANTO,
    InsumosQuanto,
    TermoSPX,
    calendario_b3_longo,
    conferir_curva_di,
    curva_di_longa,
    di1_do_sprd,
    dias_uteis_b3,
    estado_spx_brl,
    insumos_quanto,
    sprd_mais_recente,
)

__all__ = [
    "BarreiraSimples", "CallSpread", "Carteira", "Composicao", "Curva", "CurvaChocada", "CurvaDI", "CurvaPlana", "Digital",
    "DuplaNoTouch", "RangeAccrual",
    "EstadoMercado", "Fluxo", "Gregas", "MercadoAtivo", "MercadoCambio", "NoTouch", "Observacao", "OneTouch",
    "Pasta", "PastaLocal", "Produto", "Quanto", "Rodada", "SuperficieVol", "Vanilla", "Vencimento", "black_scholes",
    "como_pasta", "conferir_referencia", "digital_cash", "dv01_por_vertice", "estado_ibov", "gregas", "prazo_por_cobertura",
    "tempo_act365_b3", "ultima_rodada_aprovada", "vega_por_vencimento",
    "AjusteSorriso", "FormaSorriso", "ajustar_sorriso", "forma_mediana", "forma_recente", "rodadas_aprovadas",
    "superficie_ajustada",
    "ATIVO_SPX", "PAR_QUANTO", "InsumosQuanto", "TermoSPX", "calendario_b3_longo", "conferir_curva_di",
    "curva_di_longa", "di1_do_sprd", "dias_uteis_b3", "estado_spx_brl", "insumos_quanto", "sprd_mais_recente",
]
