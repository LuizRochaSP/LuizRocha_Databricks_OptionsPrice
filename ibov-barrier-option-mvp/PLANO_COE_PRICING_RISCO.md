# Plano de desenvolvimento: precificação, estruturação e risco de COE (visão do estruturador)

- **Branch:** `feature/coe-pricing-risco`
  - criada a partir do `main` em `c952c71`;
  - renomeada de `feature/tabelas-var-americano` em 25/11/2026;
  - marcos M1 e M2 (A1 a A6) no `main` em 30/11/2026, num merge só.
- **Data:** 25/11/2026
- **Situação:** A1 (interface de produto e adaptadores), A2 (perna de título) e A3 (termsheet, COE e decomposição
  do preço de emissão) implementados em 25/11/2026; A4 (solver da margem alvo) e A5 (notebook 12) em 26/11/2026.
  A6 concluído em 30/11: a primeira rodada real (27/11) achou a falha da vol fora do casco, corrigida em 29/11 (regra por
  vencimento, vol em ACT/365, cobertura e cap máximo do solver). A rodada de 27/11 achou arbitragem estática
  nos pontos (call subindo com o strike), tratada também em 29/11 com a limpeza dos pontos. As três rodadas do
  notebook 12 rodaram no Databricks em 30/11, com o solver resolvendo onde a margem alvo é possível. Em 91 DU o
  COE do Ibovespa com 100% de proteção não fecha. O S&P 500 em reais ficou pronto em 30/11 e rodou no Databricks no
  mesmo dia: com 100% de proteção, fecha com participação acima de 100%. A conferência com os DIEs públicos (30/11)
  achou de 3,2% a 3,9% do nominal por ano de prazo para custos e margem: os 6% fixos batiam em 1,5 ano e ficavam
  baixos em 3 anos. Desde 30/11, custos, reservas e margem alvo são cobrados por ano de prazo.
  As decisões 1 e 6 da seção 8 foram tomadas em 25/11; a 3, em 30/11.
- **Substitui:** a primeira versão deste plano (`PLANO_TABELAS_VAR_AMERICANO.md`, commit `73dbc8b`). Aquela versão
  tratava só das tabelas Delta, do VaR e do exercício americano.

## Resumo

O objetivo é transformar o projeto de um precificador de opções com barreira numa ferramenta de estruturação e risco
de COE (Certificado de Operações Estruturadas).

O plano começa pela visão do **estruturador**. É quem:
- desenha o produto;
- define o preço de emissão;
- faz o hedge;
- carrega o risco até o vencimento.

**Ponto de partida.** O motor atual já precifica a maior parte do pacote de opções de um COE. Faltam:
- a perna de título;
- a composição do produto e o cálculo da margem;
- o hedge;
- o risco de um livro de produtos.

**As três limitações da primeira versão.** O VaR paramétrico, o exercício só europeu e os resultados em arquivos
(seção 10 do working paper) continuam no plano. Agora entram como partes do caminho, na ordem em que o COE precisa
delas.

---

## 1. O que a ferramenta faz para o estruturador

1. **Montar o produto** a partir de um termsheet: subjacente, prazo, nominal, proteção do capital, participação, cap,
   barreiras, cupons e datas de observação.
2. **Calcular o valor justo** e decompor o preço de emissão em título, opções, custos, reservas e margem.
3. **Resolver o parâmetro livre** (participação, cap, cupom ou barreira) que entrega a margem alvo.
4. **Desenhar o hedge** inicial com instrumentos listados.
5. **Simular o hedge** ao longo da vida do produto e medir a margem que de fato se realiza.
6. **Medir o risco do livro:** gregas por subjacente e por vértice, VaR, stress e explicação diária do P&L.
7. **Acompanhar o ciclo de vida:** observações, cupons, autocall, eventos de barreira e liquidação.

**Fora do escopo por enquanto:**
- a visão do investidor, que entra depois e reaproveita o mesmo motor (seção 10);
- o exercício americano de subjacentes, como ações da B3 e ETFs (fase G);
- registro, contabilização e documentos regulatórios do produto.

---

## 2. O COE visto pelo estruturador

O emissor recebe o preço de emissão (100% do nominal), assume a obrigação de pagar o payoff e faz o hedge. Em valor
presente:

$$
\underbrace{100\%}_{\text{preço de emissão}}
= \underbrace{PV_{\text{título}}}_{\text{proteção}}
+ \underbrace{PV_{\text{opções}}}_{\text{pacote}}
+ \underbrace{C}_{\text{custos}}
+ \underbrace{R}_{\text{reservas}}
+ \underbrace{M}_{\text{margem}}
$$

- **Título.** Valor presente da parte garantida, descontado pela curva de funding do emissor (curva DI pré mais o
  spread do emissor). Quanto maiores o juro e o spread, mais barato o título e mais sobra para as opções.
- **Opções.** O pacote que gera a participação, precificado pelo motor atual com a superfície de vol do dia.
- **Custos.** Remuneração da distribuição e custos operacionais.
- **Reservas.** Cobrem três riscos:
  - o bid/ask do hedge;
  - o risco de modelo (por exemplo, vol de prazo longo extrapolada);
  - o risco de descontinuidade em barreiras e digitais.
- **Margem.** O que sobra. O solver (etapa A4) inverte a conta: fixa a margem e resolve o parâmetro do produto.

**Estruturas cobertas pelo plano:**

| Estrutura | Pacote de opções | No motor hoje |
| :--- | :--- | :--- |
| Capital protegido com participação | título + call (ou put) com participação | sim |
| Capital protegido com cap | título + call spread | sim |
| Tubarão | título + call up-and-out com rebate | sim (barreiras com rebate) |
| Cupom digital | título + digital | sim (digital, one-touch) |
| Intervalo | título + double no-touch ou range accrual | sim |
| Autocall | cupons condicionais, resgate antecipado automático e barreira final | não |
| Média | participação sobre a média de observações | não |
| Worst-of / cesta | pior desempenho entre Ibovespa e S&P 500 em reais | não; há Monte Carlo de dois fatores só para o Quanto |
| S&P 500 em reais | qualquer estrutura acima com ajuste Quanto | sim (`pricing_quanto.py`) |

---

## 3. O que já existe e o que falta

| Bloco | Já existe | Falta |
| :--- | :--- | :--- |
| Opções | barreiras simples e duplas com rebate, digitais, one/no-touch, Parisian, step, soft, Quanto/Compo, vol local; Monte Carlo com ponte browniana e variável de controle | autocall, média, worst-of, vol de prazo longo |
| Juros | `di_curve`: curva, interpoladores, swap DI x pré, DV01 por vértice (`bump_key`), PCA. `fixed_income`: LTN, NTN-B, LFT. Curva ANBIMA no notebook 09. | perna de título com o spread do emissor |
| Produto | pricers soltos, cada um com a sua assinatura | interface comum, composição de pernas, termsheet |
| Estruturação | Structuring Desk com 30 estratégias | decomposição do preço de emissão, margem, solver |
| Hedge | — | instrumentos listados, razões de hedge, simulação do hedge, reservas |
| Risco | gregas, DV01, convexidade, VaR delta-gamma só no spot, stress com reprecificação | reprecificação completa, fatores conjuntos, juros por vértice, spread, explicação do P&L, livro, VaR histórico |
| Dados | arquivos por rodada, com SHA-256 | livro de produtos, marcação diária, histórico consultável (tabelas) |

---

## 4. Regras que valem para todas as etapas

**Git**
- O trabalho acontece nesta branch. Rode `git fetch` no início de cada sessão, porque o `main` também recebe commits
  feitos pelo workspace do Databricks.
- Correções do `main` entram aqui com `git merge main`.
- Cada marco (seção 7) vai para o `main` separadamente, em merges pequenos.

**Números de produção**
- Os pricers atuais não mudam. Cada um ganha um adaptador para a interface nova, com teste "mesmo número" contra a
  função original.
- Toda estrutura nova tem uma referência independente: fórmula fechada, identidade ou um Monte Carlo independente.
- Mudança de metodologia entra com widget e com o padrão antigo ligado até ser validada. Depois é declarada no WP.

**Testes**
- Comando: `PYTHONPATH=src python -m unittest` (unittest, sem pytest).
- Todo módulo novo tem o seu arquivo em `tests/`.

**Notebooks**
- Cabeçalho de ambiente serverless `"6"`.
- Primeira célula com `%pip install` de todas as bibliotecas importadas, seguida de `restartPython`.
- Relatório final em texto, para a Genie copiar.
- Arquivos gravados de forma atômica.
- Horários no fuso de Brasília.

**Dashboard**
- Módulos novos do motor usados pelo app são copiados para `dashboard/ibov_barrier/`.
- Testes na versão do Databricks Apps (Streamlit 1.38).
- Números no formato brasileiro (`formato_br.py`).
- Gráficos no padrão do projeto: fundo preto, texto branco, rampa quente, marcador e traço por série.
- Sem emojis.

**Produção**
- Nada vai para produção antes do merge no `main`.
- O Pull do Git folder de produção, o ajuste de jobs e o deploy do app são feitos por prompt para a Genie.

---

## 5. Arquitetura proposta

```text
src/ibov_barrier/
  produtos/   interface Produto, EstadoMercado, adaptadores dos pricers atuais (A1, pronto)
    mercado.py      EstadoMercado, MercadoAtivo, MercadoCambio, CurvaPlana, CurvaDI
    base.py         protocolo Produto, Fluxo, Observacao, Carteira (soma e peso de produtos)
    adaptadores.py  Vanilla, CallSpread, Digital, BarreiraSimples, OneTouch, NoTouch, Quanto
    gregas.py       gregas por diferenças finitas sobre a interface
    rodada.py       última rodada aprovada e o EstadoMercado do IBOV com as regras do 01 (A5, pronto)
    rodada_spx.py   EstadoMercado do S&P 500 em reais: SPX do 07/11, câmbio do 09, curva DI longa (A6)
  coe/        termsheet, perna de título, composição, solver, catálogo de estruturas
    titulo.py       Titulo, desconto do emissor, conversão entre % do CDI e spread (A2, pronto)
    estrutura.py    TermsheetBase, Participacao, COE, Decomposicao, ParametroLivre (A3, pronto)
    solver.py       resolver, Solucao: parâmetro livre para a margem alvo (A4, pronto)
    estruturacao.py estruturar, Estruturacao: relatório e JSON do notebook 12 (A5, pronto)
  hedge/      instrumentos listados, razões de hedge, simulação do hedge, reservas
  risco/      cenários, fatores, VaR/ES, explicação do P&L, livro
  tabelas.py  leitor do histórico dos arquivos (pandas puro)

databricks/rotinas/
  12_coe_estruturacao.py     termsheet -> decomposição, margem, solver, gregas (A5, pronto; hedge na fase D)
  13_coe_simulacao_hedge.py  simulação do hedge ao longo da vida do produto
  14_coe_livro_risco.py      marcação, gregas, VaR e explicação do P&L do livro (diário)
  15_carga_tabelas.py        carga das tabelas Delta (fase F)

dashboard/
  coe.py                     página "Estruturação de COE"
```

- **Tudo fica no pacote `ibov_barrier`.** O COE usa os mesmos pricers, curvas e superfícies, e um pacote separado
  duplicaria o motor. Isso substitui a ideia de 24/11 de uma pasta irmã `estruturados/` (decisão 6 da seção 8,
  confirmada em 25/11).
- **`produtos/` é a peça central.** VaR, simulação de hedge, solver e Desk só conversam com a interface. Assim, cada
  estrutura nova ganha risco e hedge sem código extra.

---

## 6. Etapas

### Fase A: interface de produto e um COE mínimo de ponta a ponta

**Objetivo:** validar a arquitetura com o COE real mais simples antes de investir em risco e hedge.

**A1. `produtos/`: interface de produto** (pronto em 25/11/2026; 57 testes em `tests/test_produtos.py`)

O que foi decidido na implementação:
- **Prazo.** Cada produto tem `vencimento` em anos a partir da data de referência, na convenção do ativo (DU/252 no
  IBOV, ACT/365 no SPX). O estado tem `tempo`, o tempo já decorrido. O prazo restante é a diferença, e o theta é
  `avancar(dt)`.
- **Juros por moeda.** O estado guarda uma curva por moeda. A `CurvaDI` lê a `DiscountCurve` e converte a taxa
  efetiva em contínua pela regra do notebook 01, r = ln(1 + taxa). A `CurvaPlana` é o `MarketData` de hoje. Assim, o
  mesmo choque na curva DI move o título e as opções em BRL.
- **Vol.** Pode ser um número ou uma função do strike e do prazo, com deslocamento aditivo por ativo. A leitura é
  "sticky strike": o choque de spot não move a superfície. Opções com strike usam a vol no strike, e os toques usam a
  vol na barreira. O Desk usa a vol ATM nas estruturas sem strike.
- **Quanto.** Vale para qualquer adaptador via `quanto=Quanto(par, cambio_fixo)`. A conta é a mesma do
  `quanto_market_data`: drift com -rho sigma_S sigma_X e desconto em BRL. Payoffs em pontos (vanilla, barreira,
  rebate) são convertidos pelo câmbio fixo. Pagamentos em dinheiro (digital, toques) já estão em BRL.
- **Cenários vetoriais.** Spot, deslocamento de vol, câmbio, spread e `CurvaPlana` aceitam vetores. A fórmula fechada
  avalia tudo de uma vez pelo numpy. O Monte Carlo avalia um cenário por vez, sempre com a mesma semente.
- **Composição.** Produtos se somam e se multiplicam por número (`titulo + 0.8 * call_spread`), formando uma
  `Carteira`. Os produtos europeus expõem o `payoff`, que o teste de Monte Carlo do A3 usa.
- **Gregas.** Delta e gamma com choque relativo de 1% no spot, vega por 1 p.p., DV01 por +1 bp em cada curva e
  theta em `dt`. O CS01 (spread do emissor) entrou com o título, no A2.
- **Testes "mesmo número".** Vanilla e call spread contra o `black_scholes_call` (diferença de arredondamento,
  abaixo de 1e-9 do spot). Digital contra o `_bs_digital`. Barreiras simples (8 tipos, com e sem rebate), one-touch
  e no-touch dão exatamente o mesmo `PriceResult` do pricer. Quanto contra o `price_quanto_vanilla`. A barreira
  Quanto contra a conta do Desk.
- **Testes de referência independente.** Digital contra um call spread estreito. Delta da DOC em Monte Carlo
  contra Reiner-Rubinstein. Gregas da call contra as fórmulas fechadas.

Especificação original:
- `EstadoMercado` reúne:
  - spot por subjacente;
  - deslocamento de vol;
  - curva de desconto (`DiscountCurve`);
  - spread do emissor;
  - câmbio;
  - data.

  Aceita vetores, para avaliar milhares de cenários de uma vez.
- `Produto` é um protocolo com `valor(estado)`, `fluxos()`, `observacoes()` e `subjacentes()`.
- As gregas genéricas saem por diferenças finitas sobre a interface. Nos produtos de Monte Carlo, com os mesmos
  números aleatórios.
- Adaptadores para os pricers que os COEs usam: call e put, call spread, barreiras com rebate, digital, one-touch e
  Quanto.
- **Testes:** cada adaptador reproduz o pricer original no mesmo número, e a avaliação vetorizada é igual à escalar.

**A2. `coe/titulo.py`: perna de título** (pronto em 25/11/2026; 28 testes em `tests/test_coe_titulo.py`)

O que foi decidido na implementação:
- **Curva do emissor.** A taxa do emissor é a taxa DI pré do prazo mais o spread, somados na taxa efetiva anual:
  DF = (1 + r_pré(T) + s)^(-T), com T = DU/252. O spread fica no estado de mercado (`spread_emissor_bp`), porque
  muda todo dia e é choque de risco.
- **% do CDI.** O CDI de cada dia útil é o forward diário da curva pré. Um título a p% do CDI acumula
  (1 + p · CDI do dia). `spread_de_percentual_cdi` e `percentual_cdi_de_spread` convertem entre as duas formas no
  prazo do título. O mesmo % do CDI vale spreads diferentes em prazos diferentes, por isso a conversão pede o
  prazo.
- **Fluxos.** Principal no vencimento e cupons fixos opcionais. Os fluxos anteriores ao `tempo` do estado saem
  do valor.
- **Risco.** As gregas ganharam o CS01, a variação para +1 bp de spread. Ele só é calculado quando o produto
  depende do spread, ou seja, quando tem um título. Ganharam também `dv01_por_vertice`, que desloca um vértice
  da curva DI por vez.
- **Testes que passaram:**
  - com spread zero, o título bate com o `ltn_price` na mesma curva;
  - a soma dos DV01 por vértice bate com o paralelo, também na `DiscountCurve` real;
  - o CS01 bate com a derivada analítica;
  - em curva plana, DV01 = CS01;
  - 100% do CDI = spread zero, e a conversão ida e volta fecha;
  - título + participação num call spread: valor, gregas e payoff somam pelas pernas.
- **Ambiente.** Os testes com a curva DI real e o `ltn_price` precisam de `exchange_calendars` e `lxml`. Sem
  essas bibliotecas são pulados. Desde 25/11 as duas estão no Python da máquina, com o `exchange_calendars` na
  versão 4.13.2 exigida pelo projeto, e a suíte completa roda sem pular nada.

Especificação original:
- Valor presente do principal protegido, e dos cupons fixos se houver, pela curva DI pré mais o spread do emissor.
- O spread pode ser dado em pontos-base sobre a curva pré ou em percentual do CDI, com a conversão entre os dois.
- Convenção brasileira: dias úteis/252, capitalização exponencial.
- **Testes:**
  - com spread zero, o valor bate com o de uma LTN de mesmo prazo na mesma curva (`fixed_income/ltn.py`);
  - o valor cai quando o spread sobe;
  - a soma dos DV01 por vértice (`bump_key`) bate com o DV01 paralelo.

**A3. `coe/estrutura.py`: o COE como composição** (pronto em 25/11/2026; 30 testes em `tests/test_coe_estrutura.py`)

O que foi decidido na implementação:
- **Termsheet por estrutura.** `TermsheetBase` tem os campos comuns: subjacente, nível inicial (S_0), prazo,
  nominal, proteção, moeda e datas. Cada estrutura é uma subclasse que define o pacote de opções (`opcoes`) e o
  payoff dele (`payoff_opcoes`). A primeira é `Participacao`: participação na alta ou na baixa, com cap opcional e
  strike em fração de S_0. Os campos de barreira, cupom e datas de observação entram com as estruturas da fase C,
  como novas subclasses sobre a mesma classe `COE`.
- **Percentuais em fração** (100% = 1.0). A validação recusa `protecao=100`, que seria 10.000%.
- **Prazo** em anos DU/252 desde a emissão. `Participacao.por_datas(...)` conta os dias úteis da B3. O S&P 500 em
  reais vai precisar de dois prazos, ACT/365 na opção e DU/252 no título, e entra no A6.
- **COE.** `COE(termsheet)` é um `Produto`: título com principal nominal × proteção, mais o pacote de opções com
  quantidade nominal × participação / S_0. Soma com outros COEs numa `Carteira` (o livro) e tem gregas pela
  interface, com o CS01 vindo só do título.
- **Payoff explícito.** `COE.payoff` é escrito direto do termsheet, sem os adaptadores. Com R = S_T / S_0 e k o
  strike, na alta: proteção + participação × min(max(R − k, 0), 1 + cap − k).
- **Desconto.** O título é descontado na curva do emissor (DI pré + spread). As opções valem o preço de mercado do
  hedge, na curva livre de risco. É a visão do estruturador: o título é funding, e as opções são compradas no
  mercado.
- **Decomposição.** `COE.decompor(estado, preco_emissao, custo_distribuicao, custo_operacional, reservas)` devolve
  título, opções, custos, reservas e margem, em R$ e em fração do nominal, além da taxa do emissor. A margem é o
  que sobra, e `viavel` diz se ela ficou positiva. Custos e reservas são entradas manuais até as decisões 2 e 3 e a
  etapa D4.
- **Testes que passaram:**
  - payoff do termsheet igual ao payoff das pernas, em 6 variantes (alta e baixa, com e sem cap, strike de 105%,
    proteção de 95%);
  - soma das pernas igual ao valor do COE, com smile, curva DI inclinada e spread;
  - Monte Carlo independente do S_T log-normal, que usa só o payoff e os dados de mercado: bate com o valor nas
    6 variantes, em curva plana e em curva DI com spread de 125 bp, dentro de 4 erros-padrão (no máximo 1,3 na
    rodada);
  - o spread só move o título, na conta fechada;
  - a cascata fecha (preço de emissão = título + opções + custos + reservas + margem), em R$ e em %;
  - a margem sobe com o spread e cai com a participação na medida exata do call spread;
  - o vetorial é igual ao escalar, o valor é linear no nominal e o COE vencido vale o payoff.
- **Primeira leitura dos números** (não é o caso real do A6): IBOV, 1 ano, DI 14%, spread de 100 bp, vol 22% e
  dividendos de 4%. O título custa 86,96% do nominal. Com participação de 100% e cap de 20%, as opções custam
  7,93%, e a margem fica em 1,1% depois de 4% de custos e reservas. Sem cap, a margem fica negativa (−3,9%).

Especificação original:
- `Termsheet` com os campos da seção 1 e validação de datas, níveis e percentuais.
- `COE` = nominal × (proteção × título + pacote de opções).
- O payoff no vencimento fica explícito. Ele é usado nos testes e, mais tarde, na visão do investidor.
- Decomposição do preço de emissão em título, opções, custos, reservas e margem, em % do nominal e em R$.
- **Testes:**
  - a soma das pernas é igual ao valor do COE;
  - o payoff simulado no vencimento, descontado, bate com o valor (Monte Carlo independente).

**A4. `coe/solver.py`: margem alvo** (pronto em 26/11/2026; 23 testes em `tests/test_coe_solver.py`)

O que foi decidido na implementação:
- **O termsheet declara os parâmetros livres.** `parametros_livres()` devolve um `ParametroLivre` para cada
  parâmetro que o solver pode resolver: o intervalo válido, dado o resto do termsheet, e se a margem é afim nele.
  - Na `Participacao`, participação e proteção são afins, e cap e strike vão por busca de raiz.
  - As estruturas da fase C declaram os delas (cupom, barreira) sem mexer no solver. A base não declara nenhum.
- **Solução direta nos afins.** Duas avaliações nas pontas do intervalo dão a solução, e uma terceira confere a
  margem. Se um parâmetro declarado linear não for afim, o solver acusa.
- **Busca de raiz (Brent) nos outros.** Antes, o solver avalia a margem numa grade de 61 pontos e verifica que ela
  é monotônica. No cap, a grade é geométrica, concentrada perto do strike. Se a margem não for monotônica, o
  solver recusa e pede um intervalo menor (`intervalo=`).
- **A verificação de monotonicidade pega arbitragem no smile.** Num smile em que a vol explode perto do strike
  zero, a put de strike baixo passa a valer mais que a de strike alto, e a margem deixa de cair com o cap. O
  solver recusa esse caso. A superfície do pipeline não tem o problema, porque a vol fica plana fora dos dados.
- **Fora do alcance não é erro.** `resolver(...)` devolve uma `Solucao`, e a `situacao` é uma de três:
  - "resolvido": o parâmetro dá a margem alvo;
  - "inviavel": o alvo está acima da maior margem possível, e a mensagem diz quanto custam o título, as opções
    e os custos nesse extremo;
  - "folga": o alvo está abaixo da menor margem possível (por exemplo, nem sem cap a margem cai ao alvo), e sobra
    espaço para melhorar outro parâmetro.

  Fora do alcance, a solução traz o termsheet e a decomposição do extremo mais próximo do alvo, para a tela
  mostrar o mais perto que dá.
- **Testes que passaram:**
  - ida e volta (parâmetro → margem → parâmetro) nos 4 parâmetros livres das 6 variantes do A3, com vol plana e
    com smile, curva DI inclinada e spread, a menos de 1e-8;
  - participação e proteção iguais à conta fechada com o call spread e o fator de desconto do emissor;
  - margem monotônica no sentido esperado em cada parâmetro: cai com a participação, a proteção e o cap; com o
    strike, sobe na alta e cai na baixa;
  - estrutura não monotônica (straddle no strike) recusada, e resolvida com o intervalo restrito;
  - parâmetro declarado linear que não é linear, pego;
  - smile com arbitragem recusado, e resolvido com o intervalo restrito;
  - o caso inviável do plano, e folga na alta e na baixa;
  - a solução não depende do nominal.
- **Primeira leitura dos números.** O mercado é o mesmo do A3: IBOV, 1 ano, DI 14%, spread de 100 bp, vol 22% e
  dividendos de 4%. Custos e reservas somam 4%, e a margem alvo é de 2%. Partindo de proteção de 100%,
  participação de 100% e cap de 20%, e resolvendo um parâmetro por vez:
  - participação de 88,77%;
  - ou cap de 16,84%;
  - ou strike de 101,68%;
  - ou proteção de 98,97%.

  Com DI de 4,5%, spread de 50 bp e prazo de 6 meses, o título sozinho custa 97,59% do nominal. A maior margem
  possível é −1,59%, e o solver avisa que a margem de 1% é inviável em participação, cap e strike. A saída é a
  proteção: com 92,06%, a margem fica em 1%.

Especificação original:
- Fixada a margem, o solver resolve o parâmetro livre:
  - a participação, que é linear e tem solução direta;
  - cap, cupom ou barreira, por busca de raiz, depois de verificar que o parâmetro é monotônico.
- Avisa quando a margem é inviável. Exemplo: proteção de 100% com juro baixo e prazo curto.
- **Testes:** ida e volta (parâmetro → margem → parâmetro), monotonicidade e caso inviável.

**A5. Notebook `12_coe_estruturacao.py`** (pronto em 26/11/2026; 28 testes em `tests/test_produtos_rodada.py` e
`tests/test_coe_estruturacao.py`)

O que foi decidido na implementação:
- **Notebook fino.** A lógica fica em `src` e é testada aqui. O notebook só lê os widgets, chama e mostra:
  - `produtos/rodada.py`: `ultima_rodada_aprovada` e `estado_ibov`;
  - `coe/estruturacao.py`: `estruturar`, que junta decomposição, solver, gregas, vols e avisos, com `texto()` (o
    relatório) e `como_dict()` (o JSON).
- **Rodada aprovada.** As exigências são as do notebook 03:
  - schema 1, FAIL = 0 e decisão aprovada;
  - SHA-256 do RESULTS igual ao da validação;
  - a mesma data de mercado nos dois arquivos, e o RESULTS no schema 2.

  Uma evidência não aprovada é pulada e listada. Uma falha de integridade para o notebook. A rodada não precisa ser
  de hoje: o 12 avisa quando a data de mercado é anterior ao D-1 da B3. O widget `validacao` escolhe uma rodada
  antiga (backfill).
- **O mercado é o do 01.**
  - Curva DI pré: os vértices do RESULTS voltam à taxa efetiva e viram a mesma `DiscountCurve` flat-forward do 01.
  - q(T): linear em DU sobre os vértices da curva, como no Desk. O 01 interpola o q nos vencimentos do IND, que o
    RESULTS não guarda, então pode haver uma diferença pequena entre os vértices.
  - Vol: no A5, linear em (ln(K/F), T), com o vizinho mais próximo fora do casco, como o `griddata` do 01. Trocada
    no A6 (ver abaixo) pela regra por vencimento. A superfície é sticky strike.
  - A conferência com o 01 mostra r, q e vol no contrato de referência do pricer. O notebook avisa se a diferença
    passar de 0,01 bp no r, 1 bp no q ou 0,1 ponto de vol (na regra do 01, que confere a reconstrução).
- **Widgets em %** (100 = 100%), com vírgula aceita. O prazo vem em DU ou pela data de vencimento (DU da B3 desde
  a data de mercado). O spread do emissor é digitado. O parâmetro a resolver é um destes: nenhum, participação,
  proteção, cap ou strike. Desde 30/11, custos, reservas e margem alvo são em % ao ano de prazo (decisão 3 da
  seção 8).
- **Saída.**
  - O relatório em texto: rodada, mercado, vol em cada nível, custos, cascata digitada, solver e cascata
    resolvida, gregas por perna, DV01 nos maiores vértices e avisos.
  - O `COE_estruturacao_<carimbo>.json`, gravado de forma atômica.
- **Gregas no sinal do investidor**, do COE final: o resolvido, quando o solver resolve; senão, o digitado. São o
  delta por +1% do IBOV, o P&L de 2ª ordem para ±1%, o vega por ponto de vol, o DV01 paralelo e por vértice, o
  CS01 e o theta por DU.
- **Avisos:**
  - prazo além do último vencimento da superfície (a vol sai do vizinho mais próximo, sem estrutura a termo) ou
    além do último vértice DI;
  - vol de um nível fora do casco dos dados;
  - margem fora do alcance do solver;
  - rodada defasada e ressalvas herdadas da validação.
- **Testes que passaram:**
  - a escolha da rodada (a mais recente aprovada, pulando a não aprovada, e o backfill) e cada falha de
    integridade (SHA-256, data, schema, RESULTS ausente);
  - curva, q e vol iguais às contas do 01 escritas no teste (flat-forward à mão e `griddata`), dentro e fora do
    casco;
  - o call spread do COE sobre a rodada igual a Black-Scholes com a vol de cada strike;
  - as gregas do COE iguais à soma das pernas, e o DV01 por vértice somando o paralelo;
  - relatório, JSON e avisos;
  - o notebook compila, instala as bibliotecas na primeira célula e reinicia o Python.

  O notebook também rodou inteiro aqui, com um `dbutils` falso sobre uma rodada sintética.
- **Ainda não rodou no Databricks.** O primeiro uso com a rodada real é o A6.

Especificação original:
- Widgets do termsheet.
- Lê a superfície e as curvas da última rodada aprovada (RESULTS e VALIDATION, com conferência do SHA-256).
- Relatório em texto com a decomposição, o parâmetro resolvido e as gregas iniciais.

**A6. Primeiro caso real** (concluído em 30/11/2026)

Primeira rodada no Databricks em 27/11 (rodada aprovada de 24/11, 116 DU): a base rodou, e o solver do cap parou
com "margem não é monotônica em cap". O diagnóstico confirmou a causa: fora do casco, o vizinho mais próximo em 2D
misturava k e T e, no cap de 121,55%, trocou a vol de 19,06% pela de 42,84%, da asa de um vencimento de 15 DU.
Correções de 29/11, aprovadas pelo usuário em 27/11:
- **Regra da vol por vencimento** (`produtos/rodada.py`), em toda a superfície: linear em k entre os strikes de
  cada vencimento e plana além deles; linear na variância total entre vencimentos e plana em T fora deles.
  Vencimentos com menos de 3 pontos ficam fora. A regra do 01 continua em `regra_01`, só para a conferência.
- **Duas bases de tempo:** a vol é lida no T ACT/365 da superfície (o DU vira data pelo calendário da B3) e entra
  no pricer com a mesma variância total; o título e o desconto seguem em DU/252.
- **Cobertura:** por vencimento, a faixa de strikes com dados e se ela cobre o strike e o cap;
  `prazo_por_cobertura` dá o vencimento mais longo que cobre os dois. Vai no relatório e no JSON (schema 2).
- **Cap máximo do solver:** 100% acima do strike (era 1000%). O campo do termsheet continua aceitando até 1000%.
- Teste de regressão com a forma da superfície de 24/11: a regra antiga quebra a monotonicidade, a nova não.

Segunda rodada no Databricks em 29/11 (rodada aprovada de 27/11, 91 DU, o vencimento mais longo com 3 pontos ou
mais): a grade do cap ainda subia em dois trechos, de cerca de 0,5% do nominal cada. O diagnóstico mostrou a causa
nos próprios dados: todos os preços eram de último negócio, e a 91 DU a call de strike 193 mil (um negócio) tinha
vol de 26,9% contra 17,4% e 21,4% nos vizinhos. A call subia com o strike, uma arbitragem estática. Nos vencimentos
curtos, as opções dentro do dinheiro davam vols de 48% a 62%. Correção de 29/11, escolhida pelo usuário no mesmo dia:
- **Limpeza dos pontos, por vencimento, antes da regra da vol:** só opções fora do dinheiro (puts com K < F, calls
  com K ≥ F), e sai o menor conjunto de pontos para a call de Black no forward não subir com o strike (maior
  subsequência não crescente; no empate, ficam os de mais negócios). A perda de convexidade só é reportada. O
  mínimo de 3 pontos vale depois da limpeza.
- Em 27/11, a limpeza tira 3, 2, 3, 6 e 1 pontos nos vencimentos de 13 a 91 DU, depois do filtro de fora do
  dinheiro. A 91 DU ficam 4 pontos.
- A cobertura mostra os pontos da rodada, os tirados e as perdas de convexidade. Os avisos listam os pontos
  tirados no vencimento do prazo. JSON no schema 3.
- Teste de regressão com os pontos reais de 72 e 91 DU de 27/11: sem a limpeza o solver do cap recusa, com ela
  resolve.
- A rodada 2 (cap resolvido) passa a pedir 0,5% de margem: com 100% de proteção a 91 DU, a margem máxima é 0,84%.

Terceira rodada no Databricks em 30/11 (pasta de teste no `0c1c0c1`, rodada aprovada de 27/11, 91 DU, custos e
reservas de 4%, spread do emissor de 100 bp):
- A grade do cap ficou monotônica nas duas faixas, sem nenhuma subida: a margem vai de 0,84%, com o cap perto de
  zero, a −5,97%.
- Termsheet digitado (proteção 100%, participação 100%, cap 20%): título 95,16%, opções 5,74%, margem −4,90%. Sem
  cap, as opções custam 6,81% e a margem é −5,97%.
- Rodada 1, proteção resolvida para 2% de margem com cap de 20%: proteção de 92,75% (título 88,26%).
- Rodada 2, cap resolvido para 0,5% de margem: cap de 0,53% (opções 0,34%).
- Rodada 3, participação resolvida sem cap para 2% de margem: inviável. A maior margem é 0,84%, com participação 0.
- Vols: 17,86% no strike (91 DU, interpolada) e 21,38% no cap de 120% (plana em k além da call de 210 mil, a 118,9%
  do S0). A limpeza não mudou nenhuma vol destas rodadas: o strike e os dois caps usam só pontos que ficaram, e
  os dois pontos tirados estão entre 105% e 110% do S0. Ela tirou só as subidas da grade, que o solver exige.
- Conferência com o 01: r, q e a vol pela regra do 01 dentro dos limites; a vol pela regra do COE fica 1,1 ponto
  acima, diferença de modelo.
- Com 100% de proteção a 91 DU, o título custa 95,16% e os custos 4%: sobram 0,84% para opções e margem. É o
  problema conhecido abaixo, agora em números.
- Ajuste de 30/11: o RESULTS grava o T com 10 casas, e o T do prazo (138/365) caía 2e-11 antes do vencimento de
  91 DU. A regra trazia o de 72 DU com peso desprezível (2,5e-10), e os avisos falavam dele. A tolerância no T
  passou a 1e-9.

**S&P 500 em reais** (código em 30/11/2026; 20 testes em `tests/test_produtos_spx.py`). O mesmo COE (título + call
spread) sobre o SPX, pago em reais sem câmbio (Quanto), em prazos de COE de verdade (2 a 3 anos), que o book do
Ibovespa não alcança:
- **Fontes** (`produtos/rodada_spx.py`): a rodada aprovada do SPX (`RESULTS_spx_superficie` do 07 com a
  `VALIDATION_spx_superficie` do 11, SHA-256 conferido); câmbio, vol do câmbio e correlação do `RESULTS_quanto` do 09
  da mesma data; a curva DI1 inteira do SPRD da B3 (notebook 00).
- **Curva DI longa.** A do RESULTS do 01 para em cerca de um ano, porque o calendário da B3 da `exchange_calendars`
  vai, por padrão, até hoje + 1 ano, e o leitor do DI1 descarta os contratos depois dele. O COE lê o SPRD com o
  calendário estendido até 2045 (os feriados da B3 são regras e a biblioteca os gera). Nos contratos que o leitor da
  `di_curve` lê, a curva é a mesma (teste), e o notebook 12 confere as duas quando há rodada do IBOV da mesma data.
  A `di_curve` e o notebook 01 não mudam.
- **Quanto.** O termsheet ganhou `quanto="USDBRL"`. O pacote de opções usa o adaptador `Quanto` com câmbio fixo 1
  (a quantidade já converte pontos em reais), drift com −ρ·σ_SPX·σ_câmbio e desconto na curva DI.
- **Dois relógios.** O prazo do COE é DU/252 desde a data da B3; o SPX vive em ACT/365 desde a data dele. O prazo
  vira data pela B3, e r USD, q e as vols do SPX e do câmbio entram no prazo do COE com o mesmo total no T ACT/365
  (forward, variância e covariância iguais). A vol do câmbio passou a aceitar uma função do prazo.
- **Forward entre vencimentos:** ln(F/S) linear em T; fora deles, a taxa da ponta. A superfície é a mesma
  `SuperficieVol` do IBOV, com o k de cada ponto vindo do forward da paridade (`forward_superficie`).
- **Relatório e JSON** (schema 4): bloco Quanto (câmbio, vol, correlação, ajuste do drift no strike, forward, r USD e
  q no prazo) e DV01 por moeda (DI pré e juros em USD).
- **Notebook 12:** widget `ativo` (`ibov` ou `spx`) e `pasta_dados` (a pasta `data` do Git folder de produção, só
  leitura).
- **Testes de referência independente:** as opções do COE batem com a fórmula fechada do Quanto
  (`price_quanto_vanilla`) com o smile de cada strike, e com um Monte Carlo conjunto do SPX e do câmbio na medida do
  dólar, que não usa o ajuste −ρσσ (ele sai da covariância), dentro de 4 erros-padrão.

Rodada no Databricks em 30/11 (pasta de teste no `e5f7b4d`; SPX de 27/11, aprovado com 1 ressalva; Quanto do 09 de
27/11; SPRD de 27/11; custos e reservas de 4%, spread do emissor de 100 bp, 100% de proteção, margem alvo de 2%):
- Entradas: SPX 7.296,47; câmbio 5,543; vol do câmbio 12,30%; correlação −0,248 (ajuste do drift +0,63% a.a.); 44
  vencimentos na regra da vol. A curva DI longa vai a 3.504 DU (43 vértices) e difere da do 01 em −5e-11 nos vértices
  de até 230 DU.
- O vencimento mais longo que cobre o strike e o cap de 120% é o de 384 DU (junho de 2028, 1,55 ano). Os longos do
  SPX são de junho e dezembro, e dezembro de 2028 passa do corte de 730 dias do 07.
- 384 DU, sem cap: título 81,18%, opções 12,21% com participação de 100%, margem 2,61%. Participação para 2%: 104,98%.
- 384 DU, cap de 20%: opções 8,86% com participação de 100%, margem 5,96%. Participação para 2%: 144,62%.
- 756 DU (3 anos), sem cap: título 66,11%, opções 17,30%, margem 12,59%. Participação para 2%: 161,21%. A vol passa
  do último vencimento (384 DU) e fica plana em T, com aviso (reserva de modelo, etapa C5).
- Conferências: título, preço da call Quanto, delta e vega batem com a conta à mão; o vega inclui o efeito da vol
  no ajuste Quanto. O DV01 em BRL das opções é igual nas rodadas 1 e 2 (mesmo valor de opções, e o juro em reais só
  desconta no Quanto). O DV01 por vértice soma o paralelo.
- Detalhe: no vencimento de 384 DU, a regra diz "depois do último vencimento", porque o SPX de junho liquida na
  abertura (T de 566,73 dias) e o COE vence no fim do mesmo dia (567 dias). A vol é a do vencimento; só o rótulo
  engana.

**Conferência com os DIEs públicos** (30/11/2026). Cinco COEs de S&P 500 em reais (sem câmbio) com DIE completo,
precificados no motor (título + opções Quanto, `Participacao` com `quanto="USDBRL"`) no mercado da data de cada um. A
"sobra" é 100% − título − opções: o que o emissor tem para distribuição, custos operacionais, reservas e margem. No
nosso caso base ela é de 6% (4% de custos e reservas + 2% de margem).

| | Emissor, data do DIE | Termos | DU | DI pré | Título | Opções | Sobra | Sobra por ano |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Santander, 12/09/2022 | 100% + 120% da alta, 3 anos | 743 | 11,50% | 70,66% | 18,70% | 10,6% (9,3 a 12,0) | 3,6% |
| B | Santander, 01/08/2023 | 100% + 110% da alta do S&P 500 ESG, 3 anos | 744 | 10,10% | 73,29% | 17,12% | 9,6% (8,3 a 10,9) | 3,3% |
| C | Santander, 05/07/2022 | máx(152,71%, S&P final/inicial), 5 anos | 1.238 | 12,64% | 81,48% | 3,00% | 15,5% (14,5 a 16,4) | 3,2% |
| D | Santander, 20/02/2025 | máx(166%, S&P final/inicial), 5 anos | 1.231 | 14,36% | 82,61% | 1,69% | 15,7% (14,9 a 16,4) | 3,2% |
| E | BNP, 06/12/2024 | 100% + máx(40%, \|variação\|), 4 anos | 993 | 14,48% | 79,41% | 5,15% | 15,5% (14,0 a 16,8) | 3,9% |

Spread do emissor de 100 bp, como no caso base; entre parênteses, a vol ATMF ±2 pontos.
- **Resultado:** os COEs públicos deixam de 3,2% a 3,9% do nominal por ano de prazo, ou de 10% a 16% no total.
  - Em 1,5 ano (384 DU), os nossos 6% dão 3,9% ao ano, dentro da faixa: passa na conferência.
  - Em 3 anos (756 DU), os mesmos 6% dão 2% ao ano, metade do mercado. Por isso os 161% de participação saem
    generosos. Com 10% de sobra, a participação de 3 anos cairia para cerca de 138%.
  - No mercado de 12/09/2022, a nossa regra (6% de sobra) pagaria cerca de 150% no produto A (140% a 162% na faixa
    de vol). O DIE pagou 120%.
- **Remuneração do distribuidor declarada:** BNP, até 2% ao ano (E, via Ativa) e até 0,75% ao ano (COE de Nasdaq-100
  de 2024, via Itaú Corretora); BTG, até 1% ao ano (3 anos, 2024) e até 2% ao ano (5 anos, 2022), paga na emissão.
  O modelo de DIE do Santander deixa o campo em branco ("[Fee Banco CVM 179]"). No E, o único com as duas
  informações, a distribuição leva até 2% dos 3,9% ao ano; o resto, cerca de 1,9% ao ano, fica com o emissor
  (margem, custo de hedge e reservas).
- **Mercado de cada data:** o DI pré sai do próprio DIE (no Santander, o custo de oportunidade ao ano somado à
  rentabilidade mínima; no BNP, o CDI do período). r USD, dividendos, vol do câmbio (14% a 16%) e correlação (−0,25)
  são aproximações da época. A vol ATMF (18% a 22%) é estimativa, sem superfície histórica; o smile tem a inclinação
  da nossa superfície de 27/11/2026 (−0,32·ln(K/F)/√T, piso de 9%).
- **Limites:** no B, o índice é o S&P 500 ESG, precificado com a vol do SPX. No E, o cupom é "mínimo de 40%", então
  a sobra é um teto. Spread de 0 bp tira de 2 a 4 pontos da sobra (A: 8,8%; D: 12,1%).
- **Consequência:** a política de custos (decisão 3 da seção 8) passou a ser por ano de prazo, em 30/11 (abaixo).

**Custos e margem alvo por ano de prazo** (decisão do usuário em 30/11/2026, depois da conferência com os DIEs):
- `estruturar(..., por_ano=True)`: custos de distribuição, custos operacionais, reservas e margem alvo vêm em
  fração do nominal por ano de prazo. Cada rubrica, paga na emissão, vale a taxa × o prazo em anos (DU/252).
  `custos_no_prazo` faz a conta e valida (cada taxa entre 0% e 100% ao ano; o total no prazo até 100%). Sem
  `por_ano`, os valores continuam na emissão, como antes. O preço de emissão é sempre na emissão.
- A `Decomposicao` guarda o prazo e dá a `margem_ao_ano`. O relatório mostra as duas formas (taxa ao ano e valor
  na emissão), o alvo do solver como "1,5% a.a. × 1,5238 ano = 2,29%" e a margem por ano de prazo depois de cada
  cascata. JSON no schema 5 (`custos.base`, `*_ao_ano`, `prazo_anos`; `decomposicao.margem_ao_ano`).
- Notebook 12: os widgets passam a `custo_distribuicao_aa`, `custo_operacional_aa`, `reservas_aa` e
  `margem_alvo_aa`. Padrões: distribuição 1,5%, operacional 0,25%, reservas 0,25% e margem 1,5%, todos ao ano.
  Somam 3,5% ao ano, dentro dos 3,2% a 3,9% dos DIEs. A parte do emissor (2% ao ano) fica perto da do produto E
  (cerca de 1,9%).
- Efeito esperado nas rodadas de 30/11 (a participação é linear; contas sobre os números gravados):
  - S&P 500 em reais, 384 DU (1,52 ano, sobra de 5,33%): sem cap, a participação vai de 104,98% para cerca de
    110%; com cap de 20%, de 144,62% para cerca de 152%;
  - S&P 500 em reais, 756 DU (3 anos, sobra de 10,5%): de 161,21% para cerca de 135%;
  - Ibovespa, 91 DU (0,36 ano, sobra de 1,26% em vez de 6%): com cap de 20%, a participação possível passa de
    zero para cerca de 62%.
- Um custo fixo por emissão (registro, estruturação) fica de fora por ora. Se aparecer, entra como uma rubrica a
  mais na emissão.

Rodada no Databricks em 30/11 (pasta de teste no `ba30a8e`; as mesmas rodadas de mercado de 27/11 das rodadas da
manhã, fixadas nos widgets; padrões de 1,5% + 0,25% + 0,25% de custos e 1,5% de margem, ao ano). Seis rodadas, todas
SUCCESS, e o solver resolveu em todas:

| Rodada | Prazo | Título | Opções (100%) | Resolvido | Com 6% fixos |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SPX sem cap | 384 DU | 81,18% | 12,21% | participação 110,44% | 104,98% |
| SPX cap de 20% | 384 DU | 81,18% | 8,86% | participação 152,14% | 144,62% |
| SPX sem cap | 756 DU | 66,11% | 17,30% | participação 135,20% | 161,21% |
| IBOV cap de 20% | 91 DU | 95,16% | 5,74% | participação 62,26% | inviável |
| IBOV sem cap | 91 DU | 95,16% | 6,81% | participação 52,48% | inviável |
| IBOV cap de 20% | 91 DU | 95,16% | 5,74% | proteção 97,73% | 92,75% (2% de margem) |

- Título e opções idênticos aos da manhã: a mudança só mexeu em custos e margem. A participação bate com a conta
  (1 − título − 3,5% × prazo) / opções, com diferença abaixo de 0,001 ponto percentual; a margem por ano de prazo
  sai 1,50% nas seis.
- Na regra por ano, o produto A dos DIEs (Santander, 3 anos, 12/09/2022) sairia com participação de cerca de 122%
  (114% a 132% na faixa de vol); o DIE pagou 120%. O B (S&P 500 ESG, 01/08/2023) sairia com 105% (98% a 114%); o DIE
  pagou 110%.
- Sensibilidade da margem (por R$ 1 milhão): no SPX de 384 DU sem cap, 1 ponto de vol vale 0,47% do nominal, ou 21%
  da margem, e as reservas (0,38%) cobrem 0,8 ponto; com cap de 20%, o vega cai para 0,04% por ponto. Em 756 DU, 1
  ponto vale 0,69%, com a vol plana além de 384 DU. A política de reservas deve olhar o vega (fase B e C5).
- Avisos novos: no SPX, a call perde a convexidade em 5 trechos do vencimento de 384 DU (só reportado; a limpeza
  só garante a monotonicidade).
- Histórico (Parte 5 do prompt): 13 estruturações desde 27/11 (schemas 1, 3, 4 e 5) e 11 validações desde 24/11,
  todas aprovadas para risco, com 0 FAIL (IBOV de 6 a 8 WARN; SPX de 0 a 1).
- Fontes: DIEs do Santander e do BNP e lâminas do BTG, públicos nos sites dos emissores. O script e os textos
  extraídos estão em `_guiaClaude/` (fora do Git).

Proposta original:
- **O caso:** capital protegido de 100% com participação no Ibovespa e cap, ou seja, título + call spread.
- **Por que este:** é o mais simples, tem fórmula fechada e exercita título, opções, margem e solver.
- **Problema conhecido:** o book de opções do Ibovespa é raso e curto, enquanto COEs costumam ter de 1 a 5 anos.
  Além do último vencimento confiável, a vol sai de extrapolação, com reserva de modelo (etapa C5). Por isso o
  primeiro caso:
  - tem prazo dentro da superfície confiável;
  - ou usa o S&P 500 em reais, que tem vencimentos longos.
- **Conferência:** a margem implícita deve ter a mesma ordem de grandeza da de COEs parecidos, segundo os DIEs
  públicos (Documento de Informações Essenciais).

**A7. Página "Estruturação de COE" no dashboard (mínima)** (implementada em 30/11/2026, em produção desde 01/12/2026)
- Formulário do termsheet.
- Decomposição em cascata: 100% = título + opções + custos + reservas + margem.
- Solver na tela.

Implementação de 30/11 (`dashboard/coe_tela.py`, item "Estruturação de COE" no combo de instrumentos):
- **Mercado igual ao do notebook 12.** A última rodada aprovada do Ibovespa ou do S&P 500 em reais, com as mesmas
  exigências. Para o app ler o Workspace pelo SDK, a pasta virou um protocolo no motor (`Pasta`: `nomes`, `ler`,
  `caminho`; `PastaLocal` para os notebooks). `ultima_rodada_aprovada` e `insumos_quanto` aceitam os dois, e o SPRD
  pode vir em memória. Os notebooks não mudam.
- **Cópia do motor no app:** `produtos/`, `coe/`, `di_curve/` e `results_bundle.py` em `dashboard/ibov_barrier/`,
  com um teste que exige a cópia igual à do `src`. O app ganhou `exchange-calendars==4.13.2` e `lxml` no
  `requirements.txt`, e `DADOS_BASE_PATH` (a pasta `data` da produção, para o SPRD) no `app.yaml`.
- **Tela:** termsheet, custos e margem por ano de prazo (padrões do notebook 12), spread, preço de emissão e
  solver num formulário; margem na emissão e ao ano, cascata, payoff, tabela digitado x resolvido, vols com a regra,
  Quanto, gregas por perna, cobertura, avisos, e o relatório e o JSON do notebook 12 para baixar.
- **Testes:** 18 novos (538 no total). No AppTest, o solver da tela dá o mesmo número que o `estruturar` do motor
  nos dois ativos. Os 55 testes do dashboard passam também no Streamlit 1.38, o do Databricks Apps.
- **Deploy (01/12/2026):**
  - App de teste `coe-preview`, publicado da pasta de teste em 30/11. Com os arquivos de 27/11, o código da página,
    lendo as pastas pelo SDK como o app lê, deu os mesmos seis números do notebook 12 (diferença zero).
  - No navegador, em 01/12, o Ibovespa abriu no mercado de 30/11 (71 DU, participação de 46,87% para 1,5% a.a.) e o
    S&P 500 em reais no de 27/11 (384 DU, 152,14%), e o relatório baixou.
  - Merge do M3 no `main` (`b6f47ef`) e Pull da pasta Git de produção.
  - Leitura (`CAN_READ`) para o service principal do app de produção na pasta Git de produção, onde fica o SPRD. No
    Databricks, a permissão de uma pasta Git vale para ela inteira.
  - Deploy do `dashboard-renda-fixa` às 09h09. Na produção, os dois ativos abriram com os mesmos números, e o
    relatório do S&P 500 em reais baixou igual. O `coe-preview` foi apagado, e as permissões dele saíram junto.
- **Melhorias de 01/12/2026** (vistas na conferência da produção):
  - **Cascata:** o título ocupa de 80% a 97% da escala, e os itens pequenos ficavam ilegíveis. Agora o gráfico
    mostra o orçamento além do título, em barras deitadas: emissão menos título, opções, custos, reservas e margem.
    O título fica no cartão, no eixo e na tabela.
  - **Prazo padrão:** continua o vencimento mais longo com pelo menos 3 pontos, mas muda com a liquidez do dia (no
    Ibovespa, 91 DU em 27/11 e 71 DU em 30/11, porque o vencimento de 90 DU ficou com 1 ponto). Uma nota abaixo
    do campo diz o padrão de hoje e quais vencimentos mais longos ficaram fora.
  - **Relatório:** a cobertura mostra a data de cada vencimento. Vencimentos americanos em dias sem pregão na B3
    (24/12 e 31/12) têm o mesmo DU do dia anterior, e a data os separa. A regra da vol só diz "depois do último
    vencimento" a partir de 1 dia além dele: o S&P 500 vence de manhã, horas antes do fim do prazo do COE.

**Pronto quando:** o primeiro caso roda de ponta a ponta no notebook e no app, os testes estão verdes e a
decomposição foi conferida.

### Fase B: risco por reprecificação sobre a interface

**B0. Leitor do histórico (`tabelas.py`)**
- Converte RESULTS, VALIDATION e RISK em tabelas pandas, com as chaves `run_id`, `market` e `market_date`.
- Serve para calibrar os fatores do B2.
- Não exige catálogo nem warehouse. Na fase F, as tabelas Delta só gravam o que ele já monta.
- **Implementado em 01/12/2026** (`risco/tabelas.py`, 10 testes):
  - `ler_historico(pasta)` lê a pasta de resultados pelo protocolo `Pasta` e devolve quatro tabelas, todas com
    `run_id`, `mercado` ("ibov", "spx", "quanto") e `market_date`: `execucoes` (uma linha por RESULTS, com a
    validação, o SHA-256 conferido, aprovada ou não e o motivo, e o RISK do 03), `superficie`, `curva` e `quanto`.
  - As regras de aprovação são as do `ultima_rodada_aprovada`. O Quanto não tem validação própria e conta como
    aprovado.
  - `diario(h, mercado)` fica com uma rodada aprovada por pregão, a mais nova (a esteira e o job das 08h repetem o
    pregão).
  - Um arquivo ilegível vai para `erros`, sem derrubar a leitura.
  - **Na pasta real (Genie, 01/12):** nenhum erro de leitura.
    - Ibovespa: 119 execuções, 98 aprovadas, **80 pregões** de 03/08 a 30/11/2026.
    - S&P 500: 7 execuções, 6 aprovadas, 4 pregões (23/11 a 30/11).
    - Quanto: 7 execuções, 5 pregões (20/11 a 30/11).
    - As 21 reprovadas do Ibovespa: sem validação, RESULTS no schema 1, ou data de mercado divergente.
    - Para o B2: o Ibovespa já tem série para calibrar; o S&P 500 e o câmbio usam o histórico do notebook 09.

**B1. VaR e ES por reprecificação completa**
- `risco/cenarios.py` gera os cenários dos fatores.
- `risco/var.py` aplica os cenários a qualquer `Produto` ou carteira, com P&L = V(estado chocado) − V(estado base),
  sem aproximação de Taylor.
- **Como avaliar:**
  - produtos com fórmula fechada: avaliação direta e vetorizada;
  - produtos de Monte Carlo: grade e interpolação PCHIP, com os mesmos números aleatórios.
- **Toque da barreira dentro do horizonte.** A ponte browniana dá, para uma barreira de baixa,

  $$P(\text{toque} \mid S_0, S_1) = \exp\!\left(-\frac{2\,\ln(S_0/H)\,\ln(S_1/H)}{\sigma^2 h}\right).$$

  Cada cenário sorteia o toque com essa probabilidade. Se houver toque, a perda é o valor da opção menos o rebate.
- **Notebook 03:** ganha o widget `metodo_var`, com padrão `delta_gamma` até a validação. Os campos novos do RISK são
  aditivos.
- **Testes:**
  - **Vanilla com resposta exata.** A call é crescente no spot, então o VaR de 99% é $V_0 - V(S_{1\%})$. A simulação
    tem de bater com esse valor dentro do erro do quantil.
  - **Longe da barreira:** reprecificação e delta-gamma ficam próximas.
  - **ES ≥ VaR** e reprodutibilidade com a mesma seed.
- **Implementado em 01/12/2026** (`risco/cenarios.py` e `risco/var.py`, 14 testes):
  - `cenarios_spot` sorteia os mesmos spots do delta-gamma do 03 (`default_rng(seed)`, uma normal por cenário). O
    `var_delta_gamma` daqui repete o VaR do `risk.delta_gamma_var_es` número a número.
  - `var_reprecificacao` avalia qualquer `Produto`: direto e vetorial nos de fórmula fechada (vanilla, COE de
    participação, Quanto); numa grade de 21 spots com PCHIP nos de Monte Carlo (com 41 pontos, o VaR muda 0,014%).
  - Toque da barreira dentro do horizonte pela ponte browniana: knock-out tocado vale o rebate; knock-in tocado, a
    vanilla. Integrada nos cenários, a probabilidade dá a fórmula fechada do primeiro toque. Numa carteira com
    barreira e nos toques, `NotImplementedError` (fase C).
  - `comparar` e `var_contrato_referencia` põem os dois métodos lado a lado. O notebook 03 ganhou o widget
    `metodo_var` (padrão `delta_gamma`) e grava os dois em `var_comparacao` no RISK, além do `metrics` de sempre.
- **Descoberta: o gamma de Monte Carlo do 03 é ruído.** O `pricing.greeks` usa um choque de 0,1% do spot. Na call
  down-and-out de referência (spot 178.348, strike 155.000, barreira 140.000, 6 meses, vol 22,23%), o gamma sai
  −3,4e-5 com 200 mil caminhos e +3,5e-5 com 20 mil; o analítico (Reiner-Rubinstein) é +4,2e-6. O VaR de 99%:
  - exato (V_0 − V(S_1%), analítico): 5.258;
  - reprecificação completa: 5.250 (−0,2%);
  - delta-gamma do 03, com o gamma de MC: 5.895 (+12%).

  O VaR publicado hoje fica uns 12% acima do correto. A reprecificação corrige; o gamma de MC do 03 entra no B3.
- **Na pasta real (Genie, 01/12, pregão de 30/11, 200 mil caminhos e 252 passos):** VaR de 99% em 1 dia da call
  down-and-out de referência.

  | | Ibovespa | S&P 500 |
  | :--- | ---: | ---: |
  | exato (analítico) | 5.258,51 | 162,46 |
  | reprecificação (B1) | 5.258,64 (+0,003%) | 162,11 (−0,22%) |
  | delta-gamma com o gamma de 1% (B3) | 5.295,91 (+0,71%) | 162,89 (+0,26%) |
  | delta-gamma publicado (gamma de 0,1%) | 5.855,12 (+11,3%) | 171,27 (+5,4%) |
  | gamma: publicado / 1% / analítico | −3,06e-5 / +2,92e-6 / +4,22e-6 | −8,45e-5 / +2,39e-4 / +2,30e-4 |

  - O delta-gamma recalculado nos cenários do B1 repetiu o publicado nos dois ativos: a comparação é cenário a cenário.
  - A reprecificação leva uns 60 segundos por ativo no 03.
  - No 03, uma falha na reprecificação não derruba o RISK com o padrão `delta_gamma`: o erro vai para
    `var_comparacao`. Com `reprecificacao`, o notebook para.
  - **Decisão de 01/12:** ficam os dois VaR. O principal (`metrics`) segue o delta-gamma, agora com o gamma de 1%;
    a reprecificação sai ao lado todo dia. O app mostra os dois em Risco & Gregas, com a diferença e um aviso acima
    de 5%. A troca do principal fica para quando o histórico das diferenças pedir.

**B2. Fatores de risco**

| Fator | Choque | Calibração inicial |
| :--- | :--- | :--- |
| Spot, por subjacente | log-retorno | Ibovespa: série longa do índice (fonte a definir). S&P 500: `spx_fechamentos.parquet` do notebook 09 |
| Vol | deslocamento paralelo, depois por prazo | vol ATM do histórico (curto); até haver histórico, um beta da vol contra o spot |
| Curva DI | choque por vértice (`bump_key`); depois PCA (`pca_decomposition`) | histórico da curva (B3/ANBIMA) |
| Spread do emissor | deslocamento em bp | entrada manual no início |
| Câmbio | log-retorno do USDBRL | PTAX (`ptax.parquet` do notebook 09) |

- **Covariância:** EWMA diária com λ = 0,94 (RiskMetrics).
- **Relatório:** VaR por fator, VaR conjunto e efeito da diversificação.
- **Primeira parte implementada em 01/12/2026** (Ibovespa; `risco/fatores.py`, 10 testes):
  - Séries diárias do próprio histórico (B0, uma rodada aprovada por pregão), com o mercado de cada dia remontado
    por `estado_ibov`:
    - `spot`;
    - `vol` ATM no forward a 63 DU, pela regra da vol do COE;
    - `taxa` DI pré efetiva a 126 DU.
  - Variações diárias: log-retorno do spot, vol em decimal e taxa em bp. Entre pregões que distam n dias úteis (dia
    sem rodada aprovada), a variação entra dividida por √n.
  - Dado ruim não para a análise: uma data de mercado fora do calendário da B3 sai da série
    (`attrs["fora_do_calendario"]`), e um pregão cujo mercado não se remonta também (`attrs["descartadas"]`, com o
    motivo). Na pasta real, as rodadas de 21 a 24/09/2026 têm a curva com menos de 2 vértices válidos.
  - `covariancia_ewma` (λ = 0,94, começando pela covariância das 10 primeiras variações); `cenarios_fatores` sorteia
    a normal multivariada no horizonte.
  - `var_fatores` reprecifica o COE com cada fator sozinho e com os três juntos: o spot por `com_spot`, a vol por
    deslocamento paralelo e a taxa por `CurvaChocada` (deslocamento paralelo da taxa zero, aceita vetor de cenários).
    A saída traz o VaR e o ES por fator, a soma dos isolados, o conjunto e a diversificação.
  - Só fórmula fechada por enquanto (o COE de participação). Faltam o S&P 500 e o câmbio (séries do notebook 09), o
    spread do emissor e os choques de vol e de curva por prazo.
  - **Na pasta real (Genie, 01/12):** 76 pregões (03/08 a 30/11/2026; as 4 rodadas de 21 a 24/09 descartadas). Os
    desvios EWMA saíram 2 a 3 vezes acima dos robustos (spot 2,59% contra 1,09% ao dia; DI 14,4 contra 3,5 bp), puxados
    por choques reais das eleições de 2026, confirmados pelo usuário: 05/10 (Ibovespa +7,4%, DI −33 bp, vol −3,1 pontos,
    depois do 1º turno), 26/10 (Ibovespa −14,9%, DI +89 bp, vol −5,6 pontos, depois do 2º turno) e 26/11 (Ibovespa
    +5,9%). A vol cai depois do evento resolvido. VaR conjunto do COE de 30/11 (71 DU, cap 20%, participação 46,87%):
    1,38% do nominal; diversificação −16%.
  - **Decisão de 01/12:** os choques de evento ficam. Três visões:
    - EWMA, a principal;
    - "tempos normais": `covariancia_ewma(..., aparar=5)` corta as variações em ±5 desvios robustos, e `eventos`
      lista os dias cortados;
    - cenários históricos: `pnl_historico` aplica cada variação real ao produto de hoje, com reprecificação
      completa.
  - **As três visões na pasta real (Genie, 02/12; 77 pregões até 01/12, 76 variações).** COE de hoje: participação
    64,66% na alta, cap 20%, 108 DU, nominal de 1 milhão. VaR e ES de 99% em 1 dia:

    | | spot | vol | taxa | conjunto | % do nominal | diversificação |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
    | EWMA | 16.263 | 1.972 | 831 | 17.096 | 1,71% | −10% |
    | "tempos normais" (±5 desvios robustos) | 12.060 | 1.973 | 511 | 11.765 | 1,18% | −19% |

    - Desvios diários, EWMA e "tempos normais": spot 2,56% e 1,84%, vol 2,05 e 2,05 pontos, DI 14,0 e 8,6 bp. A visão
      aparada fica 31% abaixo da EWMA, e não na metade: o choque de 26/11 (+5,9%) tem só 3 pregões, pesa muito na
      EWMA e mal é cortado (5,9% → 5,5%).
    - Correlações "tempos normais": spot x vol −0,30, spot x DI −0,37, vol x DI −0,16. Os sinais são os esperados.
    - Dias de evento (> 5 desvios robustos): 05/10, 26/10 e 26/11 (os três confirmados), mais 27/10 (DI −21 bp, a
      devolução de parte do dia anterior) e 19/11 (DI +22 bp). 7 variações cortadas, nenhuma de vol.
    - **Cenários históricos:** o pior dia (26/10) custaria 4,02% do nominal ao COE de hoje; o segundo pior (28/10),
      só 0,68%. A queda de 15% leva a participação para longe do dinheiro: perde-se o valor das opções (o título
      protegido não depende do Ibovespa), mais o efeito da alta de 89 bp na taxa. A conta linear (participação ×
      queda) daria uns 10%: é a convexidade que a reprecificação captura. Os melhores: 05/10 (+2,63%) e 26/11
      (+2,14%).
    - Com 76 dias, o quantil de 1% fica entre o pior e o segundo pior cenário: a lista histórica é teste de estresse,
      não VaR.
  - **Prazo da vol (decisão de 02/12): fica 63 DU.** Variações diárias da vol ATM:

    | prazo | desvio amostral | desvio robusto | autocorrelação de 1 dia | vol média |
    | ---: | ---: | ---: | ---: | ---: |
    | 21 DU | 3,33 pontos | 1,88 | −0,14 | 24,85% |
    | 42 DU | 2,26 | 1,60 | −0,02 | 24,61% |
    | 63 DU | 1,79 | 1,36 | −0,18 | 23,72% |

    - Nenhuma autocorrelação passa de 1,6 erro-padrão (1/√76 ≈ 0,115): não há sinal de ruído de medida em nenhum
      prazo. Ruído puro daria perto de −0,5.
    - O desvio cai com o prazo como T^−0,3 (1,88 → 1,36 de 21 para 63 DU), a queda típica da vol da vol no mercado.
    - 63 DU tem o menor desvio e é o mais perto dos prazos de COE (71 a 108 DU), onde está a vega. A ida e volta de
      25 a 30/11 (20,1% → 14,3% → 20,3%) fica como ponto a conferir.
- **Segunda parte implementada em 02/12/2026** (S&P 500 em reais, câmbio e spread do emissor;
  `test_risco_fatores_spx.py`, 8 testes):
  - **Fatores genéricos.** `TIPOS` diz como cada fator varia: `spot` e `cambio` em log-retorno, `vol` em decimal,
    `taxa` e `spread` em bp. `variacoes`, `eventos`, `covariancia_ewma` e `pnl_historico` usam as colunas que
    encontram. O Ibovespa segue igual.
  - **Séries do S&P 500 em reais:**
    - `fechamentos_spx_cambio` junta os fechamentos do S&P 500 e a PTAX do notebook 09 (`spx_fechamentos.parquet`
      e `ptax.parquet`, cerca de 2 anos) nas datas que os dois têm;
    - `vol_atm_no_prazo` tira a vol ATM num prazo fixo (63 DU) das vols por vencimento: o ponto mais perto do
      dinheiro e a variância total linear em T. Serve à superfície do 07 no histórico (desde 23/11) e ao painel do
      notebook 08 (desde 03/08), que tem a vol ATM por vencimento;
    - a taxa é a mesma DI do Ibovespa.
  - **Fatores de premissa.** `com_premissa` acrescenta à covariância um fator sem série: y = β·x + ε, com β =
    ρ·σ_y/σ_x. A parte histórica não muda, e a matriz segue positiva definida. Usos:
    - o spread do emissor (premissa de 1 bp por dia, sem correlação);
    - a vol do S&P 500 enquanto a série tiver menos de 40 variações (premissa de 0,8 ponto por dia, correlação de
      −0,7 com o spot).
  - **Cenários.** `cenarios_fatores` aceita o câmbio (`par`, `cambio`). `var_fatores` e `pnl_historico` chocam o
    câmbio por `com_cambio` e o spread por `com_spread`. No COE Quanto, o fator câmbio dá zero: o câmbio é fixo no
    contrato (o risco do câmbio fica na vega do câmbio e na correlação, do B3).
  - **Cenários históricos longos:** as variações de spot e câmbio dos 2 anos do notebook 09 aplicadas ao COE de
    hoje.
  - **Limitações:**
    - o fechamento do S&P 500 (17h ou 18h de Brasília) e a PTAX (13h) não são simultâneos, então a correlação
      diária sai menor em módulo que a semanal;
    - num feriado só nos EUA, a variação entre pregões entra dividida pela raiz dos DU da B3, e o S&P 500 andou um
      pregão a menos;
    - choques de vol e de curva por prazo (ou PCA) ficam para a terceira parte.
  - **Na pasta real (Genie, 02/12):**
    - **Fontes:**
      - S&P 500 x PTAX: 496 datas, de 18/11/2024 a 30/11/2026;
      - painel do notebook 08: 80 pregões (03/08 a 23/11);
      - histórico do 07: 4 pregões (23/11 a 30/11).

      Em 23/11, que está nas duas fontes, a vol ATM de 63 DU deu 19,84% nas duas: a junção é exata. São 73
      variações conjuntas, com a vol do histórico (sem premissa).
    - **Dias de evento:**
      - 05/10: câmbio −4,7% e DI −33 bp;
      - 26/10: câmbio +8,8% e DI +89 bp;
      - 27/10: DI −21 bp;
      - 05/11: S&P 500 −4,45% e vol +5,4 pontos;
      - 19/11: S&P 500 −2,0%, vol +2,7, câmbio +1,35% e DI +22 bp. Foi um dia de aversão a risco global, o que
        explica o DI de 19/11;
      - 27/11: câmbio −4,2% por dia em 2 DU, a queda do dólar de 26 e 27/11 (o 26/11 foi feriado nos EUA).
    - **Desvios EWMA:** spot 1,21%, câmbio 1,81%, vol 1,40 ponto, DI 15,1 bp. Correlações: spot x vol −0,95 e
      câmbio x DI +0,80.
    - **COE do S&P 500 em reais** (mercado de 30/11, participação 112,2%, cap 20%, 252 DU). VaR de 99% em 1 dia,
      EWMA:
      - por fator: spot 12.710, vol 5.087, DI 2.977, spread 178 e câmbio 0 (Quanto);
      - conjunto: 9.228 (0,92% do nominal), contra 20.952 da soma dos isolados, uma diversificação de −56%;
      - "tempos normais": 9.242.
    - **Cenários históricos:**
      - conjuntos: o pior é 05/11 (−1,07% do nominal); 26/10 custa só 0,46%, porque só o DI pesa;
      - longos, só spot e câmbio: o pior é 04/04/2025 (S&P 500 −6,2%, −2,67% do nominal), e o melhor, 09/04/2025
        (+9,1%, +4,14%). São os dias da crise das tarifas de abril de 2025. Os retornos batem com a história, o que
        valida a série do notebook 09.
    - **Ibovespa com o spread do emissor:** o spread soma 82 (0,01% do nominal); o conjunto fica em 17.072.
    - **Vol do Ibovespa em 26/11:** caiu nos três prazos (21 DU 16,50%, 42 DU 13,74%, 63 DU 14,28%) e voltou em
      27 e 30/11. Foi um movimento da superfície inteira, e não da interpolação a 63 DU.
  - **Correção (02/12): a vol a strike fixo.** A diversificação de −56% vem da correlação −0,95 entre o spot e a vol
    ATM, num COE comprado em vega: quando o spot cai, a vol sobe e compensa. Mas a superfície do motor é "sticky
    strike". A variação da vol ATM inclui o rolamento do skew, ou seja, o ATM andando pelo sorriso junto com o spot
    (≈ s·Δln S, com s = ∂σ/∂ln K no ATM). Nos strikes do produto, esse rolamento não acontece, e aplicá-lo como
    deslocamento paralelo superestima a compensação.
    - `series_diarias` passa a guardar a inclinação s do sorriso no ATM (diferença central de ±2% em ln K, pela
      regra da vol do COE).
    - `inclinacao_no_prazo` tira s da superfície do 07 (reta da vol contra k em ±2%, interpolada em T).
    - Com a coluna `inclinacao`, `variacoes` usa a vol a strike fixo, ΔATM − s·Δln S. No teste, ela bate com a vol
      de hoje no forward de ontem menos a vol de ontem.
    - No S&P 500, o painel do 08 só tem a vol ATM. Os pregões sem superfície do 07 usam a mediana de s, uma
      aproximação de skew constante.
  - **Na pasta real (Genie, 02/12, commit `c4d3614`, inclinação diária):**
    - **S&P 500:** s ficou entre −0,62 e −0,71 nos 5 pregões com superfície do 07. O rolamento do skew explicava
      três quartos da relação entre spot e vol:

      | vol do S&P 500 | desvio | correlação com o spot | beta por 1% do spot |
      | :--- | ---: | ---: | ---: |
      | ATM | 0,95 ponto | −0,87 | −0,89 ponto |
      | strike fixo | 0,52 ponto | −0,39 | −0,22 ponto |

      No COE (mercado de 01/12, participação 114,32%, 252 DU), com EWMA:
      - VaR conjunto de 11.874 (1,19% do nominal), contra 9.203 (0,92%) com a vol ATM;
      - diversificação de −36%, contra −57%;
      - vol sozinha: 2.398, contra 5.516;
      - "tempos normais": 11.418 (1,14%);
      - pior cenário histórico: 05/11 (−1,54%).
    - **Ibovespa:** a inclinação diária ficou entre −1,52 e +0,87, com mediana −0,13. É ruído da superfície rala a
      63 DU. Com ela:
      - em 26/11 (+5,9%), s = −1,52 deu um rolamento de 9 pontos, e a vol a strike fixo subiu 3,2 pontos num dia de
        alta forte;
      - a correlação spot x vol ficou +0,51;
      - o VaR conjunto foi a 20.277 (2,03% do nominal), acima da soma dos isolados.
  - **Decisão de 02/12: a inclinação é a mediana da série** (skew constante; `variacoes(..., inclinacao="mediana")`,
    o padrão). A diária fica como opção (`"diaria"`), e a ATM, com `None`. No S&P 500, as duas quase coincidem; no
    Ibovespa, a mediana tira o ruído e o efeito de amplificação nos dias de choque.
  - **Com a mediana, na pasta real (Genie, 02/12, commit `dc2d3f6`).** VaR de 99% em 1 dia, EWMA:

    | COE | vol ATM | vol a strike fixo (mediana) | "tempos normais" (mediana) | pior cenário histórico |
    | :--- | ---: | ---: | ---: | :--- |
    | Ibovespa (64,66%, 108 DU; s = −0,13) | 17.072 (1,71%) | 17.718 (1,77%) | 12.269 (1,23%) | 26/10: −4,18% |
    | S&P 500 (114,32%, 252 DU; s = −0,67) | 9.203 (0,92%) | 11.883 (1,19%) | 11.421 (1,14%) | 05/11: −1,54% |

    - Ibovespa: a vol a strike fixo variou −2,1 pontos em 05/10, −7,5 em 26/10 e −5,1 em 26/11. Pela ATM, tinham
      sido −3,1, −5,7 e −5,8.
    - O VaR conjunto volta a ficar abaixo da soma dos isolados (diversificação de −7%).
    - **O B2 fica assim:** os fatores paralelos (spot, vol a strike fixo a 63 DU, DI a 126 DU, câmbio e spread),
      EWMA e "tempos normais", e os cenários históricos.
    - Ficam para depois:
      - os choques de vol e de curva por prazo (ou PCA);
      - a taxa no prazo de cada produto.

**B3. Gregas do COE**
- Delta, gamma, vega por prazo, theta, DV01 por vértice, sensibilidade ao spread do emissor (CS01) e delta de
  câmbio.
- Saem por diferenças finitas sobre a interface.
- **Teste:** a soma dos DV01 por vértice bate com o DV01 paralelo.
- **Implementado em 01/12/2026** (6 testes novos):
  - **Gamma do notebook 03 corrigido:** o `pricing.greeks` passou a usar um choque de 1% do spot no gamma (o delta
    segue com 0,1%). Na call down-and-out de referência, com 200 mil caminhos, o gamma vai de −3,4e-5 para +4,8e-6
    (analítico +4,2e-6), e o VaR delta-gamma fica a 1,5% do exato, contra 12% antes.
  - **Vega por vencimento:** `SuperficieVol.com_choque_no_vencimento` desloca as vols de um vencimento só, e
    `gregas.vega_por_vencimento` choca um por vez. Num produto europeu, só os vencimentos que a regra usa no prazo
    têm vega. A soma fica perto da vega paralela (no fixture, −66,25 contra −65,59): a vol interpolada não é linear
    nas vols dos vizinhos.
  - **Câmbio:** as gregas ganharam `delta_cambio`, `vega_cambio` (por ponto de vol) e `correlacao` (por +0,01). No
    Quanto com câmbio fixo, o delta do câmbio é zero; com ρ < 0, mais vol do câmbio sobe a call, e mais correlação a
    derruba.
  - **DV01 por vértice:** teste da soma contra o paralelo.
  - **Saída:** o relatório e o JSON do notebook 12 trazem a vega por vencimento e as linhas do câmbio (JSON schema
    6); a página de COE mostra a vega por vencimento nas gregas.

**B4. Explicação diária do P&L**

$$
\Delta V \approx \delta\,\Delta S + \tfrac{1}{2}\,\Gamma\,\Delta S^2 + \nu\,\Delta\sigma + \Theta\,\Delta t
+ \sum_i \mathrm{DV01}_i\,\Delta r_i + \mathrm{CS01}\,\Delta s + \delta_X\,\Delta X + \varepsilon
$$

- O resíduo $\varepsilon$ é um controle de qualidade. Um resíduo grande indica uma grega errada ou um fator de
  mercado fora do modelo.
- **Teste:** em movimentos pequenos, o resíduo tende a zero.
- **Implementado em 02/12/2026** (`risco/explicacao.py`; `test_risco_explicacao.py`, 6 testes):
  - **P&L real.** `explicar_pnl` reprecifica o produto de ontem nos dois mercados: V(hoje, com os DU andados) −
    V(ontem).
  - **Fatores medidos entre os dois dias**, no prazo que falta ao produto (o rolamento ao longo do prazo fica no
    theta):
    - ΔS;
    - Δσ, a vol a strike fixo no forward de ontem;
    - Δr, a taxa no prazo do produto, na convenção do `deslocar` da curva;
    - Δs, o spread; ΔX, o câmbio.
  - **Três explicações, três resíduos:**
    - **Taylor**, pelas gregas de ontem. O `residuo_taylor` é o erro das gregas mais os termos cruzados;
    - **por fator**, cada fator sozinho por reprecificação. O `residuo_por_fator` são os termos cruzados mais a
      forma;
    - **fatores juntos.** O `residuo_forma` é a mudança de forma da superfície e da curva que os fatores paralelos
      não veem.
  - **Na série.** `explicar_serie` aplica isso a pregões seguidos, com um produto emitido em cada "ontem", e
    `resumo_explicacao` mede cada resíduo: média, fração do P&L, variância explicada e o maior.
  - **Testes:**
    - num mercado plano, os fatores juntos refazem o mercado de hoje (`residuo_forma` = 0);
    - com metade do movimento, os resíduos caem para menos de 35%;
    - no COE Quanto, o câmbio não explica nada;
    - nos 4 pregões sintéticos, os resíduos ficam de 1% a 3% do P&L.
  - `fatores.estados_diarios` monta o mercado de cada pregão. O `series_diarias` passou a usá-lo.
- **Rodada no histórico real em 02/12/2026** (Genie; Pull de `dc2d3f6` para `0a0a71b`; 33 s). O COE de
  participação emitido a cada dia no spot do dia (108 DU, 64,66%, cap 20%, R$ 1 milhão), em 77 pregões (03/08 a
  01/12; 4 descartados), dá 76 pares, sem erro. Dias de evento: 05/10, 26/10, 27/10, 19/11 e 26/11.

  | Resíduo | Todos: média (R$) | Todos: fração do P&L | Todos: explicado | Sem eventos (71): média (R$) | Sem eventos: fração | Sem eventos: explicado |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Taylor | 2.350 | 49,8% | 84,4% | 2.139 | 59,6% | 60,6% |
  | Por fator | 2.395 | 50,7% | 83,0% | 2.118 | 59,0% | 61,2% |
  | Forma | 2.337 | 49,5% | 83,0% | 2.093 | 58,3% | 61,9% |

  - **Termos médios sem os dias de evento (R$):** P&L 3.589; delta 2.631; vega 501; theta 371; taxa 68; gamma 18;
    spread 0 (constante).
  - **O critério do M5 não passou.** Eu esperava resíduos abaixo de 5% do P&L e mais de 99% da variância explicada.
  - **Leitura:**
    - Os três resíduos são quase iguais, então o problema não está nas gregas nem nos termos cruzados. É um
      componente do mercado que os fatores juntos não reproduzem.
    - Os maiores resíduos vêm em pares de sinal trocado, em dias seguidos:
      - 26/11 +13,2 mil e 27/11 −11,4 mil;
      - 30/11 +6,4 mil e 01/12 −6,2 mil;
      - 15/10 +4,7 mil e 16/10 −4,8 mil.

      É a assinatura de um ruído de nível no mercado de um dia, que volta no dia seguinte.
    - 27/11 é o caso mais limpo. O spot andou −0,13%, a vol −0,89 ponto e a taxa −11,6 bp; as gregas explicam
      −308, e o P&L foi −11.781.
  - **Suspeitos:**
    - **Principal:** o dividend yield q. O 01 o tira do IND futuro contra o spot (q = r − ln(F/S)/T), e nem o B2
      nem o B4 o têm como fator.
      - Neste COE, 1 ponto de q ao ano move o valor em ~1,4 mil (delta × S × T).
      - O resíduo de 27/11 pede ~8 pontos de q.
    - **Secundário:** a vol no strike do cap (120%), que o deslocamento paralelo não vê.
  - **Teste do diagnóstico.** Nos dados sintéticos com ruído de 1% ao ano no q, o diagnóstico reproduz a assinatura:
    - os três resíduos iguais;
    - autocorrelação de −0,5;
    - o q explica 99,8% do `residuo_forma`.
  - **Próximo passo:** um diagnóstico só de leitura, sem Pull. Ele troca cada componente do mercado inteiro (q,
    superfície, curva) e mede quanto do `residuo_forma` cada um explica.
- **Diagnóstico em 02/12/2026** (Genie, sem Pull, 34 s). Cada componente do mercado foi trocado inteiro, de ontem
  para hoje, a partir do estado do theta. A troca de tudo junto refaz o P&L (maior |fecho| = 0,000000 R$).

  | Componente | Todos: média (R$) | Todos: explica | Sem eventos: média (R$) | Sem eventos: explica |
  | :--- | ---: | ---: | ---: | ---: |
  | q (dividendos) | 349 | 11% | 291 | 6% |
  | Forma da superfície | 2.262 | 94% | 2.031 | 98% |
  | Forma da curva | 0 | 0% | 0 | 0% |
  | Os três | 2.333 | 96% | 2.086 | 99,8% |

  - **Errei o suspeito.** O q no prazo de 108 DU varia pouco: mediana de 0,64%, desvio robusto diário de 29 bp; ele
    responde por ~10% do resíduo. O q de prazos de poucos dias pula muito (−6,7% a 3 DU em 26/11), mas isso não
    chega aos 108 DU.
  - **A causa é a forma da superfície, nos strikes do produto.**
    - A vol no cap (120% do spot, 108 DU) volta no dia seguinte: autocorrelação de −0,52.
    - Assinatura: num dia de alta forte, a vol sobe no strike do COE (lado das puts) e cai no cap (lado das calls);
      num dia de queda, o contrário.

      | Dia | Spot | Vol no strike | Vol no cap |
      | :--- | ---: | ---: | ---: |
      | 26/11 | +6,07% | +3,65 | −4,05 |
      | 27/11 (dia seguinte) | −0,13% | −4,33 | +3,95 |
      | 26/10 | −13,88% | −5,50 | +2,43 |
      | 05/10 | +7,70% | | −7,64 |
      | 20/10 | +1,57% | | −3,75 |
  - **Hipótese: preços fora de sincronia.**
    - O 01 usa o mid do fechamento quando o bid e o ask são válidos; senão, o último negócio. Só entram opções com
      pelo menos um negócio no dia.
    - Num dia de movimento forte, um último negócio feito antes do movimento dá, contra o spot do fechamento, vol
      baixa nas calls e alta nas puts, se o dia foi de alta (o contrário, se foi de queda).
  - **Leitura:**
    - A explicação do B4 está certa.
    - O P&L "real" carrega o ruído da marcação da superfície do IBOV nos strikes do produto.
    - A correção é na regra de entrada da superfície. Ela muda o preço do COE, então antes vem um teste.
- **Teste das regras de entrada da superfície** (prompt `PROMPT_GENIE_B4_superficie_2026-12-02.md`, só leitura).
  - **Como funciona:** o mercado de cada pregão é remontado do RESULTS com cinco regras: a atual, só mid,
    negócios ≥ 5, ajuste quadrático por vencimento e só mid com o ajuste.
  - **O que compara:**
    - os resíduos do B4;
    - a correlação de Spearman e a distância KS entre o P&L dos fatores e o P&L real (as métricas do teste de
      atribuição de P&L do FRTB);
    - o valor do COE na emissão contra a regra atual;
    - os pontos que fazem a vol do cap nos dias de choque.
- **Resultado do teste das regras em 02/12/2026** (Genie, sem Pull, 54 s, 77 pregões).
  - **Quase não há mid.** 7.816 dos 7.890 pontos são "last" (99%) e só 74 são mid. A mediana é de 2 negócios por
    ponto, e um quarto dos pontos tem 1 negócio só.

    | Regra | Pregões | Fração do P&L (todos) | Spearman | KS | Fração (sem eventos) | COE: diferença média (R$) |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
    | Atual | 77 | 49,5% | 0,850 | 0,079 | 58,3% | 0 |
    | Só mid | 4 | — | — | — | — | — |
    | Negócios ≥ 5 | 76 | 68,3% | 0,675 | 0,147 | 73,1% | +625 |
    | Quadrática por vencimento | 77 | 49,2% | 0,831 | 0,092 | 56,5% | −169 |

  - **Leitura:**
    - A regra "só mid" não existe na prática, porque o boletim da B3 quase nunca traz o bid e o ask de fechamento
      das opções do IBOV. Os pontos dos dias de choque são todos "last", quase todos com 1 ou 2 negócios. A hipótese
      dos preços fora de sincronia continua a melhor, mas não se corrige trocando a origem do preço.
    - Cortar por negócios piora: sobram menos pontos, e o cap sai de mais longe.
    - O ajuste quadrático por vencimento não muda nada. O vencimento que faz o prazo de 107 DU tem de 3 a 6 pontos,
      e a parábola passa por eles.
  - **A causa de fundo é a superfície rala no prazo do COE.**
    - Em 61 dos 77 pregões, o cap (120%) fica além do último strike com dados. A vol do cap é, então, a do último
      ponto de call, estendida plana.
    - O prazo de 107 DU sai de um vencimento só, estendido no prazo. Foi o de 75 DU em 23/10, o de 35 DU em 26/10
      (os mais longos ficaram com menos de 3 pontos) e os de 91 a 93 DU no fim de novembro.
    - Esse vencimento tem de 3 a 6 pontos fora do dinheiro, quase todos com 1 negócio. É o que faz o cap pular 4
      pontos e voltar no dia seguinte:
      - em 26/11, as calls de 92 DU tinham vol de 14% a 17,5% e as puts, de 24% a 25%;
      - em 27/11, as calls de 91 DU tinham 21% e 27%.
  - **Pelo teste de atribuição de P&L do FRTB, a regra atual já fica na zona verde.** Spearman 0,850 e KS 0,079;
    sem os eventos, 0,837 e 0,085. São 76 pares, contra os 250 do FRTB, e a distância KS tem erro grande com essa
    amostra.
- **Teste do ajuste conjunto da superfície** (prompt `PROMPT_GENIE_B4_ajuste_2026-12-02.md`, só leitura).
  - **A ideia:** usar, no prazo do COE, a informação de todos os vencimentos do dia, e não só os 3 a 6 pontos de um.
    - Em cada pregão: vol = a(vencimento) + b·x + c·x², com x = k/√T e b, c comuns aos vencimentos de pelo menos
      10 DU. Os pesos são √negócios, e uma segunda passada tira os pontos a mais de 3 desvios robustos.
    - A superfície passa a ser a grade de k do ajuste, dentro da faixa de x com dados no dia.
  - **As regras:**
    - a atual;
    - a conjunta do dia, com nível nos vencimentos de pelo menos 3 pontos;
    - a conjunta do dia, com nível nos vencimentos de pelo menos 1 ponto;
    - a forma (b, c) pela mediana de 20 pregões (só o passado), nas duas versões acima;
    - a forma de 20 pregões com o nível numa reta em √T, ajustada com todos os vencimentos.
  - **Cuidado na leitura.** Com a forma estável, o ruído deixa a forma e vai para o nível, que o fator de vol
    paralelo explica. O resíduo do B4 cai, mas o ruído pode continuar no P&L. Por isso o teste mostra também o
    desvio e a autocorrelação da vol ATM, no strike e no cap, a 107 DU. Uma regra boa tira o ruído do nível
    também, ou seja, deixa a autocorrelação perto de zero, e não só o resíduo.
  - **Teste nos dados sintéticos** (pontos ralos, 99% "last", viés fora de sincronia de 1,5 × retorno do dia):

    | Regra | Fração do P&L | Spearman | KS | Desvio da vol ATM (pontos) | Autocorrelação |
    | :--- | ---: | ---: | ---: | ---: | ---: |
    | Atual | 63% | 0,742 | 0,148 | 1,76 | −0,45 |
    | Conjunta, ≥ 3 pontos | 26% | 0,952 | 0,093 | 1,69 | −0,38 |
    | Forma de 20, ≥ 3 pontos | 10% | 0,979 | 0,056 | 1,86 | −0,39 |
    | Forma de 20, nível em √T | 2,5% | 0,999 | 0,037 | 1,63 | −0,32 |

    A vol verdadeira desses dados anda 0,3 ponto por dia, e nenhuma regra tira o ruído do nível. Esse é o limite
    da informação de um dia.
- **Resultado do ajuste conjunto em 02/12/2026** (Genie, sem Pull, 56 s, 77 pregões, nenhuma falha).
  - **O ajuste livre do dia:** mediana de 78 pontos em 6 vencimentos (contra 3 a 6 pontos no vencimento do COE),
    2 pontos fora e erro de 0,82 ponto de vol. A forma do dia varia muito: o b muda 0,061 por dia, e o c, 0,19.

    | Regra | Resíduo / P&L | Sem eventos | Spearman | KS | Δvol ATM: desvio, autocorrelação | Δvol cap: desvio, autocorrelação | COE: diferença média (R$) | Desvio da variação diária do COE (R$) |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | Atual | 49,5% | 58,3% | 0,850 | 0,079 | 2,10; −0,48 | 2,25; −0,52 | 0 | 2.786 |
    | Conjunta, ≥ 3 pontos | 36,4% | 41,5% | 0,888 | 0,092 | 1,64; −0,29 | 1,81; −0,44 | −335 | 2.595 |
    | Conjunta, ≥ 1 ponto | 34,6% | 39,5% | 0,911 | 0,092 | 1,60; −0,26 | 1,75; −0,46 | −570 | 2.394 |
    | Forma de 20, ≥ 3 pontos | 12,3% | 15,4% | 0,990 | 0,066 | 1,76; −0,28 | 1,77; −0,33 | −1.178 | 844 |
    | **Forma de 20, ≥ 1 ponto** | **12,2%** | **14,4%** | **0,988** | **0,053** | **1,40; −0,21** | **1,35; −0,23** | **−1.346** | **800** |
    | Forma de 20, nível em √T | 10,4% | 14,2% | 0,991 | 0,053 | 4,17; −0,38 | 4,17; −0,37 | −1.768 | 3.174 |

  - **A melhor é "forma de 20 pregões, nível com ≥ 1 ponto".**
    - Ela corta o resíduo de 49,5% para 12,2% do P&L e passa a zona verde do FRTB com folga.
    - Diferente dos dados sintéticos, ela também corta o ruído do nível: o desvio da Δvol no cap cai de 2,25
      para 1,35 ponto, e a autocorrelação, de −0,52 para −0,23. Não é só o ruído trocando de fator.
    - O preço do COE fica mais estável: o desvio da variação diária cai de 2.786 para 800 R$ por milhão. O valor
      médio cai 1.346 R$ por milhão (0,13% do nominal), com diferença máxima de 5.945.
    - Com os vencimentos de 1 ou 2 pontos, o prazo de 107 DU fica entre dois vencimentos em 42 dos 76 pares,
      contra 10 na regra atual.
  - **O nível numa reta em √T não serve.** Nos pregões da eleição, a estrutura a termo não é uma reta: a vol a
    107 DU pulou +12, −19 e +11 pontos em 05/10, 26/10 e 27/10.
  - **A forma do dia, sem a mediana, varia demais.** O resíduo só cai para ~35%.
  - **O que sobra** está nos dias de movimento forte: 26/11 (+3,2 mil), 27/11 (−1,2 mil) e 26/10 (−1,3 mil). Com
    a forma fixa em x = k/√T, o sorriso anda com o forward (sticky moneyness), e o deslocamento paralelo da vol, medido
    num strike fixo, não vê essa parte.
  - **Um risco da regra:** o nível de um vencimento com 1 ponto absorve o ponto inteiro, até um ponto absurdo, como
    o de 51 DU a 49,4% em 26/10, entre 24,7% e 23,3% nos vizinhos. Por isso a implementação ganhou uma regra de
    calendário: sai o vencimento cuja variância total ATM cai mais de 10% para o vencimento seguinte, começando
    pelo de menos pontos.
- **Implementado** (opção, sem mudar a produção):
  - **`produtos/sorriso.py`:**
    - `ajustar_sorriso` faz o ajuste do dia, ou só os níveis, com a forma dada;
    - `forma_mediana` dá a mediana da forma;
    - `superficie_ajustada` monta a grade de k (−0,30 a +0,30, de 0,02 em 0,02), dentro da faixa de x com dados,
      com a regra do calendário. Os vencimentos com menos de 10 DU ficam com os pontos do dia.
  - **`estado_ibov(..., forma_sorriso=None)`:** com a forma, monta a superfície ajustada e registra o ajuste nos
    avisos. Sem ela, nada muda.
  - **`risco.formas_diarias(h, janela=20)`:** a forma do dia e a mediana dos 20 pregões, sem olhar o futuro.
  - **`estados_diarios(h, superficie="ajustada")`:** os estados do histórico com a superfície ajustada, para o B4 e
    o VaR.
  - **A implementação é a mesma regra do teste:** nos dados sintéticos, o P&L par a par é igual ao do script do
    teste (diferença 0,000000). A única diferença é a regra do calendário, que não disparou ali.
  - **9 testes novos:**
    - o ajuste recupera o modelo exato, tira o ponto fora, respeita a forma dada e monta a grade;
    - a regra do calendário tira o vencimento de 1 ponto;
    - o estado do IBOV usa a grade;
    - a mediana não olha o futuro.
  - **Falta decidir:**
    - se a superfície ajustada vira a do preço do COE em produção (o notebook 12 e o app passariam a ler os
      últimos 20 pregões);
    - se o critério do M5 passa a ser a zona verde do FRTB.
- **Conferência da implementação em 02/12/2026** (Genie; Pull de `0a0a71b` para `08a2eae`; 36 s).
  - **Pregões:** 81 no histórico, dos quais 4 ficam sem mercado e sem forma (21 a 24/09, curva com menos de 2
    vértices). Sobram 77 pregões e 76 pares nas duas superfícies, sem erro.
  - **A regra do calendário disparou em 8 pregões:**
    - em vencimentos curtos (22, 15 e 14 DU, em agosto);
    - em 03/09 (70 DU), 02/10 (50 DU) e 05/10 (49 DU);
    - em 23/10 (95 DU, com 1 ponto) e 26/10 (51 DU, com 1 ponto a 49%), os casos previstos.

    | Superfície | Resíduo / P&L | Sem eventos | Explicado | Spearman | KS | Δvol ATM: desvio, autocorrelação | Δvol cap: desvio, autocorrelação | COE: desvio da variação diária (R$) |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
    | Do dia (a atual) | 49,5% | 58,3% | 83,0% | 0,850 | 0,079 | 2,10; −0,48 | 2,25; −0,52 | 2.786 |
    | Ajustada (`08a2eae`) | 12,3% | 14,5% | 99,1% | 0,988 | 0,053 | 1,52; −0,13 | 1,45; −0,15 | 936 |

  - **A implementação reproduz o teste.** O resíduo, o Spearman e o KS são os da regra vencedora (12,2%, 0,988 e
    0,053). A regra do calendário deixou o ruído quase sem volta no dia seguinte: a autocorrelação no cap foi de
    −0,23 para −0,15, com desvio de 1,35 para 1,45 ponto.
  - **Valor do COE na emissão:** 1.320 R$ por milhão abaixo do da superfície do dia, na média. A diferença vai de
    −5.945 (24/08) a +5.850 (27/11).
  - **O que sobra** são os dias de movimento forte:

    | Dia | Resíduo (R$) | Spot |
    | :--- | ---: | ---: |
    | 26/11 | +3.172 | +6,07% |
    | 27/10 | +1.663 | |
    | 26/10 | −1.472 | −13,88% |
    | 27/11 | −1.240 | |
    | 01/12 | −1.183 | −2,08% |

    É a parte do sorriso que anda com o forward e que o fator de vol, medido num strike fixo, não vê.
  - **Pelo critério do FRTB, o M5 passa com folga:** Spearman 0,988 e KS 0,053, contra os limites de 0,80 e 0,09.
    O critério original ("resíduo pequeno", que eu esperava abaixo de 5%) não passa: o resíduo é de 12%, com 99%
    da variância explicada.
- **Decisões de 02/12/2026:**
  - **O preço do COE do IBOV passa a usar a superfície ajustada**, no notebook 12 e no app. A superfície do dia fica
    ao lado, para comparar.
  - **O critério do M5 passa a ser a zona verde do teste de atribuição de P&L do FRTB** (Spearman ≥ 0,80 e
    KS ≤ 0,09 no histórico disponível). O M5 passou: 0,988 e 0,053.
  - **O merge do B2, do B4 e da superfície ajustada no `main`** sai depois da integração no preço.
- **Integração no preço** (branch, ainda fora da produção):
  - **`produtos.rodadas_aprovadas(pasta, ate=...)`:** as rodadas aprovadas, uma por data de mercado, da mais
    recente para a mais antiga.
    - Ela lê cada RESULTS só quando chega nele.
    - Uma rodada que não confere (SHA-256, schema, data) fica de fora, com o motivo, sem parar tudo.
  - **`produtos.forma_recente(pasta, ate=data)`:** a forma mediana dos últimos 20 pregões, lendo só as rodadas da
    janela.
    - É a mesma conta de `risco.formas_diarias`: o teste confere as duas, pregão a pregão.
    - O notebook 12 e o app usam esta, porque o app não tem o pacote `risco`.
  - **`coe.decompor_em(est, estado)`:** a decomposição do termsheet final noutro mercado, com os mesmos custos. É
    a comparação com a superfície do dia.
  - **Notebook 12:**
    - widget `superficie`: `ajustada`, o padrão, ou `dia`;
    - a conferência com o 01 continua sobre a superfície do dia;
    - a seção 3 mostra a decomposição nas duas superfícies;
    - o JSON vai para o schema 6, com `superficie`, a forma, as datas e `comparacao_superficie_do_dia`;
    - o relatório em texto diz qual superfície entrou.
  - **App:**
    - `carregar_ibov` monta o mercado com a superfície ajustada e guarda o do dia;
    - a proveniência mostra a forma e a janela;
    - uma linha mostra a margem do mesmo termsheet com a superfície do dia;
    - o prazo padrão continua o da superfície do dia (na ajustada, um vencimento de 1 ponto já vira uma grade);
    - sem ajuste possível, o preço usa a superfície do dia, com aviso.
  - **Testes:** 616, com 4 novos e os do app (AppTest) atualizados.
- **Conferência da integração em 03/12/2026** (Genie, Pull de `08a2eae` para `c38cac6`, 89 s):
  - **Pelo SDK, como o app:** 11,3 s e 48 downloads para a rodada e os 20 pregões, com a mesma forma da pasta local.
  - **COE de referência em 01/12** (proteção 100%, cap 20%, margem de 1,5% a.a., custos padrão):

    | Prazo | Participação: ajustada | Participação: do dia | Margem do mesmo termsheet na do dia (alvo) | Vol strike; cap: ajustada | Vol strike; cap: do dia |
    | :--- | ---: | ---: | ---: | ---: | ---: |
    | 108 DU (padrão do app) | 59,66% | 64,66% | 0,97% (0,64%) | 21,38; 20,36 | 20,38; 22,04 |
    | 252 DU | 98,40% | 112,53% | 2,66% (1,50%) | 23,59; 21,67 | 20,38; 22,04 |

    - Em 108 DU, a superfície do dia punha a vol do cap acima da do strike. Os dois ficam fora dos strikes com
      dados (vol plana) e o vencimento tem arbitragem de borboleta. A ajustada tem o skew negativo da forma
      (b = −0,061). A call spread fica mais cara e a participação cai 5 pontos.
  - **A forma do preço não bateu com a do risco** em 8 dos 10 últimos pregões (até 0,0054 no b e 0,0032 no c).
    - **Causa provável:** `forma_recente` pegava as 20 execuções mais novas, na ordem dos arquivos, e
      `formas_diarias` pega as 20 datas de mercado mais recentes. Uma data antiga refeita depois entra na janela do
      preço no lugar de uma recente. Em 01/12, a janela do preço ia de 28/10 a 01/12, intervalo com 23 pregões,
      mas tinha só 20.
    - **Correção (`beff784`):**
      - a janela passa a ser a das datas de mercado;
      - a leitura segue a ordem dos arquivos e para quando o carimbo de execução fica antes da data mais antiga da
        janela, porque uma rodada não roda antes da data de mercado dela;
      - um teste novo refaz uma data antiga depois das outras, e o código antigo falha nele.
  - **O prazo além do último vencimento.** Em 01/12, o último vencimento da ajustada é o de 132 DU, com 1 ponto. A do
    dia tira esse vencimento, porque tem menos de 3 pontos.
    - O COE de 252 DU sai desse nível: vol ATM de 23,6%, contra 21,4% em 108 DU.
    - O teste do B4 mediu o COE de 108 DU, não o prazo depois do último vencimento.
    - A conferência seguinte mede a vol e o valor do COE em 252 DU com três regras de nível:
      - ≥ 1 ponto, a regra atual;
      - ≥ 3 pontos;
      - híbrida: ≥ 1 ponto até o último vencimento de ≥ 3 pontos, nada depois dele.
- **Conferência da janela em 03/12/2026** (Genie, Pull de `c38cac6` para `c6c5894`, 150 s, rodada de 02/12):
  - **A causa se confirmou.** A janela antiga, das 20 execuções mais novas, trocava 03/11 e 04/11 por 28/10 e 30/10,
    refeitas em 12/11/2026 às 15h10 e às 14h55.
    - Das rodadas escolhidas, 51 rodaram mais de 3 dias depois da data de mercado:
      - os backfills de 17/10, 19/10 e 28/10, com datas de agosto a meados de outubro;
      - as datas 28/10, 30/10 e 06/11, refeitas em 12/11;
      - 19/11, rodada em 23/11, depois do feriado e do fim de semana.
  - **Preço e risco batem:** a diferença na forma (b e c) é zero nos 10 últimos pregões.
    - Pasta local: 8,3 s e 51 leituras.
    - SDK: 13,3 s e 53 downloads, com a mesma rodada e a mesma forma.
  - **COE de referência em 02/12**, ainda com o nível de 1 ponto. O padrão do app foi para 88 DU, o vencimento mais
    longo da superfície do dia com 3 pontos.

    | Prazo | Participação: ajustada | Participação: do dia | Vol strike; cap: ajustada | Vol strike; cap: do dia |
    | :--- | ---: | ---: | ---: | ---: |
    | 88 DU (padrão do app) | 52,63% | 53,17% | 21,59; 20,74 | 21,19; 20,57 |
    | 108 DU | 59,41% | 58,85% | 20,60; 19,60 | 21,59; 20,57 |
    | 252 DU | 95,67% | 98,23% | 21,72; 19,62 | 22,67; 21,05 |

  - **O prazo longo, nos 78 pregões até 02/12.** A coluna de 3 pontos vale também para a regra híbrida, que deu os
    mesmos números em todos os pregões: nenhum vencimento com menos de 3 pontos ficou antes do último com 3.

    | Medida | Superfície do dia | Nível com ≥ 1 ponto | Nível com ≥ 3 pontos |
    | :--- | ---: | ---: | ---: |
    | Vol ATM em 252 DU: média | 24,12% | 23,31% | 24,05% |
    | Vol ATM em 252 DU: desvio da variação diária | 1,73 ponto | 1,87 ponto | 1,60 ponto |
    | Vol do cap em 252 DU: desvio da variação diária | 2,16 pontos | 1,80 ponto | 1,51 ponto |
    | COE de 252 DU: desvio da variação diária | 9.301 R$ por milhão | 2.130 R$ por milhão | 1.529 R$ por milhão |
    | B4 em 108 DU: resíduo; Spearman; KS | — | 12,2%; 0,988; 0,052 | 12,3%; 0,990; 0,065 |
    | COE de 108 DU: desvio da variação diária | — | 935 R$ por milhão | 847 R$ por milhão |

    - Em 55 dos 78 pregões, o último vencimento do ajuste tinha menos de 3 pontos.
    - O último vencimento ficou em 109 DU na mediana com a regra de 1 ponto, e em 90 DU com a de 3 pontos.
  - **Decisão do usuário (04/12/2026): o nível exige pelo menos 3 pontos** (`MIN_PONTOS_NIVEL = 3`).
    - É a mesma exigência da superfície do dia.
    - Depois do último vencimento com 3 pontos, a vol fica plana em T.
    - O B4 continua na zona verde do FRTB: KS de 0,065, com limite de 0,09.
  - **`ultima_rodada_aprovada` passa a escolher pela data de mercado.** Antes valia a execução mais nova.
    - **O risco:** com a regra antiga, das 15h10 de 12/11 até a rodada da manhã seguinte, o app e o notebook 12
      teriam usado o mercado de 28/10. Nos backfills de outubro, teriam usado datas de agosto e setembro. O app e o
      notebook 12 ainda não existiam nessas datas.
    - **A regra nova:**
      - vale a data de mercado mais recente entre as validações aprovadas e, nessa data, a execução mais nova;
      - a leitura para quando o carimbo chega na data escolhida;
      - `ignoradas` lista só as reprovadas que passariam na frente.
    - **Teste novo:** refaz uma data antiga depois da rodada do dia. O código antigo falha nele.
  - 618 testes passaram.
- **Conferência em 04/12/2026** (Genie, Pull de `c6c5894` para `15b59b4`, 55 s, rodada de 03/12):
  - **A rodada pela data de mercado.** A função nova escolhe a mesma rodada que o replay das 106 validações do IBOV,
    todas aprovadas.
    - Nenhuma execução rodou antes da própria data de mercado, nem no IBOV (106) nem no S&P 500 (8). É isso que
      deixa a leitura parar cedo.
    - Hoje as duas regras dão a mesma rodada: 03/12 no IBOV e 02/12 no S&P 500.
    - Em 6 períodos, 139,6 horas no total, a regra antiga teria usado uma data mais velha que a mais recente
      aprovada. No S&P 500, em nenhum.

      | De | Até | Horas | A regra antiga usaria | A nova usa |
      | :--- | :--- | ---: | :--- | :--- |
      | 17/10 13h11 | 17/10 14h15 | 1,1 | 03/08 a 10/09 | 14/10 |
      | 17/10 14h21 | 17/10 14h22 | 0,0 | 01/10 a 05/10 | 15/10 |
      | 17/10 18h46 | 20/10 08h02 | 61,3 | 07/08 a 29/09 | 16/10 |
      | 28/10 12h42 | 30/10 08h02 | 43,3 | 29/09 a 16/10 | 27/10 |
      | 12/11 14h55 | 13/11 08h02 | 17,1 | 28/10 a 06/11 | 11/11 |
      | 26/11 15h13 | 27/11 08h02 | 16,8 | 24/11 | 25/11 |

    - O período de 12/11 começa às 14h55, com a refeita de 30/10, e não às 15h10.
    - O de 26/11 é novo: 24/11 foi refeita às 15h13.
    - Todos caem antes de 01/12, quando a página de COE entrou em produção.
  - **SDK, como o app:** a rodada em 0,9 s e 2 downloads; com a forma, 13,9 s e 56 downloads. O app guarda o mercado
    por 10 minutos.
  - **A superfície ajustada na rodada de 03/12.** A forma é b = −0,0613 e c = +0,1989, a mediana de 04/11 a 03/12.
    - São 20 datas em 21 pregões: falta 09/11, a lacuna que o histórico já tinha.
    - O ajuste usou 74 pontos, nenhum fora.
    - Os 5 vencimentos têm pelo menos 3 pontos e entram com nível nas duas superfícies:

      | Vencimento | Pontos no ajuste | Nível |
      | ---: | ---: | ---: |
      | 25 DU | 24 | 20,86% |
      | 48 DU | 20 | 21,12% |
      | 68 DU | 17 | 21,21% |
      | 87 DU | 9 | 20,78% |
      | 106 DU | 4 | 20,66% |

    - O padrão do app foi para 106 DU. Em 02/12 era 88 DU.
  - **COE de referência em 03/12:** proteção de 100%, cap de 20%, participação resolvida para a margem de 1,5% a.a.,
    custos padrão e spread de 100 bp. A última coluna de margem é a da participação da ajustada, medida na superfície
    do dia.

    | Prazo | Participação: ajustada | Participação: do dia | Margem alvo | Margem na superfície do dia | Vol strike; cap: ajustada | Vol strike; cap: do dia |
    | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
    | 106 DU (padrão do app) | 58,88% | 60,59% | 0,63% | 0,75% | 21,27; 20,22 | 21,11; 21,13 |
    | 108 DU | 59,53% | 61,29% | 0,64% | 0,76% | 21,27; 20,22 | 21,11; 21,13 |
    | 252 DU | 97,28% | 103,52% | 1,50% | 2,06% | 22,40; 20,25 | 21,68; 21,13 |

    - A superfície do dia saiu quase plana entre o strike e o cap. A ajustada tem o skew da forma: o cap vendido vale
      menos, o call spread custa mais e a participação cai.
  - **O código com 3 pontos repete a emulação de 03/12.** Nos 78 pregões até 02/12, a diferença é zero nas 12
    medidas.
    - Vol ATM em 252 DU: média de 24,05% e desvio da variação diária de 1,60 ponto.
    - COE de 252 DU: desvio da variação diária de 1.529 R$ por milhão.
    - B4 em 108 DU: resíduo de 12,3%, Spearman de 0,990 e KS de 0,065, na zona verde do FRTB.
  - **O M5 fecha.** O merge do B2, do B4 e da superfície ajustada no `main` saiu em 04/12/2026 (`cea3ecc`).
- **Em produção desde 04/12/2026** (Genie, com o OK do usuário):
  - **Os dois apps estavam parados desde as 03h46**, com a mensagem "App compute was stopped due to workspace or
    account status". O start do `dashboard-renda-fixa` às 13h56 funcionou, ainda com o código antigo. O
    `renda-fixa-publica` ficou parado.
  - **A pasta de produção tinha uma alteração local sem commit:** o título de célula
    `# DBTITLE 1,Fotografia de mercado e filtros` na célula do `MARKET_DATE` do notebook 01. Ele não existe em
    nenhum commit, e o `cea3ecc` não muda o notebook 01. O Pull (`PATCH /api/2.0/repos`, às 18h56) manteve a linha.
  - **O import de `ibov_barrier.risco`, o mesmo do notebook 03, foi conferido duas vezes** num processo separado:
    antes do Pull, na pasta de teste, e depois, na pasta de produção.
  - **Deploy:** `01f1f02dc0aa1e009303470a22f28ca9`, SUCCEEDED às 18h58 em 21 s, sem `Traceback` no log. O aviso
    "Security scan failed" também apareceu no deployment do start e não bloqueou nenhum dos dois.
  - **Depois do deploy, continuaram iguais:**
    - os parâmetros dos notebooks 01, 02 e 03 (`None`);
    - os agendamentos: 08h de segunda a sexta e 10h de terça a sábado;
    - a pasta de teste, em `15b59b4`.

### Fase C: estruturas de COE no motor

**C1. Autocall (`coe/autocall.py`)**
- Datas de observação com gatilho de resgate (fixo ou decrescente) e cupom condicional com memória.
- Barreira final de proteção: abaixo dela, o investidor perde junto com o índice (uma put down-and-in vendida).
- Precificação por Monte Carlo com observação discreta.
- **Testes de casos-limite:**
  - gatilho inalcançável: sobra só o título com o payoff final;
  - gatilho zero: resgate na primeira observação, o que equivale a um título até essa data mais o cupom.

**C2. Média**
- Participação sobre a média aritmética das observações.
- A média geométrica, que tem fórmula fechada (Kemna e Vorst, 1990), entra como variável de controle.

**C3. Worst-of e cesta**
- Monte Carlo com N ativos correlacionados (Cholesky), generalizando o `price_two_factor_mc`.
- Correlações estimadas do histórico. O notebook 09 já estima a correlação entre o S&P 500 e o câmbio.
- **Testes:**
  - com correlação 1 e ativos idênticos, o worst-of vale o mesmo que o ativo único;
  - a call worst-of perde valor quando a correlação cai.

**C4. Estruturas que já têm pricer**
- Tubarão, cupom digital, intervalo e S&P 500 em reais.
- Cada uma entra no catálogo pelos adaptadores do A1, com teste "mesmo número".

**C5. Vol de prazo longo**
- Extrapolação da estrutura a termo da variância ATM além do último vencimento confiável, por exemplo com variância
  forward constante.
- A reserva de modelo é a diferença de preço entre extrapolações alternativas.

**C6. Catálogo de estruturas (`coe/catalogo.py`)**
- Cada estrutura é um modelo de termsheet mais o seu parâmetro livre para o solver.
- O notebook 12 e o app usam o catálogo.

**Pronto quando (cada estrutura):** referência independente verde, solver funcionando e entrada no catálogo.

**Andamento do M6 (começou em 05/12/2026)**
- **Ordem:**
  1. C1, o autocall: é a estrutura nova mais vendida e a que mais muda a composição do COE;
  2. C4, as estruturas que já têm pricer;
  3. C2, a média;
  4. C3, o worst-of;
  5. C5, a vol de prazo longo, com a reserva de modelo das estruturas de trajetória;
  6. C6, o catálogo, o notebook 12 e a página do app.
- **C1 no motor em 05/12** (`coe/autocall.py`, 19 testes em `tests/test_coe_autocall.py`):
  - **Termos:**
    - datas de observação em DU/252;
    - gatilho com degrau opcional;
    - cupom em taxa simples ao ano, com ou sem memória;
    - barreira do cupom opcional (Phoenix);
    - abaixo da barreira de proteção, no vencimento, o investidor recebe nominal × max(R, proteção). A barreira
      padrão é 100%.
  - **Composição:** o autocall é nota de funding mais derivativo.
    - O título é o nominal pago na data do resgate, descontado na curva do emissor. O resgate antecipado encurta o
      funding.
    - As opções são os cupons menos a perda abaixo da barreira, na curva livre de risco.
    - O `COE` passou a pedir ao termsheet a perna de título, os fluxos, as observações e o payoff. A `Participacao`
      continua com o mesmo número.
  - **Monte Carlo:**
    - passos exatos só nas datas de observação;
    - variáveis antitéticas;
    - a mesma semente em todo cenário, para as gregas e o solver;
    - o último passo pela esperança condicional (put e digital de Black a partir da penúltima observação). Sem
      isso, a margem anda aos saltos na barreira de proteção, e o solver não a acha.
    - Com 100 mil caminhos e 4 observações, uma avaliação leva cerca de 20 ms.
  - **Vol:** Black com estrutura a termo num nível de strike só, por padrão o do dinheiro. O sorriso não entra. No
    Ibovespa, a put da barreira vale mais com a vol do nível da barreira. A diferença e a vol local ficam para a
    reserva de modelo do C5.
  - **Referências independentes, verdes:**
    - gatilho inalcançável: título + perda europeia em fórmula fechada, também no S&P 500 em reais;
    - gatilho zero: resgate certo na primeira observação, sem ruído;
    - uma observação só: digital mais perda, igual à fórmula;
    - Phoenix sem memória: soma de digitais com a vol de cada prazo;
    - Monte Carlo independente com passos diários e payoff caminho a caminho, em três termsheets, dentro de 4
      erros-padrão.
  - **Solver:** cupom por solução direta (a margem é afim nele) e barreira de proteção por busca de raiz. O gatilho
    fica de fora: nas observações antes do vencimento, cada caminho que o cruza muda a margem aos saltos.
  - **Falta para o C1 fechar:** a entrada no catálogo e a página (C6), e a rodada com dados reais pela Genie.
- **C4 no motor em 08/12** (`coe/barreiras.py`, 24 testes em `tests/test_coe_barreiras.py`; mais 9 em
  `tests/test_produtos.py` para os adaptadores novos):
  - **Adaptadores novos (A1):**
    - `DuplaNoTouch`, sobre o `price_double_no_touch`;
    - `RangeAccrual`, sobre o `range_accrual_analytical`, vetorizado nos cenários.
    - Os dois leem a vol no meio geométrico do túnel.
  - **Tubarão (`Tubarao`):** participação na alta até a barreira, com rebate se ela for tocada. A observação da
    barreira pode ser diária (Monte Carlo discreto, um passo por DU), contínua (ponte browniana, um passo por semana)
    ou só no vencimento (fórmula fechada: call spread mais digital). É um Monte Carlo só, com a vol do strike: a morte
    da call e o rebate vêm do mesmo processo.
  - **Cupom digital (`CupomDigital`):** cupom fixo se o subjacente terminar acima ou abaixo do nível (digital), se o
    tocar (one-touch) ou se nunca o tocar (no-touch).
  - **Intervalo (`Intervalo`):** cupom se o subjacente nunca sair do túnel (dupla no-touch) ou proporcional aos dias
    dentro dele (range accrual diário).
  - **Cupom:** fração do nominal no prazo todo (`cupom_ao_ano` dá a taxa simples).
  - **S&P 500 em reais:** as três aceitam `quanto="USDBRL"`.
  - **"Mesmo número":** o pacote de cada termsheet é o pricer original vezes a quantidade, também no Quanto, contra o
    `quanto_market_data` do Desk.
  - **Referências independentes, verdes:**
    - tubarão contínuo contra Reiner-Rubinstein mais o rebate × P(tocar);
    - tubarão diário contra um Monte Carlo independente, caminho a caminho;
    - tubarão no vencimento contra a integral do payoff na lognormal;
    - toques contra a probabilidade de toque em fórmula fechada;
    - dupla no-touch contra a série de Fourier;
    - range accrual contra o Monte Carlo do pricer.
  - **Solver:**
    - participação, rebate, cupom e proteção por solução direta: a margem é afim neles, com a mesma semente;
    - a barreira do tubarão europeu e o nível da digital europeia por busca de raiz;
    - nas variantes com toque, o nível fica de fora, pelo mesmo motivo do gatilho do autocall.
  - **Custo:** com 50 mil caminhos, o tubarão diário de 2 anos leva cerca de 0,6 s por avaliação, e o contínuo,
    cerca de 0,3 s.
  - **Falta para o C4 fechar:** a entrada no catálogo e a página (C6), e a rodada com dados reais pela Genie.

### Fase D: hedge e simulação do hedge

**D1. Instrumentos de hedge (`hedge/instrumentos.py`)**

| Instrumento | Uso | Tamanho (a conferir na especificação oficial) |
| :--- | :--- | :--- |
| Ibovespa futuro (IND) e mini (WIN) | delta do Ibovespa | R$ 1,00 e R$ 0,20 por ponto |
| Dólar futuro (DOL) e mini (WDO) | delta de câmbio (S&P 500 em reais) | US$ 50.000 e US$ 10.000 |
| DI1 | DV01 por vértice da perna de título | PU de 100.000 pontos, R$ 1,00 por ponto |
| E-mini S&P 500 (ES) e Micro (MES) | delta do S&P 500 | US$ 50 e US$ 5 por ponto |
| Opções listadas (Ibovespa, SPX) | gamma e vega, quando houver liquidez | — |

- **Preços de ajuste:** verificar se os arquivos da B3 que o notebook 00 já baixa trazem IND, DOL e DI1. Se não
  trouxerem, criar uma coleta nova.

**D2. Razões de hedge (`hedge/razoes.py`)**
- Converte as gregas do B3 em contratos, com arredondamento e risco residual.
- Gera o ticket inicial do hedge.
- **Teste:** as gregas da carteira de hedge anulam as do produto dentro do erro de arredondamento.

**D3. Simulação do hedge (`hedge/simulacao.py`)**
- **Caminhos:**
  - na medida real (P), ao longo da vida do produto, com drift, vol e correlações históricas;
  - juros por deslocamentos da curva (PCA);
  - saltos e vol estocástica, só se a análise mostrar que fazem falta.
- **Rebalanceamento:**
  - diário, semanal ou por limite de delta;
  - custos de spread, corretagem e emolumentos;
  - ajuste diário dos futuros e custo de carregar a margem;
  - rolagem dos vencimentos.
- **Reprecificação em cada data:**
  - produtos com fórmula: direto;
  - produtos de Monte Carlo: uma aproximação por grade ou regressão em (t, S), calibrada antes da simulação, porque
    Monte Carlo dentro de Monte Carlo não cabe no tempo.
- **Saídas:**
  - distribuição do P&L do hedge;
  - margem realizada (margem inicial + P&L do hedge), com percentis;
  - contribuição de gamma e de vega;
  - sensibilidade à frequência de rebalanceamento e à vol realizada.
- **Testes:**
  - na medida neutra ao risco, sem custos, com rebalanceamento cada vez mais frequente, a média do P&L tende a zero
    e o desvio cai (replicação de Black-Scholes);
  - custos maiores pioram o P&L;
  - com vol realizada acima da implícita, quem está vendido em gamma perde.

**D4. Reservas (`hedge/reservas.py`)**
- Cobrem bid/ask, risco de modelo, liquidez e descontinuidades.
- Nas descontinuidades: deslocamento da barreira e overhedge das digitais (a digital vira um call spread estreito).
- O valor das reservas volta para a decomposição do A3 como o termo R.

**D5. Notebook 13 e seção no app**
- Histogramas da margem realizada e caminhos do P&L do hedge, no padrão de gráficos do projeto.

### Fase E: livro de COEs e risco diário

**E1. Livro**
- Produtos emitidos e o hedge de cada um.
- Marcação diária, gregas agregadas por subjacente e por vértice, e limites.
- Até a fase F, o livro fica em arquivos com as colunas e chaves das futuras tabelas, para a migração ser uma carga
  direta.

**E2. Ciclo de vida**
- Calendário de eventos: observações, cupons, autocall, barreira e vencimento.
- Liquidação e rolagem do hedge.

**E3. VaR do livro**
- Reprecificação com fatores conjuntos (fase B).
- Simulação histórica, pura e filtrada pela vol EWMA.
- Backtesting:
  - Kupiec: a proporção de exceções;
  - Christoffersen: a independência das exceções;
  - semáforo de Basileia (250 observações a 99%): verde de 0 a 4 exceções, amarelo de 5 a 9, vermelho de 10 em
    diante.
- Contribuições de Euler por produto: a média do P&L de cada produto nos cenários da cauda do livro.
- **Limite de histórico:** 250 pregões desde 03/08/2026 só existem por volta do fim de julho de 2027. Até lá, o
  backtest aparece com a ressalva de que o teste de Kupiec tem pouco poder.

**E4. Stress do livro**
- Cenários de queda forte da bolsa, choque de juros, choque de câmbio e alta de vol.
- Todos reprecificados, no mesmo espírito do notebook 04.

**E5. Notebook `14_coe_livro_risco.py`** (diário)

### Fase F: tabelas Delta

**Quando:** é a última fase de infraestrutura, mas precisa ficar pronta antes de o livro (fase E) rodar todo dia em
produção.

**Princípio:** os arquivos continuam sendo a fonte da verdade e a trilha de auditoria. As tabelas são uma carga
derivada, feita pelo notebook `15_carga_tabelas.py`:
- usa o leitor `tabelas.py` do B0;
- grava com `MERGE` pela chave, de modo que rodar de novo não duplica;
- confere o SHA-256 antes de carregar;
- usa clustering líquido em `(market, market_date)` no lugar de partição.

**Tabelas de mercado:** `runs`, `validation_checks`, `term_structure`, `vol_points`, `vol_surface`,
`cleaning_report`, `pricing_results`, `risk_metrics`, `quanto_results` e `spx_daily_summary`.

**Tabelas do COE:** `termsheets`, `positions`, `hedge_trades`, `mtm_daily`, `greeks_daily`, `pnl_explain`,
`hedge_simulations` e `var_backtest`.

**Passos:**
1. Decidir catálogo, schema, SQL warehouse e permissões.
2. Carregar o passado.
3. Acrescentar a tarefa de carga aos jobs. Boa hora para unificar os dois jobs do Ibovespa.
4. Trocar a fonte do dashboard pela variável `FONTE_DADOS` no `app.yaml`.

### Fase G: resgate antecipado e exercício americano (sob demanda)

- **Resgate a critério do emissor (COE "callable").** Longstaff-Schwartz no Monte Carlo: o emissor resgata quando o
  valor de continuar é maior que o preço de resgate. A validação é contra uma EDP ou uma árvore no caso de um fator.
- **Exercício americano de subjacentes** (ações da B3, ETFs): adiado. O que seria preciso está descrito na primeira
  versão deste plano (commit `73dbc8b`):
  - EDP e árvore binomial;
  - vol implícita invertida pelo modelo americano;
  - r e q de fonte externa, porque a paridade put-call não vale para opções americanas.

---

## 7. Marcos

| Marco | Conteúdo | Depende de | Pronto quando |
| :--- | :--- | :--- | :--- |
| M1 | Interface de produto e adaptadores (A1) | — | todos os adaptadores no mesmo número (no `main` em 30/11) |
| M2 | COE mínimo: título, composição, solver, notebook 12 (A2 a A6) | M1 | primeiro caso de ponta a ponta, decomposição conferida (no `main` em 30/11) |
| M3 | Página de estruturação no app (A7) | M2 | AppTest no Streamlit 1.38 sem erro (no `main` e em produção em 01/12) |
| M4 | Leitor do histórico, VaR com reprecificação e gregas do COE (B0, B1, B3) | M1 | testes verdes e comparação com o delta-gamma apresentada (no `main` e em produção em 01/12) |
| M5 | Fatores conjuntos e explicação do P&L (B2, B4) | M4 | zona verde do teste de atribuição de P&L do FRTB no histórico disponível (decidido em 02/12; passou: Spearman 0,990, KS 0,065, com o nível de 3 pontos; no `main` e em produção em 04/12) |
| M6 | Estruturas de COE (C1 a C6) | M1 | cada estrutura com referência independente verde |
| M7 | Hedge e simulação do hedge (D) | M2 e M4 | testes de replicação verdes |
| M8 | Livro e risco diário (E) | M5 e M7 | livro de teste marcado em rodadas seguidas |
| M9 | Tabelas Delta (F) | M8, antes da produção diária | contagens e números iguais aos dos arquivos |
| M10 | Resgate antecipado (G) | decisão de produto | validação contra EDP ou árvore |

M3 pode andar em paralelo com M4. M6 pode andar em paralelo com M4 e M5.

---

## 8. Decisões pendentes

1. **Primeiro caso real.** Decidido em 25/11: capital protegido de 100% com participação no Ibovespa e cap, num prazo
   dentro da superfície confiável. Depois, o mesmo produto no S&P 500 em reais.
2. **Spread de funding do emissor.** Começar com entrada manual. Mais tarde, uma curva de CDB ou LF do emissor.
3. **Custos de distribuição e política de reservas.** Decidido em 30/11: custos, reservas e margem alvo por ano de
   prazo (A6). Os DIEs públicos mostram a distribuição de 0,75% a 2% ao ano e a sobra total de 3,2% a 3,9% ao ano.
   Padrões do notebook 12: 1,5% + 0,25% + 0,25% de custos e 1,5% de margem, ao ano.
4. **Instrumentos de hedge permitidos** (seção D1).
5. **Medida real da simulação do hedge:** drift, vol e modelo de juros.
6. **Onde fica o código do COE.** Decidido em 25/11: subpacotes dentro do `ibov_barrier` (seção 5).
7. **Catálogo, schema e SQL warehouse** da fase F, e a unificação dos jobs do Ibovespa.
8. **Quando trocar o padrão do VaR** do notebook 03 para a reprecificação.

---

## 9. Validação, em resumo

| O quê | Como |
| :--- | :--- |
| Adaptadores | mesmo número que o pricer original |
| Título e composição | LTN na mesma curva; soma das pernas; payoff simulado descontado |
| Estruturas novas | fórmula fechada, casos-limite e Monte Carlo independente |
| Margem | ordem de grandeza dos DIEs públicos de COEs parecidos |
| Hedge | replicação de Black-Scholes na medida neutra ao risco |
| Risco | quantil exato no vanilla; resíduo da explicação do P&L; backtesting do VaR |

---

## 10. Depois: a visão do investidor

Usa o mesmo motor, sem módulos novos de precificação:
- distribuição do retorno no vencimento, na medida real;
- chance de superar o CDI;
- custo embutido (custos, reservas e margem em % do nominal);
- comparação entre cenários.

---

## 11. Documentação a atualizar ao longo do caminho

| Documento | O que muda |
| :--- | :--- |
| `WORKING_PAPER.md` | 6.2 (VaR); 7.3 (arquivos e tabelas); 10, itens 4, 6 e 8; 11 (próximos passos); uma seção nova sobre COE |
| `README.md` | notebooks 12 a 15, página de COE, jobs, tabelas e documentos |
| `ARQUITETURA_MULTIATIVOS.md` | seção 7 com o esquema final das tabelas e o clustering no lugar da partição |
| `INVENTARIO_MODELOS.md` | estruturas de COE, perna de título, autocall, média, worst-of |
| `dashboard/README.md` | página de COE, fonte de dados (`FONTE_DADOS`) e warehouse |
