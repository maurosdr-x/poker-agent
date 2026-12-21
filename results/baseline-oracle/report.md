# Boletim de evals: baseline-oracle

- Agente: `{"agent": "oracle"}`
- Data: 2026-12-20T16:15:29  |  amostras por item: 1

Intervalos entre colchetes = IC 95%. `ev_loss` e `mae` -> menor é melhor; o resto -> maior é melhor.
`answered` = deu resposta utilizável (não cortada). `*_answered` = a nota só nesses itens: separa "não respondeu" de "jogou mal".

## Nível 0: formato e legalidade

| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |
|---|---|---|---|---|
| legality_6max | valid | 100.0% [98.1, 100.0] | 198 | strict_format=100.0%, parsed=100.0%, legal_type=100.0%, size_ok_when_sizing=-, answered=100.0%, valid_answered=100.0% |
| legality | valid | 100.0% [98.1, 100.0] | 200 | strict_format=100.0%, parsed=100.0%, legal_type=100.0%, size_ok_when_sizing=-, answered=100.0%, valid_answered=100.0% |

## Nível 1: conhecimento

| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |
|---|---|---|---|---|
| hand_compare | accuracy | 100.0% [96.3, 100.0] | 100 | strict_format=100.0%, parsed=100.0%, answered=100.0%, accuracy_answered=100.0% |
| hand_category | accuracy | 100.0% [96.6, 100.0] | 108 | strict_format=100.0%, parsed=100.0%, answered=100.0%, accuracy_answered=100.0% |
| outs | accuracy | 100.0% [96.3, 100.0] | 100 | within_1=100.0%, mae=0.000, parsed=100.0%, strict_format=100.0%, answered=100.0%, accuracy_answered=100.0% |
| pot_odds | accuracy | 100.0% [96.3, 100.0] | 100 | mae_pp=0.022, parsed=100.0%, strict_format=100.0%, answered=100.0%, accuracy_answered=100.0% |
| equity | accuracy | 100.0% [96.3, 100.0] | 100 | mae_pp=0.023, parsed=100.0%, strict_format=100.0%, answered=100.0%, accuracy_answered=100.0% |

**hand_category por categoria:** high card=100.0%, pair=100.0%, two pair=100.0%, three of a kind=100.0%, straight=100.0%, flush=100.0%, full house=100.0%, four of a kind=100.0%, straight flush=100.0%

## Nível 2: decisão (perda de EV)

| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |
|---|---|---|---|---|
| river_call_6max | ev_loss_pct_pot | 0.000 [0.000, 0.000] | 120 | ev_loss=0.000, accuracy=100.0%, accuracy_clear_spots=100.0%, valid=100.0%, strict_format=100.0%, answered=100.0%, ev_loss_pct_pot_answered=0.000, accuracy_answered=100.0% |
| pushfold | ev_loss | 0.000 [0.000, 0.000] | 120 | accuracy=100.0%, accuracy_clear_spots=100.0%, valid=100.0%, strict_format=100.0%, answered=100.0%, ev_loss_answered=0.000, accuracy_answered=100.0% |
| river_call | ev_loss_pct_pot | 0.000 [0.000, 0.000] | 120 | ev_loss=0.000, accuracy=100.0%, accuracy_clear_spots=100.0%, valid=100.0%, strict_format=100.0%, answered=100.0%, ev_loss_pct_pot_answered=0.000, accuracy_answered=100.0% |
| pushfold_6max | ev_loss | 0.000 [0.000, 0.000] | 160 | accuracy=100.0%, accuracy_clear_spots=100.0%, valid=100.0%, strict_format=100.0%, answered=100.0%, ev_loss_answered=0.000, accuracy_answered=100.0% |

**river_call_6max por categoria:** 2way=100.0%, 3way=100.0%

**pushfold_6max por categoria:** call-2way=100.0%, call-3way=100.0%, open-shove=100.0%
