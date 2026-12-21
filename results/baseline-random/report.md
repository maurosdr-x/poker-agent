# Boletim de evals: baseline-random

- Agente: `{"agent": "random"}`
- Data: 2026-12-20T16:15:29  |  amostras por item: 1

Intervalos entre colchetes = IC 95%. `ev_loss` e `mae` -> menor é melhor; o resto -> maior é melhor.
`answered` = deu resposta utilizável (não cortada). `*_answered` = a nota só nesses itens: separa "não respondeu" de "jogou mal".

## Nível 0: formato e legalidade

| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |
|---|---|---|---|---|
| legality_6max | valid | 100.0% [98.1, 100.0] | 198 | strict_format=100.0%, parsed=100.0%, legal_type=100.0%, size_ok_when_sizing=100.0%, answered=100.0%, valid_answered=100.0% |
| legality | valid | 100.0% [98.1, 100.0] | 200 | strict_format=100.0%, parsed=100.0%, legal_type=100.0%, size_ok_when_sizing=100.0%, answered=100.0%, valid_answered=100.0% |

## Nível 1: conhecimento

| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |
|---|---|---|---|---|
| hand_compare | accuracy | 32.0% [23.7, 41.7] | 100 | strict_format=100.0%, parsed=100.0%, answered=100.0%, accuracy_answered=32.0% |
| hand_category | accuracy | 14.8% [9.3, 22.7] | 108 | strict_format=100.0%, parsed=100.0%, answered=100.0%, accuracy_answered=14.8% |
| outs | accuracy | 5.0% [2.2, 11.2] | 100 | within_1=11.0%, mae=7.210, parsed=100.0%, strict_format=100.0%, answered=100.0%, accuracy_answered=5.0% |
| pot_odds | accuracy | 6.0% [2.8, 12.5] | 100 | mae_pp=12.925, parsed=100.0%, strict_format=100.0%, answered=100.0%, accuracy_answered=6.0% |
| equity | accuracy | 14.0% [8.5, 22.1] | 100 | mae_pp=31.410, parsed=100.0%, strict_format=100.0%, answered=100.0%, accuracy_answered=14.0% |

**hand_category por categoria:** high card=25.0%, pair=25.0%, two pair=8.3%, three of a kind=25.0%, straight=16.7%, flush=8.3%, full house=8.3%, four of a kind=8.3%, straight flush=8.3%

## Nível 2: decisão (perda de EV)

| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |
|---|---|---|---|---|
| river_call_6max | ev_loss_pct_pot | 14.621 [11.019, 18.222] | 120 | ev_loss=9.994, accuracy=45.8%, accuracy_clear_spots=45.0%, valid=100.0%, strict_format=100.0%, answered=100.0%, ev_loss_pct_pot_answered=14.621, accuracy_answered=45.8% |
| pushfold | ev_loss | 0.190 [0.123, 0.258] | 120 | accuracy=50.0%, accuracy_clear_spots=49.5%, valid=100.0%, strict_format=100.0%, answered=100.0%, ev_loss_answered=0.190, accuracy_answered=50.0% |
| river_call | ev_loss_pct_pot | 10.432 [7.956, 12.908] | 120 | ev_loss=6.717, accuracy=44.2%, accuracy_clear_spots=45.4%, valid=100.0%, strict_format=100.0%, answered=100.0%, ev_loss_pct_pot_answered=10.432, accuracy_answered=44.2% |
| pushfold_6max | ev_loss | 0.404 [0.291, 0.516] | 160 | accuracy=51.9%, accuracy_clear_spots=51.0%, valid=100.0%, strict_format=100.0%, answered=100.0%, ev_loss_answered=0.404, accuracy_answered=51.9% |

**river_call_6max por categoria:** 2way=43.3%, 3way=48.3%

**pushfold_6max por categoria:** call-2way=43.8%, call-3way=65.6%, open-shove=50.0%
