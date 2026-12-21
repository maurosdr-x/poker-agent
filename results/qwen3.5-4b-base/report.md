# Boletim de evals: qwen3.5-4b-base

- Agente: `{"agent": "tinker", "model": "Qwen/Qwen3.5-4B", "thinking": false, "temperature": 0.0, "max_tokens": 4096}`
- Data: 2026-12-16T00:00:36  |  amostras por item: 1

Intervalos entre colchetes = IC 95%. `ev_loss` e `mae` -> menor é melhor; o resto -> maior é melhor.
`answered` = deu resposta utilizável (não cortada). `*_answered` = a nota só nesses itens: separa "não respondeu" de "jogou mal".

## Nível 0: formato e legalidade

| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |
|---|---|---|---|---|
| legality | valid | 86.0% [80.5, 90.1] | 200 | strict_format=82.0%, parsed=89.5%, legal_type=87.5%, size_ok_when_sizing=91.7%, answered=82.0%, valid_answered=100.0%, **truncadas=22%**, tokens/resp=2244 |

## Nível 1: conhecimento

| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |
|---|---|---|---|---|
| hand_compare | accuracy | 75.0% [65.7, 82.5] | 100 | strict_format=94.0%, parsed=97.0%, answered=94.0%, accuracy_answered=77.7%, **truncadas=6%**, tokens/resp=1798 |
| hand_category | accuracy | 88.9% [81.6, 93.5] | 108 | strict_format=99.1%, parsed=99.1%, answered=99.1%, accuracy_answered=89.7%, **truncadas=1%**, tokens/resp=759 |
| outs | accuracy | 9.0% [4.8, 16.2] | 100 | within_1=20.0%, mae=8.733, parsed=75.0%, strict_format=13.0%, answered=13.0%, accuracy_answered=23.1%, **truncadas=88%**, tokens/resp=3980 |
| pot_odds | accuracy | 97.0% [91.5, 99.0] | 100 | mae_pp=0.116, parsed=98.0%, strict_format=98.0%, answered=98.0%, accuracy_answered=99.0%, **truncadas=2%**, tokens/resp=692 |
| equity | accuracy | 9.0% [4.8, 16.2] | 100 | mae_pp=54243.857, parsed=66.0%, strict_format=0.0%, answered=0.0%, accuracy_answered=-, **truncadas=100%**, tokens/resp=4096 |

**hand_category por categoria:** high card=83.3%, pair=100.0%, two pair=91.7%, three of a kind=91.7%, straight=91.7%, flush=83.3%, full house=100.0%, four of a kind=91.7%, straight flush=66.7%

## Nível 2: decisão (perda de EV)

| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |
|---|---|---|---|---|
| pushfold | ev_loss | 0.262 [0.196, 0.329] | 120 | accuracy=39.2%, accuracy_clear_spots=32.0%, valid=74.2%, strict_format=70.0%, answered=70.0%, ev_loss_answered=0.205, accuracy_answered=53.6%, **truncadas=31%**, tokens/resp=2627 |
| river_call | ev_loss_pct_pot | 15.454 [12.877, 18.030] | 120 | ev_loss=9.618, accuracy=13.3%, accuracy_clear_spots=13.9%, valid=32.5%, strict_format=31.7%, answered=31.7%, ev_loss_pct_pot_answered=8.611, accuracy_answered=39.5%, **truncadas=68%**, tokens/resp=3618 |
