# PokerBench: base-qwen3-8b

```
{
  "model": "Qwen/Qwen3-8B",
  "split": "both",
  "limit": 200,
  "seed": 0,
  "temperature": 0.0,
  "max_tokens": 16,
  "thinking": false,
  "system_prompt": null,
  "n": 400
}
```

**Overall (média pré/pós-flop, como no paper): EM 25.75% | AA 32.25%**

| Recorte | n | EM | AA | Parse | Formato estrito | Erro rel. do valor (bet/raise) |
|---|---|---|---|---|---|---|
| all_micro | 400 | 25.8% [21.7, 30.3] | 32.2% [27.9, 37.0] | 100.0% [99.0, 100.0] | 33.2% [28.8, 38.0] | 55.0% |
| preflop | 200 | 27.0% [21.3, 33.5] | 29.0% [23.2, 35.6] | 100.0% [98.1, 100.0] | 52.5% [45.6, 59.3] | - |
| postflop | 200 | 24.5% [19.1, 30.9] | 35.5% [29.2, 42.3] | 100.0% [98.1, 100.0] | 14.0% [9.9, 19.5] | 55.0% |
| flop | 16 | 62.5% [38.6, 81.5] | 68.8% [44.4, 85.8] | 100.0% [80.6, 100.0] | 18.8% [6.6, 43.0] | 33.3% |
| turn | 85 | 30.6% [21.8, 41.0] | 37.6% [28.1, 48.3] | 100.0% [95.7, 100.0] | 5.9% [2.5, 13.0] | 58.3% |
| river | 99 | 13.1% [7.8, 21.2] | 28.3% [20.4, 37.8] | 100.0% [96.3, 100.0] | 20.2% [13.5, 29.2] | 56.6% |

## Matriz de confusão (linhas = gabarito, colunas = previsto)

| | fold | check | call | aggr | unparsed |
|---|---|---|---|---|---|
| **fold** | 0 | 1 | 104 | 2 | 0 |
| **check** | 0 | 3 | 42 | 47 | 0 |
| **call** | 0 | 0 | 99 | 0 | 0 |
| **aggr** | 1 | 8 | 66 | 27 | 0 |

## Referência do paper (arXiv 2501.08328, Tabela 2)

| Modelo | EM | AA | EM pré-flop | EM pós-flop |
|---|---|---|---|---|
| Llama-3-8B fine-tuned | 78.26 | 80.64 | 80.1 | 76.52 |
| Llama-2-7B fine-tuned | 78.11 | 79.91 | 79.8 | 76.52 |
| Gemma-2B fine-tuned | 51.84 | 62.74 | 62.7 | 41.57 |
| GPT-4 5-shot | 53.55 | 65.54 | 55.0 | 52.18 |
| Llama-3-8B 5-shot | 26.02 | 40.03 | 37.77 | 14.96 |

Notas: EM exige mesma ação e mesmo valor (comparação numérica, `raise 3` = `raise 3.0`). AA junta bet/raise/all-in numa classe só, como as 4 classes balanceadas do paper; a definição exata do paper pode diferir um pouco, então compare com cautela. 'all_micro' pesa cada item igual (o pós-flop domina); 'Overall' é a média simples pré/pós-flop.
