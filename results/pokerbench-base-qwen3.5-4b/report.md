# PokerBench: base-qwen3.5-4b

```
{
  "model": "Qwen/Qwen3.5-4B",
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

**Overall (média pré/pós-flop, como no paper): EM 43.00% | AA 46.50%**

| Recorte | n | EM | AA | Parse | Formato estrito | Erro rel. do valor (bet/raise) |
|---|---|---|---|---|---|---|
| all_micro | 400 | 43.0% [38.2, 47.9] | 46.5% [41.7, 51.4] | 100.0% [99.0, 100.0] | 94.0% [91.2, 95.9] | 36.5% |
| preflop | 200 | 40.5% [33.9, 47.4] | 46.5% [39.7, 53.4] | 100.0% [98.1, 100.0] | 92.0% [87.4, 95.0] | 36.5% |
| postflop | 200 | 45.5% [38.7, 52.4] | 46.5% [39.7, 53.4] | 100.0% [98.1, 100.0] | 96.0% [92.3, 98.0] | - |
| flop | 16 | 43.8% [23.1, 66.8] | 50.0% [28.0, 72.0] | 100.0% [80.6, 100.0] | 93.8% [71.7, 98.9] | - |
| turn | 85 | 47.1% [36.8, 57.6] | 48.2% [37.9, 58.7] | 100.0% [95.7, 100.0] | 91.8% [84.0, 96.0] | - |
| river | 99 | 44.4% [35.0, 54.3] | 44.4% [35.0, 54.3] | 100.0% [96.3, 100.0] | 100.0% [96.3, 100.0] | - |

## Matriz de confusão (linhas = gabarito, colunas = previsto)

| | fold | check | call | aggr | unparsed |
|---|---|---|---|---|---|
| **fold** | 48 | 0 | 43 | 16 | 0 |
| **check** | 11 | 74 | 1 | 6 | 0 |
| **call** | 31 | 0 | 50 | 18 | 0 |
| **aggr** | 26 | 20 | 42 | 14 | 0 |

## Referência do paper (arXiv 2501.08328, Tabela 2)

| Modelo | EM | AA | EM pré-flop | EM pós-flop |
|---|---|---|---|---|
| Llama-3-8B fine-tuned | 78.26 | 80.64 | 80.1 | 76.52 |
| Llama-2-7B fine-tuned | 78.11 | 79.91 | 79.8 | 76.52 |
| Gemma-2B fine-tuned | 51.84 | 62.74 | 62.7 | 41.57 |
| GPT-4 5-shot | 53.55 | 65.54 | 55.0 | 52.18 |
| Llama-3-8B 5-shot | 26.02 | 40.03 | 37.77 | 14.96 |

Notas: EM exige mesma ação e mesmo valor (comparação numérica, `raise 3` = `raise 3.0`). AA junta bet/raise/all-in numa classe só, como as 4 classes balanceadas do paper; a definição exata do paper pode diferir um pouco, então compare com cautela. 'all_micro' pesa cada item igual (o pós-flop domina); 'Overall' é a média simples pré/pós-flop.
