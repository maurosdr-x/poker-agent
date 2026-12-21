# PokerBench: pilot-qwen3-8b

```
{
  "model": "tinker://0b90ec32-1a14-5a7d-8bda-fe42bb2cde8d:train:0/sampler_weights/pilot-qwen3-8b-final",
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

**Overall (média pré/pós-flop, como no paper): EM 42.75% | AA 51.00%**

| Recorte | n | EM | AA | Parse | Formato estrito | Erro rel. do valor (bet/raise) |
|---|---|---|---|---|---|---|
| all_micro | 400 | 42.8% [38.0, 47.6] | 51.0% [46.1, 55.9] | 100.0% [99.0, 100.0] | 100.0% [99.0, 100.0] | 19.8% |
| preflop | 200 | 32.5% [26.4, 39.3] | 49.0% [42.2, 55.9] | 100.0% [98.1, 100.0] | 100.0% [98.1, 100.0] | 19.8% |
| postflop | 200 | 53.0% [46.1, 59.8] | 53.0% [46.1, 59.8] | 100.0% [98.1, 100.0] | 100.0% [98.1, 100.0] | - |
| flop | 16 | 43.8% [23.1, 66.8] | 43.8% [23.1, 66.8] | 100.0% [80.6, 100.0] | 100.0% [80.6, 100.0] | - |
| turn | 85 | 58.8% [48.2, 68.7] | 58.8% [48.2, 68.7] | 100.0% [95.7, 100.0] | 100.0% [95.7, 100.0] | - |
| river | 99 | 49.5% [39.9, 59.2] | 49.5% [39.9, 59.2] | 100.0% [96.3, 100.0] | 100.0% [96.3, 100.0] | - |

## Matriz de confusão (linhas = gabarito, colunas = previsto)

| | fold | check | call | aggr | unparsed |
|---|---|---|---|---|---|
| **fold** | 46 | 0 | 52 | 9 | 0 |
| **check** | 0 | 47 | 0 | 45 | 0 |
| **call** | 17 | 0 | 76 | 6 | 0 |
| **aggr** | 17 | 22 | 28 | 35 | 0 |

## Referência do paper (arXiv 2501.08328, Tabela 2)

| Modelo | EM | AA | EM pré-flop | EM pós-flop |
|---|---|---|---|---|
| Llama-3-8B fine-tuned | 78.26 | 80.64 | 80.1 | 76.52 |
| Llama-2-7B fine-tuned | 78.11 | 79.91 | 79.8 | 76.52 |
| Gemma-2B fine-tuned | 51.84 | 62.74 | 62.7 | 41.57 |
| GPT-4 5-shot | 53.55 | 65.54 | 55.0 | 52.18 |
| Llama-3-8B 5-shot | 26.02 | 40.03 | 37.77 | 14.96 |

Notas: EM exige mesma ação e mesmo valor (comparação numérica, `raise 3` = `raise 3.0`). AA junta bet/raise/all-in numa classe só, como as 4 classes balanceadas do paper; a definição exata do paper pode diferir um pouco, então compare com cautela. 'all_micro' pesa cada item igual (o pós-flop domina); 'Overall' é a média simples pré/pós-flop.
