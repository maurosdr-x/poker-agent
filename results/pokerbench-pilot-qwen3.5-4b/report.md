# PokerBench: pilot-qwen3.5-4b

```
{
  "model": "tinker://3979b00f-1fe4-55ea-8c65-97c0f4c64b42:train:0/sampler_weights/pilot-qwen3.5-4b-final",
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

**Overall (média pré/pós-flop, como no paper): EM 66.75% | AA 74.25%**

| Recorte | n | EM | AA | Parse | Formato estrito | Erro rel. do valor (bet/raise) |
|---|---|---|---|---|---|---|
| all_micro | 400 | 66.8% [62.0, 71.2] | 74.2% [69.7, 78.3] | 100.0% [99.0, 100.0] | 100.0% [99.0, 100.0] | 13.7% |
| preflop | 200 | 70.5% [63.8, 76.4] | 85.5% [80.0, 89.7] | 100.0% [98.1, 100.0] | 100.0% [98.1, 100.0] | 13.7% |
| postflop | 200 | 63.0% [56.1, 69.4] | 63.0% [56.1, 69.4] | 100.0% [98.1, 100.0] | 100.0% [98.1, 100.0] | - |
| flop | 16 | 62.5% [38.6, 81.5] | 62.5% [38.6, 81.5] | 100.0% [80.6, 100.0] | 100.0% [80.6, 100.0] | - |
| turn | 85 | 68.2% [57.7, 77.2] | 68.2% [57.7, 77.2] | 100.0% [95.7, 100.0] | 100.0% [95.7, 100.0] | - |
| river | 99 | 58.6% [48.7, 67.8] | 58.6% [48.7, 67.8] | 100.0% [96.3, 100.0] | 100.0% [96.3, 100.0] | - |

## Matriz de confusão (linhas = gabarito, colunas = previsto)

| | fold | check | call | aggr | unparsed |
|---|---|---|---|---|---|
| **fold** | 92 | 0 | 12 | 3 | 0 |
| **check** | 3 | 89 | 0 | 0 | 0 |
| **call** | 17 | 0 | 76 | 6 | 0 |
| **aggr** | 10 | 24 | 28 | 40 | 0 |

## Referência do paper (arXiv 2501.08328, Tabela 2)

| Modelo | EM | AA | EM pré-flop | EM pós-flop |
|---|---|---|---|---|
| Llama-3-8B fine-tuned | 78.26 | 80.64 | 80.1 | 76.52 |
| Llama-2-7B fine-tuned | 78.11 | 79.91 | 79.8 | 76.52 |
| Gemma-2B fine-tuned | 51.84 | 62.74 | 62.7 | 41.57 |
| GPT-4 5-shot | 53.55 | 65.54 | 55.0 | 52.18 |
| Llama-3-8B 5-shot | 26.02 | 40.03 | 37.77 | 14.96 |

Notas: EM exige mesma ação e mesmo valor (comparação numérica, `raise 3` = `raise 3.0`). AA junta bet/raise/all-in numa classe só, como as 4 classes balanceadas do paper; a definição exata do paper pode diferir um pouco, então compare com cautela. 'all_micro' pesa cada item igual (o pós-flop domina); 'Overall' é a média simples pré/pós-flop.
