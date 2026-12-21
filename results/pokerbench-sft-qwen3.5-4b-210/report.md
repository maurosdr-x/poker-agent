# PokerBench: sft-qwen3.5-4b-210

```
{
  "model": "tinker://425ea225-9ef2-516d-81e0-f51869b7a7a1:train:0/sampler_weights/sft-qwen3.5-4b-210-final",
  "split": "both",
  "limit": null,
  "seed": 0,
  "temperature": 0.0,
  "max_tokens": 16,
  "thinking": false,
  "system_prompt": null,
  "n": 11000
}
```

**Overall (média pré/pós-flop, como no paper): EM 77.99% | AA 80.82%**

| Recorte | n | EM | AA | Parse | Formato estrito | Erro rel. do valor (bet/raise) |
|---|---|---|---|---|---|---|
| all_micro | 11000 | 70.3% [69.4, 71.1] | 72.2% [71.3, 73.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 4.2% |
| preflop | 1000 | 87.4% [85.2, 89.3] | 91.4% [89.5, 93.0] | 100.0% [99.6, 100.0] | 100.0% [99.6, 100.0] | 1.4% |
| postflop | 10000 | 68.6% [67.7, 69.5] | 70.2% [69.3, 71.1] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 5.0% |
| flop | 635 | 69.8% [66.1, 73.2] | 73.5% [70.0, 76.8] | 100.0% [99.4, 100.0] | 100.0% [99.4, 100.0] | 27.2% |
| turn | 4097 | 70.2% [68.8, 71.6] | 72.2% [70.8, 73.5] | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 3.9% |
| river | 5268 | 67.2% [65.9, 68.4] | 68.4% [67.1, 69.6] | 100.0% [99.9, 100.0] | 100.0% [99.9, 100.0] | 1.8% |

## Matriz de confusão (linhas = gabarito, colunas = previsto)

| | fold | check | call | aggr | unparsed |
|---|---|---|---|---|---|
| **fold** | 2345 | 0 | 335 | 70 | 0 |
| **check** | 0 | 2665 | 0 | 85 | 0 |
| **call** | 550 | 0 | 1869 | 331 | 0 |
| **aggr** | 253 | 853 | 585 | 1059 | 0 |

## Referência do paper (arXiv 2501.08328, Tabela 2)

| Modelo | EM | AA | EM pré-flop | EM pós-flop |
|---|---|---|---|---|
| Llama-3-8B fine-tuned | 78.26 | 80.64 | 80.1 | 76.52 |
| Llama-2-7B fine-tuned | 78.11 | 79.91 | 79.8 | 76.52 |
| Gemma-2B fine-tuned | 51.84 | 62.74 | 62.7 | 41.57 |
| GPT-4 5-shot | 53.55 | 65.54 | 55.0 | 52.18 |
| Llama-3-8B 5-shot | 26.02 | 40.03 | 37.77 | 14.96 |

Notas: EM exige mesma ação e mesmo valor (comparação numérica, `raise 3` = `raise 3.0`). AA junta bet/raise/all-in numa classe só, como as 4 classes balanceadas do paper; a definição exata do paper pode diferir um pouco, então compare com cautela. 'all_micro' pesa cada item igual (o pós-flop domina); 'Overall' é a média simples pré/pós-flop.
