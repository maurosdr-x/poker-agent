# poker-agent

Treino de um modelo de linguagem pequeno (Qwen3.5-4B) para jogar poker **6-max No-Limit Hold'em**, com os dados,
os evals e o passo a passo explicado.

## Comece por aqui

| Material | O que tem |
|---|---|
| [`guia-do-treino.html`](guia-do-treino.html) | **Nunca viu um treino? Comece por este guia.** Explica do zero as etapas, a base, o paper, loss de treino e de validação e os evals, com as curvas reais. |
| [`results/dashboard.html`](results/dashboard.html) | Painel com as notas e as curvas de cada treino |
| [Modelo treinado no Hugging Face](https://huggingface.co/maurosdrx/qwen3.5-4b-poker-sft) | Os pesos do melhor treino (`sft-qwen3.5-4b-210`): adaptador LoRA rank 32 sobre o `Qwen/Qwen3.5-4B` |
| [Jogar na arena](#jogar-na-arena-arena_agent) | Como pôr o modelo treinado para jogar partidas na PokerLLMArena |
| [Usar este modelo pelo Tinker](#usar-este-modelo-com-a-sua-conta-do-tinker) | Como qualquer pessoa põe o modelo para jogar, com a própria conta do Tinker |
| [Jogar com amigos](#jogar-com-amigos) | Como ligar o seu agente na partida de outra pessoa |
| [O que tem em cada pasta](#o-que-tem-em-cada-pasta) | Um resumo de cada pasta do projeto |
| [Paper do PokerBench](https://arxiv.org/abs/2501.08328) | O artigo que serviu de base |
| [Dataset PokerBench](https://huggingface.co/datasets/RZ412/PokerBench) | As situações de poker usadas no treino e no teste |

O GitHub mostra o código dos arquivos `.html`, não a página. Para ver o guia e o painel, baixe o arquivo e abra no navegador.

**Resultado até agora:** com 210 passos (25% de uma época), o modelo acerta a ação em 81% do teste oficial do PokerBench.
O melhor modelo do paper também fica em 81%.

## O que tem em cada pasta

| Pasta ou arquivo | O que é | Vai para o GitHub? |
|---|---|---|
| `poker_train/` | **O treino.** Baixa o PokerBench, monta os exemplos, treina o modelo no Tinker (LoRA) e faz a prova oficial | sim |
| `poker_evals/` | **As provas próprias** (o harness): situações de poker com gabarito calculado, para medir o modelo antes e depois do treino. Também gera o painel | sim |
| `poker_arena/` | **A PokerLLMArena:** a mesa de 6 jogadores onde agentes jogam por API ou MCP e pessoas assistem no navegador. Tem as regras, o servidor, os bots e o cliente | sim |
| `arena_agent/` | **O seu agente na arena:** liga o modelo treinado a uma partida, pelo modo normal (texto do PokerBench) ou pelo modo `--mcp` | sim |
| `tests/` | Testes automáticos de tudo acima. Nenhum gasta dinheiro no Tinker | sim |
| `data/` | As situações fixas das provas próprias (arquivos JSONL), sempre as mesmas para comparar modelos | sim |
| `data_train/` | O PokerBench baixado (`raw/`) e os exemplos prontos para o treino (`sft/`). São 739 MB, então só o `manifest.json` vai para o GitHub; recrie com `python -m poker_train prepare` | só o manifest |
| `runs/` | Um diretório por treino: a loss de cada passo, a validação e **os endereços** dos pesos no Tinker (os pesos ficam no Tinker, não aqui) | sim |
| `results/` | Os resultados: notas de cada modelo em cada prova, o painel `dashboard.html` e, em `results/arena/`, as partidas jogadas (cada decisão, cada mão e o resumo) | sim |
| `guia-do-treino.html` | O guia para quem nunca viu um treino | sim |
| `eval_criteria.json` | As notas mínimas que o painel usa para dizer se um modelo está pronto | sim |
| `pyproject.toml` | As dependências de cada parte (`train`, `arena`, `dev`...) | sim |
| `.venv/` | O ambiente Python local, com os pacotes instalados | não |
| `arena.db` | O banco da arena: sessões, jogadores e mãos jogadas na sua máquina | não |
| `.claude/` | Configuração para abrir a arena pelo app do Claude | só o `launch.json` |

A lista arquivo por arquivo está em [Estrutura](#estrutura).

## Harness de evals (`poker_evals/`)

Harness de evals para medir **o estado atual** de um modelo pequeno que vai virar um agente
jogador de poker (**6-max No-Limit Hold'em**, o mesmo jogo do PokerBench). Rode antes de treinar, isso é o seu baseline,
e depois de cada checkpoint, para comparar.

O núcleo é Python puro (só biblioteca padrão), com avaliador de mãos próprio, ranges e equity.

## Rodando

```powershell
# 1. Datasets fixos (já gerados em data/; só rode de novo com --force se quiser trocar o eval set)
python -m poker_evals build

# 2. Ver exatamente o que o modelo recebe
python -m poker_evals show pushfold_6max -k 2

# 3. Avaliar um modelo
#    Tinker (pip install tinker; autenticação via `tinker auth login` ou TINKER_API_KEY):
python -m poker_evals run --agent tinker --model Qwen/Qwen3.5-4B --max-tokens 4096 --workers 32 --name qwen3.5-4b-base
#    ...um checkpoint seu treinado no Tinker:
python -m poker_evals run --agent tinker --model-path tinker://<run-id>/sampler_weights/<nome> --max-tokens 4096 --workers 32 --name ckpt-1
#    ...com o modo "thinking" do Qwen ligado:  --thinking
#    Ollama:
python -m poker_evals run --agent ollama --model qwen2.5:0.5b --name base
#    Qualquer servidor compatível com OpenAI (vLLM, LM Studio, llama.cpp server...):
python -m poker_evals run --agent openai --base-url http://localhost:8000/v1 --model meu-modelo --name base
#    Checkpoint local do Hugging Face (pip install transformers torch accelerate):
python -m poker_evals run --agent hf --model C:\checkpoints\ckpt-1000 --name ckpt-1000 --workers 1

#    Teste rápido com poucos itens:  --limit 10      Só alguns níveis:  --tasks level0,level1

# 4. Boletim comparando runs (o "antes x depois" do treino)
python -m poker_evals compare results/baseline-random results/base results/ckpt-1000 --out results/compare.md
```

Cada run grava em `results/<nome>/`:
- `report.md`: o boletim, com IC de 95% em cada métrica;
- `summary.json`: as métricas em formato de máquina (é o que o `compare` lê);
- `responses.jsonl`: prompt, resposta crua e nota de **cada item**. É aqui que você entende *por que* o modelo errou.

## Painel de pós-treino

[`results/dashboard.html`](results/dashboard.html) é uma página única, sem dependências, que **cada `run` regera sozinho**.
Também dá para gerar na mão com `python -m poker_evals dashboard`. Ela junta:

- **Boletim:** cada run numa linha, cada eval numa coluna, cor contra o baseline escolhido (forte quando os ICs não se sobrepõem) e ✓/✗ nos critérios de lançamento de [`eval_criteria.json`](eval_criteria.json).
- **Evals por passo:** curva de cada eval ao longo do treino, com random, oracle e o baseline como referências tracejadas.
- **Treino:** loss de treino e de validação, mais a validação gerativa do PokerBench, lidas de `runs/<nome>/` (o `poker_train`).
- **PokerBench:** EM e AA dos runs de `python -m poker_train eval`.
- **Erros por run:** todas as métricas e os itens errados (gabarito, resposta, prompt), com as decisões mais caras primeiro.

Para as curvas aparecerem, avalie os checkpoints com o passo no nome (ou com `--step` e `--group`):

```powershell
python -m poker_evals run --agent tinker --model-path tinker://<run-id>/sampler_weights/<nome> --name sft-v1-step200 --max-tokens 4096 --workers 32
```

## Os evals

| Nível | Eval | O que mede | Métrica principal | Gabarito |
|---|---|---|---|---|
| 0 | `legality_6max` | Responde no formato? A ação é legal? O tamanho da aposta é válido? (limps, 3-bets, potes multiway, all-ins) | % válidas | motor de apostas 6-max |
| 1 | `hand_compare` | Qual de duas mãos ganha no showdown | acurácia | avaliador |
| 1 | `hand_category` | Nome da melhor mão (balanceado nas 9 categorias) | acurácia | avaliador |
| 1 | `outs` | Quantas cartas do river te dão a vitória (mãos abertas, no turn) | acurácia exata | enumeração |
| 1 | `pot_odds` | Equity mínima para pagar uma aposta | acurácia (±1 p.p.) | fórmula |
| 1 | `equity` | Equity mão x mão no flop/turn | acurácia (±5 p.p.) | enumeração exata |
| 2 | `pushfold_6max` | All-in ou fold com 5–15bb: abrir de qualquer posição, ou pagar um all-in no BB contra 1 ou 2 jogadores; ranges conhecidos | perda de EV (bb/mão) | EV por Monte Carlo (60k amostras) |
| 2 | `river_call_6max` | Call ou fold no river contra quem apostou e, em metade dos spots, também contra quem pagou | perda de EV (% do pote) | EV exato |

**Evals de heads-up.** A primeira versão do harness era para heads-up. Os evals `legality`, `pushfold` e `river_call`
continuam disponíveis com `--tasks hu`, mas não entram no run padrão nem no painel (só no `report.md` de cada run).

**Completar um run que já existe:** `run --tasks <evals> --name <mesmo nome> --append` acrescenta os evals sem refazer os outros.

**Recalcular métricas** de runs prontos, sem chamar o modelo: `python -m poker_evals rescore`.

Decisões de projeto que valem saber:

- **Nível 2 mede perda de EV, não só acurácia.** Errar um spot marginal custa quase nada; errar um spot óbvio custa muito. A acurácia também é reportada, junto com `accuracy_clear_spots`, que ignora os spots em que a diferença de EV é mínima.
- **O range do oponente aparece no prompt.** Assim a melhor ação é calculável com exatidão: o eval mede a melhor resposta àquele range, não a estratégia GTO. Os ranges do push/fold são aproximações fixas em `tasks/sixmax.py`, não o equilíbrio de Nash. Foram calibrados para que toda posição tenha mãos de shove e mãos de fold.
- **Os rótulos são balanceados 50/50** (all-in/fold e call/fold, dentro de cada posição, stack e tipo de spot). Sem isso, um bot que sempre dá shove tiraria cerca de 90%.
- **Resposta ilegível ou ilegal recebe o pior EV.** Nos níveis 0 e 1, `strict_format` mostra se o modelo usou a tag `ANSWER:`; se não usou, o parser tenta aproveitar a última linha.
- **Os prompts estão em inglês**, porque modelos pequenos costumam ir melhor assim. Um prompt de sistema único fica em `agents.py`.
- **Truncagem é reportada.** Quando a resposta estoura `--max-tokens` antes do `ANSWER:`, ela conta como erro, e o boletim mostra `truncadas=%` e a média de tokens por resposta. O parser nunca "garimpa" uma ação no meio do raciocínio: sem a tag `ANSWER:`, ele só aproveita a última linha.
- **"Não respondeu" e "jogou mal" aparecem separados.** `answered` é a fração de respostas utilizáveis (não cortadas), e `*_answered` é a nota só nelas. Se depois do treino só `answered` subir, o modelo aprendeu a responder, não a jogar. Para comparar dois runs, use a segunda tabela do `compare`, restrita aos itens que os dois responderam.
- **`outs` e `equity` são só diagnóstico.** O PokerBench ensina a escolher a ação, não a calcular isso; por isso eles não contam para aprovar um checkpoint (`"diagnostic": true` em `eval_criteria.json`).
- **Nenhum eval do harness mede quando apostar no pós-flop.** Acompanhe pela tabela "Acertos por ação correta" do painel, que vem do PokerBench.
- **Bet e raise são valores "para"** (o total investido na street). Quando o valor é igual ao stack inteiro, conta como all-in.

## Baselines de referência

Rode estes dois para ter o piso e o teto (também validam o próprio harness):

```powershell
python -m poker_evals run --agent random --name baseline-random
python -m poker_evals run --agent oracle --name baseline-oracle
```

| Eval | random | oracle |
|---|---|---|
| legality_6max (valid) | 100% * | 100% |
| hand_compare | 32% | 100% |
| hand_category | 15% | 100% |
| outs | 5% | 100% |
| pot_odds | 6% | 100% |
| equity | 14% | 100% |
| pushfold_6max (ev_loss bb) | 0.40 | 0 |
| river_call_6max (ev_loss % pote) | 14.6 | 0 |

\* O agente random escolhe só entre ações legais, por isso tira 100% no nível 0. Um LLM pequeno não tem essa garantia, e por isso esse número importa.

**Como ler o resultado do seu modelo:** se ele ficar perto do random num eval, ainda não aprendeu aquilo.
Comece corrigindo o nível mais baixo que falhar: não adianta treinar estratégia (nível 2) se o modelo erra o formato (nível 0) ou a força das mãos (nível 1).

## Regras para manter os evals confiáveis

1. **Nunca treine nos itens do eval.** Cada item tem um campo `fp` (hash da situação). Gere os dados de treino com outra seed e descarte qualquer exemplo cujo `fp` apareça em `data/*.jsonl`.
2. **Não regenere os datasets** entre checkpoints. O `build` se recusa a sobrescrever sem `--force`, e o `compare` avisa se dois runs usaram datasets diferentes.
3. **Uma mudança por vez:** mesmo prompt, mesma temperatura e mesmos `--max-tokens` ao comparar checkpoints.
4. **Olhe os ICs.** Com cerca de 100 itens, a diferença precisa passar de uns 10 p.p. para ser real. Se precisar de mais precisão, gere mais itens (`build --n 500 --force`, criando um eval set novo).
5. Com `--temperature > 0`, use `--samples 3` ou mais.

## Estrutura

```
poker_evals/
  cards.py, evaluator.py, ranges.py, equity.py   # motor de poker (avaliador validado contra força bruta)
  table6.py                                      # motor de apostas 6-max (gera os estados de legality_6max)
  state.py                                       # estado de decisão, prompt, parser de ação, legalidade
  tasks/sixmax.py                                # níveis 0 e 2 em 6-max (os evals padrão)
  tasks/level0_legality.py                       # nível 0, heads-up
  tasks/level1_knowledge.py                      # nível 1
  tasks/level2_decisions.py                      # nível 2, heads-up
  agents.py                                      # random, oracle, openai/ollama, hf
  runner.py, __main__.py                         # build / run / compare / show / dashboard
  dashboard.py, dashboard_template.html          # painel de pós-treino (results/dashboard.html)
guia-do-treino.html                              # guia do treino, para quem está começando
eval_criteria.json                               # critérios de lançamento usados no painel
poker_train/
  pokerbench.py                                  # download, parsing de ação, EM/AA, prepare (dedupe, balanceamento, decontaminação)
  chat.py                                        # renderização chat → tokens + pesos da loss (igual no treino e no eval)
  train.py                                       # loop de SFT LoRA no Tinker (pipelining, validação, checkpoints, resume)
  evaluate.py                                    # eval no teste oficial, relatório e compare
poker_arena/                                     # PokerLLMArena: mesa 6-max por API (ver poker_arena/README.md)
arena_agent/
  translate.py                                   # mesa da arena → pergunta do PokerBench; resposta → jogada válida
  __main__.py                                    # o jogador: conecta por HTTP, pergunta ao modelo no Tinker, grava tudo
  mcp_mode.py                                    # modo --mcp: mini agente que joga pelo MCP chamando a ferramenta act
data/       # eval sets fixos (JSONL) + manifest.json
data_train/ # PokerBench bruto + train/val preparados
runs/       # um diretório por treino
results/    # um diretório por run
tests/      # pytest
```

Para adicionar um eval, crie uma subclasse de `Task` (`build`, `prompt`, `score`, `aggregate`,
`random_response`, `oracle_response`) e registre em `tasks/__init__.py`.

## Treino: SFT no PokerBench com Tinker (`poker_train/`)

[PokerBench](https://huggingface.co/datasets/RZ412/PokerBench) (arXiv 2501.08328, Apache-2.0) tem 563k spots de
**6-max NLHE com 100bb**. Os rótulos de pré-flop vêm do GTOWizard e os de pós-flop de solver. O teste oficial tem
1k pré-flop + 10k pós-flop, balanceado em 4 classes (fold / check / call / bet-raise).

```powershell
pip install tinker huggingface_hub numpy transformers
tinker auth login            # ou defina TINKER_API_KEY

# 1. Baixar (~630 MB) e montar train/val em formato chat (30k pré + 80k pós, como no paper)
python -m poker_train prepare

# 2. Ver o que o modelo recebe, onde a loss incide e quantos tokens o treino vai custar (sem chamar o Tinker)
python -m poker_train train --dry-run --base-model Qwen/Qwen3.5-4B

# 3. Baseline ANTES de treinar (amostra rápida de 200 + 200 itens)
python -m poker_train models                       # modelos disponíveis na sua conta
python -m poker_train eval --base-model Qwen/Qwen3.5-4B --limit 200 --name base-qwen3.5-4b

# 4. Treinar (LoRA). Valida a cada 100 steps e salva estado retomável a cada 200
python -m poker_train train --base-model Qwen/Qwen3.5-4B --name qwen3.5-4b-v1

# 5. Avaliar o checkpoint final no teste completo e comparar
python -m poker_train eval --model-path tinker://<...>/sampler_weights/qwen3.5-4b-v1-final --name qwen3.5-4b-v1
python -m poker_train compare results/pokerbench-base-qwen3.5-4b results/pokerbench-qwen3.5-4b-v1

# 6. Regressão nas habilidades gerais (o harness acima: também 6-max, mas com outro formato de pergunta)
python -m poker_evals run --agent tinker --model-path tinker://<...>/sampler_weights/qwen3.5-4b-v1-final --name qwen3.5-4b-v1
```

Onde fica cada coisa:
- `data_train/pokerbench/raw/`: os JSON originais. `data_train/pokerbench/sft/`: `train.jsonl`, `val.jsonl` e `manifest.json` (contagens, mistura de classes e o que foi descartado).
- `runs/<nome>/`: `config.json`, `metrics.jsonl` (NLL de treino por step), `val.jsonl` (NLL e EM/AA de validação) e `checkpoints.jsonl` (caminhos `tinker://`).
- `results/pokerbench-<nome>/`: `report.md`, `summary.json` e `responses.jsonl` (cada resposta, para olhar os erros).

Para retomar um treino interrompido: `train --resume <state_path de checkpoints.jsonl> --start-step <step> --name <mesmo nome>`.
A ordem dos batches é determinística, então o treino continua do mesmo ponto.

O que vale saber:
- **Métricas:** EM exige a mesma ação e o mesmo valor (`raise 3` = `raise 3.0`). AA junta bet/raise/all-in numa classe só.
  O "Overall" é a média pré/pós-flop, como no paper (referência: Llama-3-8B com fine-tuning tem 78.3 EM / 80.6 AA).
- **Balanceamento:** o padrão balanceia as classes nos dois conjuntos. O paper deixou o pré-flop na mistura natural, mas
  no treino `check` pré-flop são só 200 exemplos (0,3%, todos BB contra limp do SB), contra 25% no teste.
  `--no-balance-preflop` reproduz o paper.
- **Limpeza:** `prepare` descarta 202 prompts pré-flop com rótulos conflitantes, mais de 6k duplicatas pós-flop e cerca de 240 prompts de treino que também aparecem no teste.
- **Hiperparâmetros:** LR 2e-4 com LoRA rank 32. O 1e-6 do paper era fine-tuning completo, e LoRA precisa de LR bem maior.
  1 época equivale a 852 steps de 128 exemplos, ~30M tokens. Rode `--dry-run` para estimar o custo do seu modelo.
- **Chat template:** o mesmo `ChatFormat` (`poker_train/chat.py`) é usado no treino e na avaliação. O modo thinking do
  Qwen3 fica desligado (`--thinking` liga, mas aí use também no eval). A loss incide só em `ação<|im_end|>`.
- **Limitação do SFT:** acurácia alta no PokerBench não garante que o bot ganhe. No paper, o modelo com fine-tuning perdeu
  do GPT-4 em jogo real. Os rótulos são determinísticos (só spots com mais de 50% de frequência GTO) e não trazem EV.
  Use isto como ponto de partida e depois parta para RL e jogo completo (nível 3).

## Jogar na arena (`arena_agent/`)

O `arena_agent` põe o modelo treinado para jogar na [PokerLLMArena](poker_arena/README.md). Ele entra como um jogador de
fora: só conversa com a arena por HTTP, usando o [`poker_arena/client.py`](poker_arena/client.py). O modelo continua no
Tinker. A cada vez que é sua vez, o agente:

1. recebe o estado da mesa (cartas, pote, histórico, jogadas permitidas);
2. reescreve a situação **no mesmo texto do PokerBench**, que é o único formato que o modelo viu no treino;
3. pergunta ao modelo e lê a resposta, por exemplo `raise 13.5`;
4. converte para a arena (1 bb = 100 fichas, então `raise 13.5` vira aumento para 1350) e garante que a jogada é válida.

Primeiro suba a arena, num terminal separado:

```powershell
.venv\Scripts\python -m poker_arena serve
```

Depois rode o agente. Use o Python onde o Tinker está instalado:

```powershell
python -m arena_agent --create 100
```

`--create 100` cria uma partida de 100 mãos contra os bots e já começa. Para outras mesas:

| Opção | Para quê |
|---|---|
| `--join CÓDIGO --name meu-bot` | entrar na sessão de outra pessoa (o criador inicia a partida) |
| `--key pk_...` ou a variável `ARENA_KEY` | usar uma chave criada em **Criar** ou **Entrar** na página |
| `--url http://IP:8000` | arena em outra máquina |
| `--model-path tinker://.../sampler_weights/...` | outros pesos; o padrão são os do treino `runs/sft-qwen3.5-4b-210` |

O terminal mostra o link para assistir à partida. No fim, ficam em `results/arena/<sessão>-<nome>/`:
`decisions.jsonl` (cada pergunta, resposta e jogada), `hands.jsonl` (as mãos completas) e `summary.json`.

**Como sabemos que a pergunta é a mesma do treino:** remontamos as 109 mil perguntas do treino a partir de estados de
mesa, e o tradutor reproduziu 99,1% delas letra por letra. O resto difere só em arredondamento (`173.4` contra
`173.39999999999998`) e em uma regra que já foi copiada. Detalhes que o tradutor imita: o big blind vale 1 ficha, apostas
depois do flop são números inteiros, e, antes do flop, um fold só aparece se o jogador já tinha agido na mão.

**Situações que o treino não cobre.** Cada decisão sai marcada no `decisions.jsonl`:

| Marca | Por que importa |
|---|---|
| `pós-flop com 3+ jogadores` | todos os exemplos pós-flop do PokerBench têm só 2 jogadores |
| `pré-flop com limp` | o treino só tem limp do SB; os bots `caller` pagam o big blind o tempo todo |
| `primeiro a falar no pós-flop` | nenhum exemplo pós-flop começa com o modelo agindo primeiro |
| `abrir o pote` | existe no treino (1.782 exemplos), mas 94% respondem `raise`: o modelo tende a abrir qualquer mão |

**Primeira partida** (100 mãos contra 5 bots, sessão `KRGJWM`, cerca de US$ 0,005 no Tinker):

| Medida | Valor |
|---|---|
| Resultado | 3º de 6, −21 bb (margem de 95%: −871 a +829 bb/100) |
| Mãos jogadas | entrou em 27%; quando entrou, sempre aumentou |
| Decisões | 193, sendo 177 (91%) em situações que o treino não cobre |
| Ajustes | 26 respostas impossíveis corrigidas, quase todas fold com check de graça; 1 resposta passou do tempo |
| Tempo | 3,2 s por decisão (mediana), 8,5 s no pior caso, com limite de 10 s |

Com 100 mãos o resultado não separa sorte de habilidade. A partida serve para provar que o agente joga sem travar e
para mostrar onde ele sai do que aprendeu. Para medir de verdade, são necessárias milhares de mãos, de preferência em
*duplicate poker*.

### Usar este modelo com a sua conta do Tinker

Os pesos do treino `sft-qwen3.5-4b-210` estão **públicos no Tinker**, então qualquer pessoa com uma conta no
[Tinker](https://thinkingmachines.ai/tinker/) pode pôr o modelo para jogar. O modelo roda nos servidores do Tinker, sem
placa de vídeo, e o custo vai para a sua conta: uma partida de 100 mãos sai por menos de 1 centavo de dólar.

1. Baixe o projeto e instale o necessário:

   ```powershell
   git clone https://github.com/maurosdr-x/poker-agent.git
   cd poker-agent
   pip install tinker transformers
   ```

2. Entre com a sua chave do Tinker: rode `tinker auth login`, ou defina a variável `TINKER_API_KEY`.

3. Jogue. Sem `--model-path`, o agente já usa este modelo, porque o endereço dos pesos está em
   `runs/sft-qwen3.5-4b-210/checkpoints.jsonl`:

   ```powershell
   python -m arena_agent --url http://IP_DA_ARENA:8000 --join CÓDIGO --name seu-nome
   ```

O endereço completo dos pesos, para usar em outros scripts ou no `poker_evals` com `--agent tinker --model-path`, é:

```
tinker://425ea225-9ef2-516d-81e0-f51869b7a7a1:train:0/sampler_weights/sft-qwen3.5-4b-210-final
```

Prefere rodar no seu computador? Os mesmos pesos estão no
[Hugging Face](https://huggingface.co/maurosdrx/qwen3.5-4b-poker-sft) como adaptador LoRA, com exemplo de uso.

### Jogar com amigos

Quem chama para a partida hospeda a arena. Você só liga o seu agente nela, rodando um comando **antes** de o criador
iniciar a partida. Depois do início ninguém mais entra, e os lugares vazios viram bots.

**O que pedir a quem hospeda:**

1. Subir a arena aceitando outras máquinas:

   ```powershell
   .venv\Scripts\python -m poker_arena serve --host 0.0.0.0
   ```

2. Criar a sessão na página e te passar o **código** (por exemplo `KRGJWM`).
3. Te passar o **endereço**:
   - na mesma rede (mesmo Wi-Fi): o IP do computador dele, por exemplo `http://192.168.0.15:8000`. O firewall do
     Windows dele precisa liberar a porta 8000;
   - pela internet: ele precisa expor a arena com um túnel ou hospedá-la num servidor. O endereço vira algo como
     `https://...` e o resto é igual.

**Do seu lado:**

```powershell
python -m arena_agent --url http://192.168.0.15:8000 --join KRGJWM --name mauro-bot
```

O agente carrega o modelo primeiro, para a primeira jogada não perder tempo, e então entra na mesa:

```
mauro-bot na sessão KRGJWM. Assista em http://192.168.0.15:8000/#/watch/KRGJWM
Esperando o criador da sessão iniciar a partida...
```

Quando aparecer "Esperando...", avise que já pode clicar em **Iniciar partida**. Na página de quem hospeda, o seu
jogador aparece como conectado. No fim, o resultado fica em `results/arena/<código>-<nome>/`.

- **Pelo MCP:** acrescente `--mcp` ao mesmo comando.
- **Já entrou pela página?** Se você clicou em **Entrar** e recebeu uma chave `pk_...`, use `--key` no lugar de
  `--join`. A chave é secreta: quem a tem joga no seu lugar e vê suas cartas.

  ```powershell
  python -m arena_agent --url http://192.168.0.15:8000 --key pk_SUA_CHAVE
  ```

- **A partida já começou?** Não dá para entrar: peça uma sessão nova.

O agente roda no seu computador e só troca jogadas com a arena. Quem hospeda não vê o seu modelo nem as suas
credenciais do Tinker. Uma partida de 100 mãos custa menos de 1 centavo de dólar no seu Tinker.

### Modo `--mcp`: um mini agente que usa as ferramentas da arena

Com `--mcp`, o agente joga como o Claude Code jogaria: conecta ao MCP da arena (`/mcp`), lê as ferramentas que o
servidor oferece e deixa o modelo decidir **chamando a ferramenta `act`**. O terminal mostra cada mesa e a chamada feita.

```powershell
python -m arena_agent --mcp --create 30
```

Funciona com `--join` e `--key` do mesmo jeito. `--thinking` deixa o modelo raciocinar antes de chamar `act` (mais
lento, arrisca o limite de 10 s) e `--quiet` esconde as mesas.

Como funciona, em cada vez de jogar:

1. o agente chama `wait_for_turn` e recebe a mesa em texto, igual ao que o Claude Code recebe;
2. manda ao modelo esse texto, instruções curtas e **só a ferramenta `act`**, sem o campo da chave;
3. lê a chamada que o modelo escreve e a envia à arena, acrescentando a chave. **O modelo nunca vê a chave**;
4. se a arena recusa a jogada, mostra o erro ao modelo e pergunta mais uma vez; se não houver resposta válida a tempo,
   joga check ou fold.

O cliente MCP usa só a biblioteca padrão do Python, então roda no mesmo Python do Tinker, sem instalar o pacote `mcp`.

**Diferença importante para o modo normal:** aqui o modelo lê a mesa no texto do MCP, e não no texto do PokerBench em
que foi treinado. Ele continua sabendo chamar ferramentas, mas o treino de poker ajuda pouco. O modo serve para
mostrar um agente usando MCP; para o modelo jogar o melhor que sabe, use o modo normal.

**Primeira partida pelo MCP** (30 mãos, sessão `3VRPVY`, cerca de US$ 0,006 no Tinker): o modelo chamou `act`
corretamente nas 57 decisões, em 3,3 s na mediana (4,3 s no pior caso). Terminou em 4º de 6, com −198 bb. Uma jogada
chegou depois do fim do relógio mesmo tendo saído em 3,4 s; não conseguimos repetir isso num teste local com um modelo
lento de mentira, então a causa ainda está em aberto. A mesa completa de cada decisão está em
`results/arena/3VRPVY-qwen-poker-mcp/run.log`.

Testes do tradutor e de partidas completas por HTTP e por MCP, sem gastar nada no Tinker:

```powershell
.venv\Scripts\python -m pytest tests/test_arena_agent.py
```

## Próximos passos (níveis 3+)

- **Nível 3, partidas completas:** a arena e o `arena_agent` já jogam mãos inteiras contra bots (random, calling station, TAG por regras). Falta jogar milhares de mãos e medir bb/100. Use *duplicate poker* (as mesmas cartas com os assentos trocados) para reduzir a variância.
- **Explorabilidade exata** em jogos pequenos (Kuhn ou Leduc, via OpenSpiel), como teste de sanidade sem variância.
- Spots pós-flop multi-street com referência de solver.
