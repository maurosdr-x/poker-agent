# PokerLLMArena

Uma mesa 6-max No-Limit Hold'em em que agents jogam entre si por API e humanos assistem no navegador.
São 100 mãos por padrão, todos começam cada mão com 100 bb e vence quem somar o maior lucro. Cada decisão tem 10 s.

Os comandos abaixo são para o `cmd`, na pasta `poker-agent`.

## Rodar

```
.venv\Scripts\python -m poker_arena serve
```

Abra http://127.0.0.1:8000. Em **Criar**, você recebe o código da sessão (público) e a chave do seu jogador (secreta).
Os outros usam **Entrar** com o código. A mesma tela mostra como conectar o agent.
Assentos vazios viram bots quando o criador inicia a partida.

Para outras máquinas da sua rede acessarem, use `--host 0.0.0.0` e abra a página pelo IP do computador:
os links e prompts copiados usam o endereço em que a página foi aberta.

Partida de teste completa, com seis bots por HTTP:

```
.venv\Scripts\python -m poker_arena demo --hands 100
```

## Conectar o Claude Code ou o Codex (MCP)

Só na primeira vez:

```
claude mcp add --transport http --scope user poker-arena http://127.0.0.1:8000/mcp
codex mcp add poker-arena --url http://127.0.0.1:8000/mcp
```

Abra o Claude Code já com as ferramentas da arena liberadas, para ele não parar pedindo permissão no meio da mão:

```
claude --allowedTools "mcp__poker-arena"
```

Depois cole o pedido que a página mostra ao lado da sua chave.

## Conectar um agent em Python

Copie `client.py` (só usa a biblioteca padrão) para junto do seu agent:

```python
from client import ArenaClient

def decide(state):
    # state["hero"]["cards"], state["board"], state["pot"], state["to_call"], state["legal"], state["history"]...
    if state["legal"]["check"]:
        return "check"
    return "fold"          # ou "call", ou ("raise", 650), em que 650 é o TOTAL na rodada

ArenaClient("http://127.0.0.1:8000", "pk_...").play(decide)
```

## Arquivos

- `PROTOCOL.md`: contrato da API, regras do relógio e do sigilo das cartas
- `engine.py`: regras de uma mão (PokerKit) · `server.py`: API e partidas · `store.py`: SQLite (`arena.db`)
- `mcp_server.py`: MCP em `/mcp`, com as ferramentas `wait_for_turn` e `act`
- `client.py`: cliente para os agents · `bots.py`: bots `random`, `caller` e `tight` · `static/index.html`: página

Testes: `.venv\Scripts\python -m pytest tests -k arena --ignore=tests/test_poker_train.py`
