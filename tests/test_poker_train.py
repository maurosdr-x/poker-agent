"""poker_train: parsing/scoring, sampling/balancing, chat rendering, and the full train loop against a fake Tinker."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from poker_train import pokerbench as pb
from poker_train.chat import ChatFormat
from poker_train.evaluate import run_eval, summarize
from poker_train.train import BatchStream, lr_at


# ---------------------------------------------------------------- parsing / scoring

@pytest.mark.parametrize("text,expected", [
    ("check", ("check", None)),
    ("Raise 3.0", ("raise", 3.0)),
    ("bet 29 chips", ("bet", 29.0)),
    ("I would raise to 14", ("raise", 14.0)),
    ("All in", ("allin", None)),
    ("call.", ("call", None)),
    ("hmm", (None, None)),
    ("", (None, None)),
])
def test_parse_action(text, expected):
    assert pb.parse_action(text) == expected


def row(label, source="postflop", street="river"):
    act, amt = pb.parse_action(label)
    return {"label": label, "action": act, "amount": amt, "action_class": pb.action_class(act),
            "source": source, "street": street}


def test_score_em_aa():
    s = pb.score("raise 3", row("raise 3.0"))
    assert s["em"] and s["aa"] and s["strict"]
    s = pb.score("raise 5", row("raise 3.0"))
    assert not s["em"] and s["aa"] and abs(s["amount_rel_err"] - 2 / 3) < 1e-9
    s = pb.score("bet 3", row("raise 3"))          # same class, different word: AA yes, EM no
    assert s["aa"] and not s["em"]
    s = pb.score("raise", row("raise 3"))          # missing amount
    assert s["aa"] and not s["em"]
    s = pb.score("I think fold is best", row("fold"))
    assert s["em"] and s["aa"] and not s["strict"]
    s = pb.score("???", row("call"))
    assert not s["parsed"] and not s["aa"] and not s["em"]


def test_street_of():
    assert pb.street_of("Before the flop, UTG raise") == "preflop"
    assert pb.street_of("The flop comes X. The turn comes Y.") == "turn"
    assert pb.street_of("The flop comes X. The turn comes Y. The river comes Z") == "river"


# ---------------------------------------------------------------- dataset preparation

def test_dedupe_drops_conflicts_and_duplicates():
    rows = [dict(fp="a", action="call", amount=None), dict(fp="a", action="call", amount=None),
            dict(fp="b", action="fold", amount=None), dict(fp="b", action="call", amount=None),
            dict(fp="c", action="check", amount=None)]
    kept, st = pb._dedupe(rows)
    assert sorted(r["fp"] for r in kept) == ["a", "c"]
    assert st == {"duplicates_dropped": 1, "conflicting_dropped": 2}


def test_balanced_sample_uses_all_of_a_rare_class():
    rows = ([{"action_class": "fold", "i": i} for i in range(500)] +
            [{"action_class": "call", "i": i} for i in range(500)] +
            [{"action_class": "aggr", "i": i} for i in range(500)] +
            [{"action_class": "check", "i": i} for i in range(10)])
    s = pb._sample(rows, 400, balance=True, rng=random.Random(0))
    counts = {c: sum(r["action_class"] == c for r in s) for c in pb.CLASSES}
    assert len(s) == 400 and counts["check"] == 10 and min(counts["fold"], counts["call"], counts["aggr"]) >= 100
    assert len({id(r) for r in s}) == 400  # no example picked twice


# ---------------------------------------------------------------- chat rendering

class FakeTok:
    """Tiny chat template: <u>user</u><a>answer<e>\\n ; '<e>' is one special token (id 9999), other chars = ord."""

    eos_token_id = 9999

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=None):
        s = ""
        for m in messages:
            s += f"<u>{m['content']}</u>" if m["role"] == "user" else f"<a>{m['content']}<e>\n"
        return s + ("<a>" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            if text.startswith("<e>", i):
                ids.append(9999)
                i += 3
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join("" if t == 9999 and skip_special_tokens else ("<e>" if t == 9999 else chr(t)) for t in ids)


def test_chat_format_weights_and_stop_token():
    fmt = ChatFormat(FakeTok())
    assert fmt.end_token_id == 9999
    msgs = [{"role": "user", "content": "spot"}]
    assert fmt.completion_text(msgs, "raise 3") == "raise 3<e>"
    ids, w = fmt.example_ids(msgs, "raise 3")
    assert len(ids) == len(w) and sum(w) == len("raise 3") + 1 and w[-1] == 1.0 and w[0] == 0.0
    d = fmt.datum(msgs, "raise 3")
    assert d.model_input.length == len(ids) - 1
    assert d.loss_fn_inputs["target_tokens"].to_numpy().tolist() == ids[1:]
    ids2, w2 = fmt.example_ids(msgs, "raise 3", max_length=6)
    assert len(ids2) == 6 and ids2[-1] == 9999


def test_chat_format_rejects_inconsistent_template():
    class Bad(FakeTok):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=None):
            return super().apply_chat_template(messages, tokenize, add_generation_prompt) + ("X" if add_generation_prompt else "")
    with pytest.raises(ValueError, match="prefix-consistent"):
        ChatFormat(Bad())


# ---------------------------------------------------------------- fakes for Tinker

class Fut:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class FakeSampler:
    """Answers with the label it was given for that instruction (or 'call' when unknown)."""

    def __init__(self, answers, tok):
        self.answers, self.tok = answers, tok

    def get_tokenizer(self):
        return self.tok

    def sample(self, prompt, num_samples, sampling_params):
        text = self.tok.decode(prompt.to_ints())
        instr = text[len("<u>"):text.index("</u>")]
        ans = self.answers.get(instr, "call")
        seq = SimpleNamespace(tokens=self.tok.encode(ans + "<e>"), stop_reason="stop")
        return Fut(SimpleNamespace(sequences=[seq]))


def make_rows(n, seed=0):
    rng = random.Random(seed)
    labels = ["fold", "check", "call", "bet 10", "raise 25"]
    out = []
    for i in range(n):
        lab = rng.choice(labels)
        act, amt = pb.parse_action(lab)
        out.append({"id": f"x-{i}", "fp": str(i), "source": rng.choice(["preflop", "postflop"]), "street": "river",
                    "instruction": f"spot {i}", "label": lab, "action": act, "amount": amt,
                    "action_class": pb.action_class(act), "messages": pb.to_messages(f"spot {i}", lab)})
    return out


def test_run_eval_with_fake_sampler():
    rows = make_rows(40)
    tok = FakeTok()
    perfect = FakeSampler({r["instruction"]: r["label"] for r in rows}, tok)
    scored, summ = run_eval(perfect, ChatFormat(tok), rows, concurrency=7)
    assert summ["all_micro"]["em"]["value"] == 1.0 and summ["all_micro"]["aa"]["value"] == 1.0
    assert "overall_macro" in summ and set(summ["confusion"]) <= set(pb.CLASSES)
    _, summ = run_eval(FakeSampler({}, tok), ChatFormat(tok), rows)  # always "call"
    n_call = sum(r["action_class"] == "call" for r in rows)
    assert abs(summ["all_micro"]["aa"]["value"] - n_call / len(rows)) < 1e-9


def test_batch_stream_and_lr():
    bs = BatchStream(n=10, batch_size=4, seed=1)
    epoch0 = bs.batch(0) + bs.batch(1) + bs.batch(2)[:2]
    assert sorted(epoch0) == list(range(10))          # one epoch covers every example once
    assert BatchStream(10, 4, 1).batch(2) == bs.batch(2)  # deterministic: resume rebuilds the same batch
    assert lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert lr_at(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert lr_at(99, 100, 1.0, 10) == pytest.approx(1 / 90)


class FakeTraining:
    def __init__(self, tok, answers):
        self.tok, self.answers = tok, answers
        self.lrs, self.fb_calls, self.saved = [], 0, []

    def get_tokenizer(self):
        return self.tok

    def get_console_url(self):
        return "https://fake"

    def _out(self, data):
        from tinker import types
        outs = [{"logprobs": types.TensorData.from_numpy(np.full(d.model_input.length, -0.5, np.float32))} for d in data]
        return Fut(SimpleNamespace(loss_fn_outputs=outs))

    def forward_backward(self, data, loss_fn):
        assert loss_fn == "cross_entropy"
        self.fb_calls += 1
        return self._out(data)

    def forward(self, data, loss_fn):
        return self._out(data)

    def optim_step(self, params):
        self.lrs.append(params.learning_rate)
        return Fut(None)

    def save_state(self, name):
        self.saved.append(name)
        return Fut(SimpleNamespace(path=f"tinker://fake/state/{name}"))

    def save_weights_for_sampler(self, name):
        return Fut(SimpleNamespace(path=f"tinker://fake/sampler/{name}"))

    def save_weights_and_get_sampling_client(self, name=None):
        return Fut(FakeSampler(self.answers, self.tok))


def test_train_loop_end_to_end(tmp_path, monkeypatch):
    import tinker

    import poker_train.train as T

    rows = make_rows(50)
    train_p, val_p = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    for path, part in ((train_p, rows[:40]), (val_p, rows[40:])):
        path.write_text("".join(json.dumps(r) + "\n" for r in part), encoding="utf-8")
    fake = FakeTraining(FakeTok(), {r["instruction"]: r["label"] for r in rows})
    monkeypatch.setattr(tinker, "ServiceClient", lambda: SimpleNamespace(
        create_lora_training_client=lambda **kw: Fut(fake)))
    monkeypatch.setattr(T, "RUNS_DIR", tmp_path / "runs")
    args = SimpleNamespace(dry_run=False, train=train_p, val=val_p, resume=None, base_model="fake", rank=8, seed=0,
                           thinking=False, name="t", max_steps=None, epochs=2.0, batch_size=8, start_step=0,
                           val_nll_n=5, val_gen_n=10, max_length=512, log_every=1, concurrency=4, lr=1e-3,
                           warmup_steps=2, eval_every=4, save_every=3)
    T.train(args)

    run = tmp_path / "runs" / "t"
    metrics = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    val = [json.loads(l) for l in (run / "val.jsonl").read_text().splitlines()]
    ckpts = [json.loads(l) for l in (run / "checkpoints.jsonl").read_text().splitlines()]
    assert fake.fb_calls == 10 and [m["step"] for m in metrics] == list(range(1, 11))
    assert metrics[0]["train_nll"] == pytest.approx(0.5)
    assert fake.lrs[0] == pytest.approx(5e-4) and fake.lrs[-1] < fake.lrs[2]
    assert [v["step"] for v in val] == [0, 4, 8, 10] and val[-1]["val_em"] == 1.0
    assert [c["step"] for c in ckpts] == [3, 6, 9, 10] and ckpts[-1]["sampler_path"].endswith("t-final")
    assert json.loads((run / "config.json").read_text())["total_steps"] == 10
