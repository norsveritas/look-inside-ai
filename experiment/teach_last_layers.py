"""Experiment 8: teach only the last layers.

Experiments 4 and 5 suggested that AI models understand many Kurdish words but fail at the
*last step*, when the meaning has to become a Kurdish word. If that is true, then training
ONLY the last few layers on a little ordinary Kurdish text should make the model write
Kurdish words much better, while training only the first few layers should help much less.

Training text: Kurdish Wikipedia (Kurmanji in Latin letters; the same kind of Kurmanji text
converted to Arabic letters, as Badini is written in Duhok; and Sorani). It is ordinary running
text: the word-pair task used in the test never appears in it.

Conditions (same amount of text, same number of trainable numbers, same training steps):
  baseline       : no training
  kurdish_last   : Kurdish text, only the last 4 layers are trained
  kurdish_first  : Kurdish text, only the first 4 layers are trained
  turkish_last   : Turkish text (control: is it the Kurdish text, or any training?), last 4 layers

Each layer is trained with small add-on matrices ("LoRA"), so the original numbers stay untouched.

Test: the WRITE and READ tasks of experiment 4 (French <-> Kurmanji, Badini, Sorani,
and Turkish / Persian / Arabic as a check that nothing else breaks).

Run:   python teach_last_layers.py baseline kurdish_last kurdish_first turkish_last
Writes: results/teach_last_layers/<condition>.json and <condition>_samples.txt
"""
import json
import math
import os
import random
import re
import sys
import time
import warnings

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from kurdish_script import to_arabic
from latent_language import EXAMPLES, N_PROMPT_SETS, TESTS, make_prompt, matches, first
from latent_words import COLUMNS

warnings.filterwarnings("ignore")
torch.set_grad_enabled(True)  # importing experiment 4 switched it off
torch.set_num_threads(os.cpu_count() or 4)
torch.manual_seed(0)

HF = "unsloth/gemma-3-4b-pt"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "teach_last_layers")
DATA = os.environ.get("WIKI_DIR", "/root/wikidata")  # Wikipedia files from the "wikimedia/wikipedia" dataset
CKPT = os.path.join(DATA, "ckpt")  # training checkpoints (not part of the project)
os.makedirs(OUT, exist_ok=True)
os.makedirs(CKPT, exist_ok=True)
WIKI = {"ku": "20231101.ku/train-00000-of-00001.parquet", "ckb": "20231101.ckb/train-00000-of-00001.parquet",
        "tr": "20231101.tr/train-00001-of-00002.parquet"}

SEQ = 256            # tokens per training piece
TOKENS_PER_FORM = int(os.environ.get("TOKENS_PER_FORM", 120_000))  # Kurdish: 3 forms; Turkish gets 3x this
BATCH = 2
LR = 2e-4
RANK, ALPHA = 16, 32
N_LAYERS_TRAINED = 4
N_HELDOUT = 12       # held-out pieces per form, to measure how well the model predicts unseen text
TARGETS = ["kmr", "kmr_ar", "ckb", "tr", "fa", "ar"]
KURDISH = ["kmr", "kmr_ar", "ckb"]
CONDITIONS = {
    "baseline": None,
    "kurdish_last": dict(data="kurdish", layers="last"),
    "kurdish_first": dict(data="kurdish", layers="first"),
    "turkish_last": dict(data="turkish", layers="last"),
}


# ---------------------------------------------------------------- text
def articles(lang):
    texts = pq.read_table(os.path.join(DATA, WIKI[lang]), columns=["text"]).column("text").to_pylist()
    texts = [re.sub(r"\s+", " ", t).strip() for t in texts if len(t) >= 1500]  # skip one-line stubs
    random.Random(0).shuffle(texts)
    return texts


def pieces(tok, texts, n_tokens):
    """Cut a stream of articles into SEQ-token pieces until n_tokens are collected."""
    out, buf, used = [], [], []
    for t in texts:
        buf += tok.encode(t + "\n\n", add_special_tokens=False)
        used.append(t)
        while len(buf) >= SEQ - 1:
            out.append([tok.bos_token_id] + buf[:SEQ - 1])
            buf = buf[SEQ - 1:]
            if len(out) * SEQ >= n_tokens:
                return out, used
    return out, used


def corpora(tok):
    """Training and held-out pieces for every text form. Held-out articles are never trained on."""
    ku, ckb, tr = articles("ku"), articles("ckb"), articles("tr")
    src = {"kmr": ku[0::2], "kmr_ar": [to_arabic(t) for t in ku[1::2]], "ckb": ckb, "tr": tr}
    train, held, train_text = {}, {}, {}
    for form, texts in src.items():
        held[form], _ = pieces(tok, texts[-200:], N_HELDOUT * SEQ)
        n = TOKENS_PER_FORM * (3 if form == "tr" else 1)
        train[form], train_text[form] = pieces(tok, texts[:-200], n)
    return train, held, train_text


def word_counts(train_text):
    """How often each test word appears in the training text (whole words only)."""
    counts = {}
    for form in KURDISH:
        text = " ".join(train_text[form]).lower()
        counts[form] = {}
        for r in TESTS:
            n = 0
            for w in r[form].split("/"):
                n += len(re.findall(r"(?<![\w])" + re.escape(w.lower()) + r"(?![\w])", text))
            counts[form][r["en"]] = n
    return counts


# ---------------------------------------------------------------- model
class LoRA(nn.Module):
    """A frozen layer plus a small trainable add-on: W x + (B A x) * scale."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(RANK, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, RANK))
        self.scale = ALPHA / RANK

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(x.dtype)


def load():
    tok = AutoTokenizer.from_pretrained(HF)
    m = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.bfloat16).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return tok, m


def add_lora(m, which):
    layers = m.get_decoder().layers
    idx = list(range(N_LAYERS_TRAINED)) if which == "first" else list(range(len(layers) - N_LAYERS_TRAINED, len(layers)))
    params = []
    for i in idx:
        L = layers[i]
        for parent, names in [(L.self_attn, ["q_proj", "k_proj", "v_proj", "o_proj"]),
                              (L.mlp, ["gate_proj", "up_proj", "down_proj"])]:
            for n in names:
                lo = LoRA(getattr(parent, n))
                setattr(parent, n, lo)
                params += [lo.A, lo.B]
    return idx, params


@torch.no_grad()
def heldout_loss(m, held):
    out = {}
    for form, seqs in held.items():
        losses = [m(torch.tensor([s]), labels=torch.tensor([s])).loss.item() for s in seqs]
        out[form] = float(np.mean(losses))
    return out


def train(m, params, seqs, name):
    """Plain next-word training on the text pieces, one pass, with a saved checkpoint every 10 steps."""
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    order = list(range(len(seqs)))
    random.Random(1).shuffle(order)
    steps = len(order) // BATCH
    path = os.path.join(CKPT, f"{name}.pt")
    start, log = 0, []
    if os.path.exists(path):
        ck = torch.load(path)
        for p, v in zip(params, ck["params"]):
            p.data.copy_(v)
        opt.load_state_dict(ck["opt"])
        start, log = ck["step"], ck["log"]
        print(f"  resumed at step {start}/{steps}", flush=True)
    m.train()
    t0 = time.time()
    for step in range(start, steps):
        lr = LR * min(1.0, (step + 1) / 20)  # short warm-up
        for g in opt.param_groups:
            g["lr"] = lr
        batch = torch.tensor([seqs[i] for i in order[step * BATCH:(step + 1) * BATCH]])
        loss = m(batch, labels=batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        log.append(round(loss.item(), 4))
        if (step + 1) % 10 == 0 or step + 1 == steps:
            torch.save(dict(params=[p.data for p in params], opt=opt.state_dict(), step=step + 1, log=log), path)
            rate = (time.time() - t0) / (step + 1 - start)
            print(f"  step {step + 1}/{steps} loss {np.mean(log[-10:]):.3f} ({rate:.1f}s/step, "
                  f"{(steps - step - 1) * rate / 3600:.1f}h left)", flush=True)
    m.eval()
    return log


# ---------------------------------------------------------------- test
@torch.no_grad()
def answer_logprob(m, tok, prompt, answer):
    """Log-probability of the full right answer (closed by the quote mark) after the prompt."""
    p = tok(prompt, return_tensors="pt").input_ids
    a = tok(answer + '"', add_special_tokens=False, return_tensors="pt").input_ids
    ids = torch.cat([p, a], 1)
    lp = torch.log_softmax(m(ids).logits[0, p.shape[1] - 1:-1].float(), -1)
    return lp.gather(1, a[0][:, None]).sum().item()


@torch.no_grad()
def generate(m, tok, prompt, n=8):
    ids = tok(prompt, return_tensors="pt").input_ids
    out = m.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:]).split('"')[0].strip()


def evaluate(m, tok, name, prog):
    """WRITE and READ tasks of experiment 4, on the same words. Kurdish targets are asked with all
    3 example sets (3 answers per word); Turkish / Persian / Arabic with 1 (a check for damage)."""
    exp4 = json.load(open(os.path.join(HERE, "..", "results", "latent_language", "gemma3-4b.json")))
    rng = random.Random(0)
    example_sets = [rng.sample(EXAMPLES, 5) for _ in range(N_PROMPT_SETS)]  # the same sets as experiment 4
    by_en = {r["en"]: r for r in TESTS}
    for task in ["write", "read"]:
        for target in TARGETS:
            key = f"{task}:{target}"
            if key in prog["tasks"]:
                continue
            src, dst = ("fr", target) if task == "write" else (target, "fr")
            sets = example_sets if target in KURDISH else example_sets[:1]
            per_word, samples, correct, n = {}, [], 0, 0
            for en in exp4["tasks"][key]["words"]:
                r = by_en[en]
                said_all, ok_all, lps = [], [], []
                for es in sets:
                    prompt = make_prompt(src, dst, r, es)
                    said = generate(m, tok, prompt)
                    ok = matches(said, r[dst])
                    lps.append(answer_logprob(m, tok, prompt, first(r[dst])))
                    match = [c for c in COLUMNS if matches(said, r[c])]
                    said_all.append(said)
                    ok_all.append(ok)
                    samples.append(f"[{name} {task:<5} {src:>6} -> {dst:<6}] {en:<9} wanted {r[dst]!r:<14} "
                                   f"wrote {said!r:<16} ({'+'.join(match) or 'other'})")
                correct += sum(ok_all)
                n += len(ok_all)
                per_word[en] = dict(said=said_all, ok=ok_all, logprob=float(np.mean(lps)))
            prog["tasks"][key] = dict(correct=correct, n=n, share=correct / n,
                                      mean_logprob=float(np.mean([v["logprob"] for v in per_word.values()])),
                                      per_word=per_word)
            prog["samples"] += samples
            yield key


def run(name):
    path = os.path.join(OUT, f"{name}.json")
    if os.path.exists(path):
        print(f"{name}: already done", flush=True)
        return
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)
    tok, m = load()
    train_seqs, held, train_text = corpora(tok)
    prog_path = os.path.join(OUT, f"{name}_progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else dict(condition=name, tasks={}, samples=[])
    cond = CONDITIONS[name]
    if cond:
        idx, params = add_lora(m, cond["layers"])
        seqs = [s for f in (KURDISH if cond["data"] == "kurdish" else ["tr"]) for s in train_seqs[f]]
        prog.update(layers_trained=idx, n_trainable=sum(p.numel() for p in params),
                    n_train_tokens=len(seqs) * SEQ, data=cond["data"])
        print(f"  training layers {idx} on {len(seqs) * SEQ:,} {cond['data']} tokens "
              f"({prog['n_trainable']:,} trainable numbers)", flush=True)
        prog["train_loss"] = train(m, params, seqs, name)
    else:
        prog["word_counts_in_kurdish_training_text"] = word_counts(train_text)
    if "heldout_loss" not in prog:
        prog["heldout_loss"] = heldout_loss(m, held)
        print("  held-out loss: " + "  ".join(f"{k}:{v:.3f}" for k, v in prog["heldout_loss"].items()), flush=True)
        json.dump(prog, open(prog_path, "w"), ensure_ascii=False)
    for key in evaluate(m, tok, name, prog):
        t = prog["tasks"][key]
        print(f"  {key:<11} right {t['correct']:3d}/{t['n']:<3d} ({t['share']:.0%})  "
              f"mean log-prob of right answer {t['mean_logprob']:.2f}", flush=True)
        json.dump(prog, open(prog_path, "w"), ensure_ascii=False)
    samples = prog.pop("samples")
    prog["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(prog, open(path, "w"), indent=1, ensure_ascii=False)
    open(os.path.join(OUT, f"{name}_samples.txt"), "w").write("\n".join(samples))
    os.remove(prog_path)
    print(f"{name} done in {prog['minutes']} min", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
