"""Character-level LSTM poem generator (Chapter 7: multi-target-output sequence learning, BPTT).

Usage:
    python poem_rnn.py train --lang zh --minutes 25
    python poem_rnn.py train --lang bn --minutes 25
    python poem_rnn.py generate --lang zh --prime "卜算子：" --n 5
"""
import argparse, glob, json, math, os, random, re, time, collections
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
EOS = "\x03"  # end-of-poem token (the 'EOS' of the slides)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
def load_zh():
    """chinese-poetry/chinese-poetry, 宋词 (Complete Song Ci). Sample format: 词牌：正文<EOS>"""
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data/songci/ci.song.*.json"))):
        for p in json.load(open(f, encoding="utf8")):
            body = "".join(p["paragraphs"]).strip()
            if 20 <= len(body) <= 300 and "□" not in body:
                out.append(f"{p['rhythmic']}：{body}{EOS}")
    return out


def load_bn():
    """shuhanmirza/Bengali-Poem-Dataset (NLPIR 2022). Sample format: শিরোনাম\\n\\nকবিতা<EOS>"""
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data/bengali/dataset/*/*/*.txt"))):
        if f.endswith(("CLASS.txt", "SOURCE.txt")):
            continue
        title = os.path.basename(os.path.dirname(f))
        title = re.sub(r"^\d+-", "", title)
        t = open(f, encoding="utf8").read().replace("﻿", "").replace("\r", "")
        t = re.sub(r"[ \t]+\n", "\n", t)
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
        if len(t) >= 50 and "\n" in t:
            out.append(f"{title}\n\n{t}{EOS}")
    return out


def build(lang, min_count):
    poems = load_zh() if lang == "zh" else load_bn()
    random.Random(0).shuffle(poems)
    cnt = collections.Counter("".join(poems))
    chars = sorted(c for c, n in cnt.items() if n >= min_count)
    keep = set(chars)
    poems = [p for p in poems if all(c in keep for c in p)]  # drop poems with very rare chars
    n_val = max(1, len(poems) // 20)
    return poems[n_val:], poems[:n_val], chars


# ---------------------------------------------------------------- model
class PoemRNN(nn.Module):
    def __init__(self, vocab, emb=256, hidden=512, layers=2, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.LSTM(emb, hidden, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, x, h=None):
        y, h = self.rnn(self.emb(x), h)
        return self.out(self.drop(y)), h


def batches(ids, B, L):
    n = ids.numel() - L - 1
    while True:
        ix = torch.randint(0, n, (B,))
        x = torch.stack([ids[i:i + L] for i in ix])
        y = torch.stack([ids[i + 1:i + L + 1] for i in ix])
        yield x.to(dev), y.to(dev)


@torch.no_grad()
def evaluate(model, ids, L, B=64):
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, ids.numel() - L - 1, L * B):
        xs, ys = [], []
        for i in range(s, min(s + L * B, ids.numel() - L - 1), L):
            xs.append(ids[i:i + L]); ys.append(ids[i + 1:i + L + 1])
        x, y = torch.stack(xs).to(dev), torch.stack(ys).to(dev)
        logits, _ = model(x)
        tot += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
        n += y.numel()
    model.train()
    return tot / n


@torch.no_grad()
def sample(model, stoi, itos, prime, max_len=400, temp=0.8, top_k=20):
    model.eval()
    x = torch.tensor([[stoi[c] for c in prime]], device=dev)
    logits, h = model(x)
    out = prime
    for _ in range(max_len):
        l = logits[0, -1] / temp
        if top_k:
            v, _ = torch.topk(l, top_k)
            l[l < v[-1]] = -float("inf")
        c = itos[torch.multinomial(F.softmax(l, -1), 1).item()]
        if c == EOS:
            break
        out += c
        logits, h = model(torch.tensor([[stoi[c]]], device=dev), h)
    model.train()
    return out


# ---------------------------------------------------------------- train / generate
CFG = {
    "zh": dict(min_count=3, L=64, B=64, hidden=384, primes=["卜算子：", "卜算子：梅", "浣溪沙："]),
    "bn": dict(min_count=50, L=128, B=64, hidden=384, primes=["নদী\n\n", "বৃষ্টি\n\n", "মা\n\n"]),
}


def train(lang, minutes, lr=2e-3):
    cfg = CFG[lang]
    tr, va, chars = build(lang, cfg["min_count"])
    stoi = {c: i for i, c in enumerate(chars)}
    enc = lambda ps: torch.tensor([stoi[c] for c in "".join(ps)], dtype=torch.long)
    tr_ids, va_ids = enc(tr), enc(va)[:150_000]
    print(f"[{lang}] train poems {len(tr)}, val poems {len(va)}, train chars {tr_ids.numel():,}, vocab {len(chars)}")

    torch.manual_seed(0)
    model = PoemRNN(len(chars), hidden=cfg["hidden"]).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()):,}  device {dev}")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = batches(tr_ids, cfg["B"], cfg["L"])
    log = {"lang": lang, "n_train": len(tr), "n_val": len(va), "train_chars": tr_ids.numel(),
           "vocab": len(chars), "params": sum(p.numel() for p in model.parameters()),
           "step": [], "train_loss": [], "val_step": [], "val_loss": [], "samples": {}}
    t0, step, best, run = time.time(), 0, 1e9, None
    budget = minutes * 60
    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        for g in opt.param_groups:  # cosine decay
            g["lr"] = lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        x, y = next(gen)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if step % 50 == 0:
            log["step"].append(step); log["train_loss"].append(run)
        if step % 250 == 0 or step == 100:
            vl = evaluate(model, va_ids, cfg["L"])
            log["val_step"].append(step); log["val_loss"].append(vl)
            print(f"step {step:6d}  {time.time()-t0:6.0f}s  train {run:.3f}  val {vl:.3f}  ppl {math.exp(vl):.2f}", flush=True)
            if step in (100, 500, 1500) or step % 3000 == 0:
                log["samples"][step] = sample(model, stoi, chars, cfg["primes"][0], 200)
                print(log["samples"][step][:200], flush=True)
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "chars": chars}, os.path.join(ROOT, f"model_{lang}.pt"))
    vl = evaluate(model, va_ids, cfg["L"])
    log["val_step"].append(step); log["val_loss"].append(vl)
    if vl < best:
        torch.save({"model": model.state_dict(), "chars": chars}, os.path.join(ROOT, f"model_{lang}.pt"))
    log["best_val"] = min(best, vl); log["steps"] = step; log["seconds"] = time.time() - t0
    json.dump(log, open(os.path.join(ROOT, f"log_{lang}.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"done: {step} steps, best val loss {log['best_val']:.3f} (ppl {math.exp(log['best_val']):.2f})")


def finetune(minutes, tune="卜算子", lr=5e-4):
    """Transfer learning: continue training the Song-ci model on one tune (mixed 1:1 with general ci)."""
    cfg = CFG["zh"]
    tr, va, _ = build("zh", cfg["min_count"])
    m, stoi, chars = load("zh")
    ft_tr = [p for p in tr if p.startswith(tune + "：")]
    ft_va = [p for p in va if p.startswith(tune + "：")]
    enc = lambda ps: torch.tensor([stoi[c] for c in "".join(ps)], dtype=torch.long)
    tune_ids, gen_ids, va_ids = enc(ft_tr), enc(tr), enc(ft_va)
    print(f"fine-tune on {len(ft_tr)} {tune} poems ({tune_ids.numel():,} chars); held-out {len(ft_va)}")
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g_tune, g_gen = batches(tune_ids, cfg["B"] // 2, cfg["L"]), batches(gen_ids, cfg["B"] // 2, cfg["L"])
    log = {"n_tune_train": len(ft_tr), "n_tune_val": len(ft_va), "step": [], "val_loss": []}
    log["val_before"] = evaluate(m, va_ids, cfg["L"])
    print(f"held-out {tune} loss before: {log['val_before']:.3f}")
    t0, step = time.time(), 0
    while time.time() - t0 < minutes * 60:
        (xa, ya), (xb, yb) = next(g_tune), next(g_gen)
        x, y = torch.cat([xa, xb]), torch.cat([ya, yb])
        logits, _ = m(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); step += 1
        if step % 100 == 0:
            vl = evaluate(m, va_ids, cfg["L"]); log["step"].append(step); log["val_loss"].append(vl)
            print(f"ft step {step}  {time.time()-t0:.0f}s  loss {loss.item():.3f}  held-out {tune} {vl:.3f}", flush=True)
    log["val_after"] = evaluate(m, va_ids, cfg["L"]); log["steps"] = step; log["seconds"] = time.time() - t0
    torch.save({"model": m.state_dict(), "chars": chars}, os.path.join(ROOT, "model_zh_ft.pt"))
    json.dump(log, open(os.path.join(ROOT, "log_zh_ft.json"), "w"), indent=1)
    print(f"held-out {tune} loss after: {log['val_after']:.3f}")


def load(lang, name=None):
    ck = torch.load(os.path.join(ROOT, name or f"model_{lang}.pt"), map_location=dev)
    chars = ck["chars"]
    m = PoemRNN(len(chars), hidden=CFG[lang]["hidden"]).to(dev); m.load_state_dict(ck["model"])
    return m, {c: i for i, c in enumerate(chars)}, chars


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "finetune", "generate"])
    ap.add_argument("--lang", choices=["zh", "bn"], required=True)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--prime", default=None)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.cmd == "train":
        train(a.lang, a.minutes)
    elif a.cmd == "finetune":
        finetune(a.minutes)
    else:
        if a.seed is not None:
            torch.manual_seed(a.seed)
        m, stoi, itos = load(a.lang)
        for _ in range(a.n):
            print(sample(m, stoi, itos, a.prime or CFG[a.lang]["primes"][0], temp=a.temp))
            print("=" * 40)
