"""Generate samples, evaluate them, and plot the recorded training and validation loss."""
import json, os, re
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import poem_rnn as P

ROOT = P.ROOT
torch.set_num_threads(8)
ZH_PUNCT = r"[，。、？！；]"
BUSUANZI = [5, 5, 7, 5, 5, 5, 7, 5]


def zh_lines(body):
    return [s for s in re.split(ZH_PUNCT, body) if s]


def main():
    res = {}
    # ---------------- Chinese: base model (all Song ci) vs. fine-tuned on 卜算子
    corpus = P.load_zh()
    real = [p[4:-1] for p in corpus if p.startswith("卜算子：")]
    train_text = "".join(corpus)
    real_ok = sum([len(s) for s in zh_lines(b)] == BUSUANZI for b in real)
    res["zh"] = dict(real_total=len(real), real_pattern=real_ok,
                     real_8=sum(len(zh_lines(b)) == 8 for b in real))
    for tag, ck in [("base", "model_zh.pt"), ("ft", "model_zh_ft.pt")]:
        m, stoi, itos = P.load("zh", ck)
        torch.manual_seed(2025)
        gens = [P.sample(m, stoi, itos, "卜算子：", 200, temp=0.8)[4:] for _ in range(100)]
        ok = [g for g in gens if [len(s) for s in zh_lines(g)] == BUSUANZI]
        n8 = sum(len(zh_lines(g)) == 8 for g in gens)
        lines5 = [s for g in gens for s in zh_lines(g) if len(s) >= 5]
        res["zh"][tag] = dict(n_gen=len(gens), n_pattern=len(ok), n_8lines=n8, n_lines=len(lines5),
                              lines_copied=sum(s in train_text for s in lines5),
                              whole_copied=sum(g in train_text for g in gens),
                              pattern_examples=ok, other_examples=[g for g in gens if g not in ok][:6])
        if tag == "base":
            res["zh"]["base"]["other_tune"] = [P.sample(m, stoi, itos, "浣溪沙：", 200, temp=0.8)[4:] for _ in range(3)]
        print(tag, {k: v for k, v in res["zh"][tag].items() if isinstance(v, int)})
    print("real", real_ok, "/", len(real))

    # ---------------- Bengali
    m, stoi, itos = P.load("bn")
    corpus_bn = "".join(P.load_bn())
    torch.manual_seed(2025)
    bn = {}
    for title in ["নদী", "বৃষ্টি", "মা", "স্বাধীনতা"]:
        outs = []
        for _ in range(4):
            g = P.sample(m, stoi, itos, title + "\n\n", 700, temp=0.75)
            body = g.split("\n\n", 1)[1] if "\n\n" in g else g
            lines = [l for l in body.split("\n")]
            outs.append("\n".join(lines[:16]).strip())
        bn[title] = outs
    bl = [l for v in bn.values() for o in v for l in o.split("\n") if len(l) > 15]
    res["bn"] = dict(samples=bn, n_lines=len(bl), lines_copied=sum(l in corpus_bn for l in bl))
    print("bn copied lines", res["bn"]["lines_copied"], "/", len(bl))
    json.dump(res, open(os.path.join(ROOT, "results.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)

    # ---------------- loss curves
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.1))
    for ax, lang, name in [(axs[0], "zh", "Chinese (Song Ci)"), (axs[1], "bn", "Bengali poems")]:
        lg = json.load(open(os.path.join(ROOT, f"log_{lang}.json"), encoding="utf8"))
        ax.plot(lg["step"], lg["train_loss"], color="#2a6fdb", lw=1.4, label="training loss")
        ax.plot(lg["val_step"], lg["val_loss"], color="#e0662b", lw=1.6, marker="o", ms=2.5, label="validation loss")
        ax.set_title(name, fontsize=10); ax.set_xlabel("training step (mini-batch)", fontsize=9)
        ax.set_ylabel("cross-entropy (nats / char)", fontsize=9); ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "loss_curves.png"), dpi=220)


if __name__ == "__main__":
    main()
