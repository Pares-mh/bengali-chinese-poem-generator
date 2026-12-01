"""Build the editable homework report from the results, translations and training logs."""
import json, math, os, re
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(ROOT, "results.json"), encoding="utf8"))
S = json.load(open(os.path.join(ROOT, "selected.json"), encoding="utf8"))
LZ = json.load(open(os.path.join(ROOT, "log_zh.json"), encoding="utf8"))
LB = json.load(open(os.path.join(ROOT, "log_bn.json"), encoding="utf8"))
LF = json.load(open(os.path.join(ROOT, "log_zh_ft.json"), encoding="utf8"))

doc = Document()
doc.core_properties.author = "MD Pares Mahmud"
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.9)
sec.top_margin, sec.bottom_margin = Cm(1.6), Cm(1.5)

st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
st.paragraph_format.space_after = Pt(3)
st.paragraph_format.line_spacing = 1.08


def font(run, name=None, size=None, bold=None, italic=None, color=None, cs=None):
    if name:
        run.font.name = name
        rf = run._element.get_or_add_rPr().get_or_add_rFonts()
        rf.set(qn("w:eastAsia"), name); rf.set(qn("w:cs"), cs or name)
    if cs:
        run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:cs"), cs)
    if size: run.font.size = Pt(size)
    if size and cs:
        szcs = OxmlElement("w:szCs"); szcs.set(qn("w:val"), str(int(size * 2)))
        run._element.get_or_add_rPr().append(szcs)
    if bold is not None: run.bold = bold
    if italic is not None: run.italic = italic
    if color: run.font.color.rgb = RGBColor.from_string(color)
    return run


def para(text="", size=None, bold=False, italic=False, align=None, after=None, before=None, indent=None):
    p = doc.add_paragraph()
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    if before is not None: p.paragraph_format.space_before = Pt(before)
    if indent is not None: p.paragraph_format.left_indent = Cm(indent)
    # **bold** inline markup
    for i, part in enumerate(re.split(r"\*\*", text)):
        if part:
            font(p.add_run(part), size=size, bold=bold or i % 2 == 1, italic=italic)
    return p


def head(text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7 if level == 1 else 4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    font(p.add_run(text), size=12 if level == 1 else 10.5, bold=True, color="1F3864")
    return p


def shade(cell, hexcolor):
    tcPr = cell._element.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def table(rows, widths, header=True, size=9):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.width = Cm(widths[j])
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            font(c.paragraphs[0].add_run(str(v)), size=size, bold=header and i == 0, name=None)
            if header and i == 0: shade(c, "D9E2F3")
    return t


def poem_table(cells, widths, lang):
    """cells: list of (original, english) pairs -> one row per pair, original | translation"""
    t = doc.add_table(rows=len(cells), cols=2)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (orig, eng, label) in enumerate(cells):
        a, b = t.cell(i, 0), t.cell(i, 1)
        a.width, b.width = Cm(widths[0]), Cm(widths[1])
        pa = a.paragraphs[0]; pa.paragraph_format.space_after = Pt(1)
        font(pa.add_run(label + "\n"), size=8.5, bold=True, color="1F3864")
        if lang == "zh":
            font(pa.add_run(orig), name="SimSun", size=11)
        else:
            font(pa.add_run(orig), name="Nirmala UI", cs="Nirmala UI", size=9.5)
        pb = b.paragraphs[0]; pb.paragraph_format.space_after = Pt(1)
        font(pb.add_run("English (Google Translate)\n"), size=8.5, bold=True, color="1F3864")
        font(pb.add_run(eng), size=9.5, italic=True)
    return t


def fmt_zh(body):
    """split a ci into its two stanzas (上阕 / 下阕) with one clause per line"""
    clauses = re.findall(r"[^，。、？！；]+[，。、？！；]", body)
    half = len(clauses) // 2
    return "".join(clauses[:half]) + "\n" + "".join(clauses[half:]) if len(clauses) >= 8 else body


Z, B = R["zh"], R["bn"]
ZB, ZF = Z["base"], Z["ft"]
ppl = lambda l: math.exp(l)

# ------------------------------------------------------------------ title block
p = para("Teaching a Recurrent Neural Network to Write Poetry in Bengali and Chinese", size=15, bold=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
p = para("Homework — Chapter 7: Sequence Learning (Multi-target Output Networks)", size=10.5, italic=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para("**MD Pares Mahmud**     Course: Understanding Deep Neural Networks",
     size=10, align=WD_ALIGN_PARAGRAPH.CENTER, after=1)
para("Submitted: 4 November 2026", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)

# ------------------------------------------------------------------ 1
head("1. Task and Summary")
para("Chapter 7 asks whether an artificial neural network can create a poem (the 卜算子·咏梅 example). "
     "I trained two character-level recurrent networks with multiple target outputs: one on **Bengali poetry "
     "(my own language)** and one on **classical Chinese Song-dynasty ci (宋词)**. Each network reads a poem one "
     "character at a time. At every time step its target is the next character, ending with the EOS symbol. "
     "After training, the networks generate new poems by sampling one character at a time until EOS. "
     "English versions were produced with Google Translate, as the assignment requires.")
para(f"**Results.** On held-out poems the Chinese model reached a validation perplexity of "
     f"**{ppl(LZ['best_val']):.1f}** (chance level: {LZ['vocab']:,} characters) and the Bengali model reached "
     f"**{ppl(LB['best_val']):.2f}** (chance level: {LB['vocab']}). "
     f"After fine-tuning on 卜算子 poems (transfer learning), {ZF['n_pattern']} of {ZF['n_gen']} generated 卜算子 follow the "
     f"exact 5-5-7-5 | 5-5-7-5 line pattern of the tune, compared with {ZB['n_pattern']} before fine-tuning. "
     f"No full Chinese sample matched the filtered corpus.")

# ------------------------------------------------------------------ 2
head("2. Datasets")
para("I chose two corpora that are curated and openly documented, so they can be traced and checked:")
table([
    ["", "Bengali (own language)", "Chinese"],
    ["Name", "Bengali Poem Dataset (stylometric corpus)", "chinese-poetry: 全宋词 (Complete Song Ci)"],
    ["Source", "github.com/shuhanmirza/Bengali-Poem-Dataset", "github.com/chinese-poetry/chinese-poetry (宋词/)"],
    ["Reference", "M. K. B. Shuhan et al., “A Stylometric Dataset for Bengali Poems,” NLPIR 2022, ACM, pp. 176–180",
     "Open digitised text of 全宋词 (Complete Song Ci), JSON format"],
    ["Raw size", "6,070 poems, 137 poets, ~1.0 M words", "21,050 ci, 1,490 named authors, 1,421 tunes (词牌)"],
    ["Main authors", "Rabindranath Tagore (1,503), Shamsur Rahman (1,075), Jibanananda Das (390), Kazi Nazrul Islam (383)",
     "Xin Qiji (629), Su Shi (362), Liu Chenweng (354), Wu Wenying (341); 240 poems use the 卜算子 tune"],
    ["After cleaning", f"{LB['n_train']+LB['n_val']:,} poems, {LB['train_chars']/1e6:.2f} M training chars, vocab {LB['vocab']}",
     f"{LZ['n_train']+LZ['n_val']:,} poems, {LZ['train_chars']/1e6:.2f} M training chars, vocab {LZ['vocab']:,}"],
    ["Train / val split", f"{LB['n_train']:,} / {LB['n_val']} poems (95 % / 5 %, random)",
     f"{LZ['n_train']:,} / {LZ['n_val']} poems (95 % / 5 %, random)"],
], [2.6, 7.3, 7.3], size=8.5)
para("**Pre-processing.** Each Chinese ci becomes the string 词牌：正文 + EOS. The tune name comes first, so at "
     "generation time I can ask for a specific tune by feeding “卜算子：” as the prefix. Ci with damaged characters (□) "
     "and characters seen fewer than 3 times were removed. Each Bengali poem becomes title + blank line + poem + EOS, "
     "with its original line breaks kept. Rare symbols (Latin letters, stray punctuation; fewer than 50 occurrences) "
     "were removed, together with the poems that contained them. Bengali is modelled as a sequence of Unicode "
     "characters (consonants, vowel signs, ্ hasanta, etc.). The network must learn on its own how they combine into "
     "conjunct letters and words.", before=4)

# ------------------------------------------------------------------ 3
head("3. Network and Training Method (Chapter 7)")
para("As in the slides, the network has an **external input** (the current character x(t), one-hot coded and then "
     "embedded) and an **internal input** (its own state from the previous step, h(t−1)). Unlike a mono-target network, it "
     "produces a **target output at every time step**: a probability distribution over the next character. "
     "I used LSTM cells so that the memory covers a whole stanza:")
para("h(t), c(t) = LSTM( E·x(t), h(t−1), c(t−1) )        y(t) = softmax( W·h(t) + b )", italic=True,
     align=WD_ALIGN_PARAGRAPH.CENTER, after=1)
para("J = − Σₜ log yₜ[ x(t+1) ]   (sum of cross-entropy over all T targets)", italic=True,
     align=WD_ALIGN_PARAGRAPH.CENTER, after=3)
para("The multi-target error J is minimised by the BP method for multi-target outputs (back-propagation through "
     "time). The network is unrolled over T steps, which turns it into an equivalent deep feed-forward network with "
     "shared weights. The error of each output yₜ is propagated back to all earlier steps, and the gradients of "
     "the shared weights are summed over t.")
para(f"**Transfer learning for 卜算子.** Only {Z['real_total']} of the 18,281 cleaned ci use the 卜算子 tune, so the "
     f"general Song-ci model wrote good classical lines but rarely kept the tune's shape. I therefore fine-tuned "
     f"it for {LF['seconds']/60:.0f} more minutes ({LF['steps']} steps, lr 5e-4). Each mini-batch was half 卜算子 "
     f"poems ({LF['n_tune_train']} from the training split) and half general ci, so the model would not forget "
     f"its general knowledge.")
table([
    ["Setting", "Chinese model", "Bengali model"],
    ["Architecture", "Embedding 256 → 2-layer LSTM (384) → softmax", "Embedding 256 → 2-layer LSTM (384) → softmax"],
    ["Parameters", f"{LZ['params']/1e6:.2f} M", f"{LB['params']/1e6:.2f} M"],
    ["Unroll length T / batch", "64 characters / 64 sequences", "128 characters / 64 sequences"],
    ["Optimiser", "Adam, lr 2e-3 → cosine decay, gradient clipping 1.0, dropout 0.3", "same"],
    ["Training", f"{LZ['steps']:,} steps, {LZ['seconds']/60:.0f} min (CPU, PyTorch)", f"{LB['steps']:,} steps, {LB['seconds']/60:.0f} min (CPU, PyTorch)"],
    ["Fine-tuning", f"{LF['steps']} steps on 卜算子 + general ci (1:1)", "—"],
    ["Generation", "prefix “卜算子：”, temperature 0.8, top-20 sampling until EOS", "prefix = title, temperature 0.75, top-20"],
], [3.3, 7.0, 6.9], size=8.5)

# ------------------------------------------------------------------ 4
head("4. Training Results")
doc.add_picture(os.path.join(ROOT, "loss_curves.png"), width=Cm(16.5))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
para("Figure 1. Training and validation loss. The two curves stay close together, so the networks learn general "
     "patterns rather than memorising the training poems.", size=9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
zs = LZ["samples"]
first, last = zs[sorted(zs, key=int)[0]], zs[sorted(zs, key=int)[-1]]
table([
    ["", "Chinese", "Bengali"],
    ["Loss at start (≈ ln vocab)", f"{math.log(LZ['vocab']):.2f}", f"{math.log(LB['vocab']):.2f}"],
    ["Best validation loss", f"{LZ['best_val']:.3f}", f"{LB['best_val']:.3f}"],
    ["Validation perplexity", f"{ppl(LZ['best_val']):.1f}  (vs {LZ['vocab']:,} random)", f"{ppl(LB['best_val']):.2f}  (vs {LB['vocab']} random)"],
    ["Bits per character", f"{LZ['best_val']/math.log(2):.2f}", f"{LB['best_val']/math.log(2):.2f}"],
], [5.2, 6, 6], size=8.5)
para("Perplexity is the number of characters the network is still “choosing between” on average. Bengali has a small "
     "alphabet but long words. Chinese has thousands of characters, and each one carries a whole word or syllable, "
     "so its per-character perplexity is naturally much higher.", size=10, before=3)
para("**How the network learns** (Chinese samples saved during training, prefix 卜算子：):", before=2, after=1)
para(f"step {sorted(zs, key=int)[0]}:  {first[4:60]}", indent=0.5, after=0)
mid = sorted(zs, key=int)[len(zs) // 2]
para(f"step {mid}:  {zs[mid][4:60]}", indent=0.5, after=0)
para(f"step {sorted(zs, key=int)[-1]}:  {last[4:60]}", indent=0.5, after=3)
para("At first the network only produces common characters and punctuation. Then it learns the comma/full-stop rhythm, "
     "and finally whole lines of the right length with classical imagery.")

# ------------------------------------------------------------------ 5
head("5. Generated Poems")
para("All poems below were written by the trained networks and do not exist in the dataset. "
     "Only the prefix (tune name or title) was given. Each Chinese line is one couplet; lines 1–2 form the first stanza and lines 3–4 the second.", after=3)
head("5.1 Chinese: 卜算子 (same tune as the slides)", 2)
poem_table([("\n".join(x["lines"]), x["en"], x["label"]) for x in S["zh"]], [6.6, 10.6], "zh")
head("5.2 Bengali (my own language)", 2)
poem_table([(x["text"], x["en"], x["label"]) for x in S["bn"]], [8.6, 8.6], "bn")

# ------------------------------------------------------------------ 6
head("6. Evaluation and Discussion")
para(f"**Form (Chinese).** The 卜算子 tune has a fixed shape: 8 lines with 5-5-7-5 / 5-5-7-5 characters (44 in total). "
     f"For each model I generated {ZF['n_gen']} 卜算子 poems (prefix only, temperature 0.8) and checked the line lengths automatically:")
table([
    ["", "Exact 5-5-7-5 | 5-5-7-5 form", "Correct number of lines (8)", "Lines found in corpus*", "Whole poem copied"],
    ["Base model (all Song ci)", f"{ZB['n_pattern']} / {ZB['n_gen']}", f"{ZB['n_8lines']} / {ZB['n_gen']}",
     f"{ZB['lines_copied']} / {ZB['n_lines']}", f"{ZB['whole_copied']} / {ZB['n_gen']}"],
    ["Fine-tuned on 卜算子", f"{ZF['n_pattern']} / {ZF['n_gen']}", f"{ZF['n_8lines']} / {ZF['n_gen']}",
     f"{ZF['lines_copied']} / {ZF['n_lines']} ({100*ZF['lines_copied']/ZF['n_lines']:.1f} %)", f"{ZF['whole_copied']} / {ZF['n_gen']}"],
    ["Real 卜算子 in corpus", f"{Z['real_pattern']} / {Z['real_total']}", f"{Z['real_8']} / {Z['real_total']}", "—", "—"],
], [4.2, 3.6, 3.4, 3.3, 2.7], size=8.5)
para("* Each generated line of at least 5 characters was checked as a substring in the 19,668 filtered ci.", size=8.5, italic=True)
para(f"The network was never told the tune's line lengths. It learned them from examples, and fine-tuning "
     f"clearly helped: exact form rose from {ZB['n_pattern']} % to {ZF['n_pattern']} %, and correct line count from "
     f"{ZB['n_8lines']} % to {ZF['n_8lines']} %. Real poets reach {100*Z['real_pattern']/Z['real_total']:.0f} %, so "
     f"there is still a gap. Most failures are poems with one line too long or too short.")
para(f"**Originality.** Only {100*ZF['lines_copied']/ZF['n_lines']:.1f} % of the generated Chinese lines exist in the "
     f"corpus (mostly common stock phrases), and no complete poem is a copy. For Bengali, {B['lines_copied']} of "
     f"{B['n_lines']} generated lines (longer than 15 characters) appear in the corpus. The networks combine what "
     f"they learned in new ways rather than reciting it.")
para("**Content.** The Chinese ci use classical imagery (plum blossom, wind and rain, spring, wine, dusk) and put the "
     "full stops where the tune requires them, which matches the style of the slides' examples. The Bengali poems use mostly real words, "
     "correctly formed conjunct letters and the punctuation of the corpus (।, comma, dash). Their style mixes Tagore and "
     "modern poets, because those poets dominate the data. The main weakness is meaning: lines are locally fluent, "
     "but a whole poem does not develop one clear idea. A character-level LSTM only sees the last few hundred "
     "characters, and nothing in the loss rewards global coherence. Some Google Translate outputs are literal for "
     "the same reason.")
para("**Possible improvements.** Train on a GPU for longer with a larger network; add attention or a Transformer "
     "for long-range coherence; condition on the poet or topic (the Bengali dataset has genre labels); "
     "and add rhyme constraints during sampling.")

head("7. Conclusion")
para("A recurrent network with multiple target outputs, trained only by predicting the next character, learned to "
     "write new poems in two very different writing systems: Bengali and classical Chinese ci. It learned the tune "
     "structure, the poetic vocabulary and the line layout of each corpus with no hand-written rules. This "
     "confirms the claim of Chapter 7 that sequence learning with BP on multi-target outputs can capture the "
     "structure of language.")

head("References")
for r in ["[1] Zhang Yi, Understanding Deep Neural Networks, Chapter 7: Sequence Learning (lecture slides).",
          "[2] M. K. B. Shuhan, R. Dey, S. Saha, M. S. U. Anjum, T. S. Zaman, “A Stylometric Dataset for Bengali Poems,” Proc. NLPIR 2022, ACM, pp. 176–180. Data: github.com/shuhanmirza/Bengali-Poem-Dataset.",
          "[3] chinese-poetry: 最全中文诗歌古典文集数据库, github.com/chinese-poetry/chinese-poetry (宋词 / 全宋词).",
          "[4] S. Hochreiter, J. Schmidhuber, “Long short-term memory,” Neural Computation 9(8), 1997.",
          "[5] A. Karpathy, “The unreasonable effectiveness of recurrent neural networks,” 2015 (char-RNN)."]:
    para(r, size=9, after=0)

out = os.path.join(ROOT, "Poem_Generation_Homework_MD_Pares_Mahmud.docx")
doc.save(out)
print("saved", out)
