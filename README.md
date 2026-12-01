# Bengali and Chinese Poem Generator

MD Pares Mahmud

For my Chapter 7 sequence-learning homework, I trained two character-level LSTMs in PyTorch. One models Bengali poetry and the other models classical Chinese Song ci. Each model predicts the next character and can generate a poem from a Bengali title or a Chinese tune name.

## Try it

The trained checkpoints are included, so generation works without downloading the datasets. I tested this on Python 3.13 with CPU PyTorch.

```sh
python -m pip install -r requirements.txt
python -X utf8 poem_rnn.py generate --lang bn --n 1 --seed 2025
python -X utf8 poem_rnn.py generate --lang zh --n 1 --seed 2025
```

The defaults use the Bengali title `নদী` and the Chinese tune `卜算子：`. Use `--prime` for a different prompt. For the fine-tuned Chinese checkpoint, run this from the project directory.

```sh
python -X utf8 -c "import poem_rnn as p; m, stoi, chars = p.load('zh', 'model_zh_ft.pt'); print(p.sample(m, stoi, chars, p.CFG['zh']['primes'][0], max_len=200))"
```

## Results

The Chinese and Bengali base models reached validation perplexities of 107.4 and 6.88 per character, respectively. They use different character vocabularies.

| 卜算子 generation, 100 samples per checkpoint | Base | Fine-tuned |
| --- | ---: | ---: |
| Exact line-length pattern (5–5–7–5 twice) | 0 | 9 |
| Eight lines | 9 | 26 |

Fine-tuning improved the sampled line structure. Final loss on the 11 held-out 卜算子 poems rose from 4.641 to 4.674. The line-length check covers structure. The samples still show uneven phrasing and coherence.

![Training and validation loss for Chinese and Bengali](loss_curves.png)

[Homework report and translated examples](report.pdf) · [Evaluation results](results.json)

## Reproduce the experiment

- Place the `ci.song.*.json` files from the `宋词` directory in [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) under `data/songci/`.
- Clone the [Bengali Poem Dataset](https://github.com/shuhanmirza/Bengali-Poem-Dataset) into `data/bengali/`. The project used the dataset by M. K. B. Shuhan et al., presented at NLPIR 2022.

```sh
python -X utf8 poem_rnn.py train --lang zh --minutes 45
python -X utf8 poem_rnn.py train --lang bn --minutes 45
python -X utf8 poem_rnn.py finetune --lang zh --minutes 8
python -X utf8 make_results.py
```

Training writes the checkpoints and logs in the project directory. The number of steps in these time-limited runs depends on the hardware. `make_results.py` generates the sample metrics and loss plot. `python build_paper.py` rebuilds the editable report from the stored results, logs, and selected translations.
