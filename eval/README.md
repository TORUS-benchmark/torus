# Scoring

This folder scores a predictions file and never imports a model.

| File | What it does |
|---|---|
| `score.py` | Scores a predictions file: coherence, breakdowns, bootstrap intervals, optional metrics |
| `answer.py` | Turns a model's reply into one of the letters A to F |
| `schema.py` | Loads the tests and letters the options |
| `fetch.py` | Downloads the tests from Hugging Face |
| `metrics/` | Optional audio metrics: `wer`, `cm`, `pq`, `kl`, `fad` |

## Get the tests

```
python -m eval.fetch
```

This downloads `torus-meta.json` (one row per question), `provenance.json` and `dataset_info.json`
(counts and checksum) from the Hugging Face dataset
[`CentificAIResearch/torus`](https://huggingface.co/datasets/CentificAIResearch/torus) into
`data/`, and verifies the checksum. If the dataset is private or gated for you, set `HF_TOKEN`
first. The same dataset also holds the audio every evaluated system generated, under
`inference/<system>/<test_id>/s<stage>.wav`; you do not need it to run your own model.

## Score a run

```
python -m eval.score --predictions predictions.json --output_dir results/
```

Coherence needs only the predictions file. Each reply is resolved to a letter by `eval/answer.py`
and compared with the key. The report gives an overall rate and rates by audio type, family, task,
domain, stage and question type, each with a 95% interval from a bootstrap over tests. Outputs:
`per_question.jsonl`, `summary.json` and `taxonomy.json` in `--output_dir`.

All 1,053 questions are scored. A question with no answer, or a reply that cannot be resolved to
one option, counts as wrong; it is never dropped. `--only-answered-tests` scores just the tests
present in the predictions file, for a partial run.

A note on chance: the correct answer is not spread perfectly evenly over the six letters (A is
correct 207 times, B 154), so a model that always answers one letter scores between 14.6% and
19.7%, not exactly 16.7%.

## Optional audio metrics

```
pip install -r requirements-metrics.txt
python -m eval.score --predictions predictions.json --output_dir results/ \
  --metrics wer,cm,pq,kl,fad --gold-dir /path/to/inference/cascaded
```

- `wer`: word error rate on speech stages (Whisper large-v3 against the hidden transcript). A
  leading "please call stella", the voice-reference line some speech generators repeat, is
  stripped before scoring.
- `cm`: correct-modality rate (the top CLAP label against the clip's audio type).
- `pq`: production quality, 1 to 10 (audiobox-aesthetics).
- `kl`: PaSST AudioSet-tag KL divergence against the matching reference clip.
- `fad`: Frechet audio distance (VGGish) against the reference set.

`kl` and `fad` need reference clips, passed with `--gold-dir` in the same layout as generated
clips, `{test_id}/s{stage}.wav`. The paper uses the Cascaded Baseline clips, which are in the
dataset under `inference/cascaded/`. Clip paths in the predictions file are absolute; if the clips
folder has moved, pass its new location with `--clips-root`.

## How a reply becomes a letter

`answer.py` reads a reply in this order, and the first rule that fires wins:

1. A bare letter: `C`, `(C)`, `C.`
2. Exactly one option's text
3. A leading letter followed by more text: `E. So, what do you think?`
4. An answer marker followed by the choice: `answer: C`, `The answer is B`
5. A bare index: `2`
6. Exactly one option's text inside a longer or truncated reply

A reply that matches several options, or none, is unresolved and counts as wrong.
