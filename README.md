# ThreadTarget: Tracing Abuse of Public Figures in Multilingual Conversations

Run the commands from the extracted `ThreadTarget` directory.

## 1. Read the dataset

`data/ThreadTarget.jsonl` contains 7,923 posts. `data/groups.jsonl` links their IDs into 1,737 discussions and records the evaluation split and separate judgments for posts with two monitored figures.

| Field | Meaning |
|---|---|
| `id` | X post ID, stored as a string. |
| `T1_label` | Attack on a monitored figure (`P`), attack on others only (`O`) or no attack (`N`). The scorer skips `no_hard_reference`. |
| `T2_label` | Primary attack type, or `null` if unavailable or inapplicable. |
| `T3_loc` | Each `char_pos` gives a zero-based `start-end` range in the original post. Use `text[start:end]`. An empty array is a negative reference and `null` means unscored. |

```python
import json

with open("data/ThreadTarget.jsonl", encoding="utf-8") as f:
    posts = {row["id"]: row for row in map(json.loads, f)}
print(len(posts))
```

## 2. Recompute the paper results

Use Python 3.9+ with the standard library. No model or post text is required.

```sh
python3 evaluate.py
```

| Command | Evaluation |
|---|---|
| `python3 evaluate.py mentions` | Compare attack rates by reply destination among explicit mentions. |
| `python3 evaluate.py context` | Compare POST and GROUP on all 7,923 posts. |
| `python3 evaluate.py reading` | Compare READ, ROLE and ROLE-E on 7,249 evaluation posts, including 4,491 with an eligible source link. |

The offline run uses archived T1 and T2 predictions and T3 overlap counts from `data/paper.jsonl.gz`. It reports T1 macro-F1 and T2 and T3 micro-F1 on a 0–100 scale.

## 3. Evaluate a local model with Transformers

1. Use a separate Python 3.10 environment. Install PyTorch for your hardware and the evaluation dependencies. The tested versions are shown below.

   ```sh
   python3 -m pip install torch==2.9.1 transformers==5.10.4 accelerate==1.14.0 tokenizers==0.22.1 llguidance==0.7.19
   ```

2. Retrieve the original posts by `id` through authorized X access. Save a UTF-8 `posts.jsonl` with one object per line containing `id` (string), `author` (handle including `@`), `text` and optionally `name` (display name). Preserve whitespace, mentions and links. The script checks complete groups against the original text and uses author records to identify the monitored figures.

3. Replace `/path/to/Qwen3-8B` with a local directory containing the model weights, configuration and tokenizer with its chat template. Transformers loads the model directly from disk. Test one focal post, then remove `--limit 1` for the full run.

   ```sh
   python3 evaluate.py --model /path/to/Qwen3-8B --posts posts.jsonl --limit 1
   python3 evaluate.py --model /path/to/Qwen3-8B --posts posts.jsonl
   ```

   To run a single model comparison, insert `context` or `reading` after `evaluate.py`. The script uses the visible CUDA devices or falls back to CPU. Greedy decoding uses the paper’s JSON grammar and a 2,048-token output budget. Full runs require all relevant groups.

New runs score T3 against the released original-text positions. The offline paper results use archived overlap counts on translated text, so the T3 scores can differ.
