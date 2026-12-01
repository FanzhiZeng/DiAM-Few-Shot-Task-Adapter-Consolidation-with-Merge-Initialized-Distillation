# dataset/

The GLUE splits every experiment reads, built by

```bash
uv run python scripts/prepare_data.py
```

It downloads `nyu-mll/glue` from the Hugging Face Hub at a fixed revision (`bcdcba79`), builds every split the experiments read (`src/data/prepare.py`), and checks each against `checksums.json`: the sha256 of the split's rows, every column, in order, for the 309 splits the paper's numbers come from. A split already on disk is not built again, only checked, so a run that stopped (a broken download, say) is simply run again. About 380 MB of raw data and 480 MB of splits, a few minutes once downloaded. On a slow or unstable connection the download can break off; running the script again resumes it.

```text
raw/nyu-mll__glue/<task>/        GLUE as downloaded
share/                           splits that depend on the task only, stored once
  test/<task>/                   the test set: GLUE's validation split (MNLI: matched)
  test_mismatched/mnli/          MNLI's validation_mismatched, reported separately
  test_mini/<task>/              the development subset, never reported
processed/<task>_seed<s>_k<k>/   the few-shot train / val of one seed and budget, and meta.json
```

**The test sets are in `share/`**, not in every `processed/` directory: a test set depends on the task alone, so storing it once makes "every number is measured on the same test set" hold by construction.

**`test_mini`** holds at most 1,000 examples per task (all of them when fewer), stratified by label with quotas by largest remainder, drawn with a fixed seed. Dry runs score it; its numbers are never reported.

## The labelled budget

**K is each task's whole labelled budget**, not the size of its training set:

```
n_val   = round(0.2 · K)
n_train = K − n_val
```

K = 50 gives 40 train / 10 val. Checkpoint selection spends the same K; there is **no separate validation pool**. The selection score is the macro average over the 7 tasks, so a selection effectively sees 7 · n_val examples, not n_val.

The K examples are drawn from GLUE's train split, stratified by label, and then split into train and val, both with the replicate's seed (42, 3407 or 100); each (task, seed, K) is drawn on its own. The budgets are K = 10, 20, 50, 100, 200, 400, and `full`: the whole train split, split 80/20 the same way, on which the experts were trained and selected.

**Known limitation**: at K = 10, n_val = 2, and MNLI has 3 classes, so its val cannot cover every class; that split is drawn at random instead of stratified, and `meta.json` says so (`"stratified": false`). Conclusions at K ≤ 20 are weaker.

## meta.json

Each `processed/` directory has a `meta.json`:

```json
{"task": "rte", "seed": 42, "k": 50, "train": 40, "val": 10, "stratified": true}
```
