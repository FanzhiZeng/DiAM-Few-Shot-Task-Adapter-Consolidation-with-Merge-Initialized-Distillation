# DiAM

DiAM merges task-specific adapters when each task has only a few labelled examples. Given $T$ expert adapters, each trained on its task's full data, and $K$ labelled examples per task, it first merges the experts into one shared adapter (Stage I, a merging method X), then trains that adapter and the task heads on the $K$ examples with cross-entropy and a distillation term from the experts, each example weighting the teachers by their confidence in its gold label (Stage II, X + SFT + KD).

| Backbone | PEFT | Tasks |
|---|---|---|
| `bert-base-uncased` | bottleneck adapter (`seq_bn`, reduction factor 16) | 7 GLUE tasks: CoLA, MNLI, MRPC, QNLI, QQP, RTE, SST-2 |
| `roberta-base` (main table only) | the same | the same |

## Setup

Python 3.12 and [`uv`](https://docs.astral.sh/uv/). The experiments ran on one RTX 3090 Ti (24 GB).

```bash
uv sync
uv run python scripts/prepare_data.py     # GLUE → dataset/, checked against dataset/checksums.json
```

`pyproject.toml` sets the Aliyun mirror of PyPI as the package index, and `uv.lock` was resolved against it. The first run of anything that loads a backbone downloads `bert-base-uncased` or `roberta-base` from the Hugging Face Hub.


## Running

```bash
uv run python scripts/experiments/run.py --config configs/experiments/main_table.yaml --dry-run   # minutes
uv run python scripts/experiments/run.py --config configs/experiments/main_table.yaml             # main tables (bert and roberta)
```

Every run writes a new record under `exp_records/` with its config, command, commit, versions, results and a README generated from them.

## Layout

```
configs/      setups/ (backbone × PEFT × tasks), merges/, recipes/, methods/ (one file per method,
              listed in index.yaml), experiments/ (which methods, seeds and K each experiment runs)
dataset/      the splits (dataset/README.md); checksums.json is tracked, the data is not
scripts/      prepare_data.py; experiments/run.py (an experiment file → a record);
              experiments/main/ (the experiments that are not a list of methods, and the models);
              data_analysis/ (paired differences from records)
src/          common (parameters, setups, IO, paths, named RNG streams), data, modeling (adapter
              slots, heads, encoder, models/ on disk), merging (the four stages and the prior),
              training (trainer, objective, teachers), methods (recipes), eval, config, experiment
models/       adapters/<backbone>__<peft>/{init/seed<n>, experts/<task>/seed<n>, mtl_expert/seed<n>}
exp_records/  {main,explore}/<name>__<YYYYmmdd-HHMM>/{config.yaml, meta.json, README.md, code/, outputs/}
```

A method is a recipe (adapter layout × initialisation × objective × heads) plus a merge, written in YAML; one typed loader builds it (`src/config.py`). A method's name never changes meaning: `tests/test_configs.py` pins every method's hash, so a changed method needs a new name.

## License

Apache License 2.0 ([`LICENSE`](LICENSE)).
