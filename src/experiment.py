"""Experiment records: a run writes a new directory under exp_records/ and never overwrites one.

    exp_records/{main,explore}/<name>__<YYYYmmdd-HHMM>/
        config.yaml  meta.json  README.md  code/  outputs/

A record is created once and never overwritten. ``run`` goes seed -> K -> method in one
process, so the backbone loads once; it appends to ``outputs/results.csv`` after every
method, so a failed run keeps what it finished, and writes the README's Setup and Results
from the record's own files at the end. ``selection.csv`` holds every lam candidate's val
score, ``checkpoints.csv`` every val score a training run was selected on.
"""

from __future__ import annotations

import csv
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from src.common.io import read_json, write_json
from src.common.paths import EXP_RECORDS, ROOT
from src.common.structs import to_dict
from src.config import Experiment, method_hash
from src.data.glue import Collator, encode, load_split, split_dir
from src.eval.classification import score
from src.eval.report import gaps, gaps_markdown, read_csv, results_markdown, write_csv
from src.methods.run import Context, prepare
from src.modeling.encoder import EncoderClassifier
from src.modeling.store import load_expert, load_mtl_expert, load_theta0

RESULT_FIELDS = ("method", "seed", "k", "task", "split", "metric", "value", "n")
SELECTION_FIELDS = ("method", "seed", "k", "candidate", "val_score", "chosen", "at_edge")
CHECKPOINT_FIELDS = ("method", "seed", "k", "task", "epoch", "val_score", "chosen")
SNAPSHOT = ("src", "scripts", "configs", "pyproject.toml", "uv.lock")


def create_record(exp: Experiment, kind: str, command: list[str], dry_run: bool = False,
                  root: Path = EXP_RECORDS) -> Path:
    config = {"experiment": exp.name, "question": exp.file.question,
              "setup": to_dict(exp.setup), "seeds": list(exp.file.seeds),
              "k": list(exp.file.k), "reference": exp.file.reference, "notes": exp.file.notes,
              "methods": {m.name: {"sha256": method_hash(m), **to_dict(m)} for m in exp.methods}}
    return new_record(kind, exp.name + ("__dryrun" if dry_run else ""), config, command,
                      dry_run, root)


def new_record(kind: str, name: str, config: dict, command: list[str], dry_run: bool = False,
               root: Path = EXP_RECORDS) -> Path:
    """A fresh record directory: config.yaml, meta.json, code/ and an empty outputs/.
    Explore scripts call it directly and write their own outputs and README."""
    path = root / kind / f"{name}__{datetime.now():%Y%m%d-%H%M}"
    path.mkdir(parents=True, exist_ok=False)   # never overwrite a record
    (path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                                      encoding="utf-8")
    write_json(path / "meta.json", {
        "command": command, "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")), "dry_run": dry_run,
        "started": datetime.now().isoformat(timespec="seconds"), "finished": None,
        "status": "running", "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available()
        else None, "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "transformers", "adapters", "datasets")}})
    for item in SNAPSHOT:
        src, dst = ROOT / item, path / "code" / item
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        elif src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    (path / "outputs").mkdir()
    return path


def run(exp: Experiment, record: Path, device: torch.device, dry_run: bool = False) -> None:
    """Every method of ``exp`` for every seed and K; on failure meta.json says so."""
    try:
        _run(exp, record, device, dry_run)
    except BaseException as e:
        finish(record, f"failed: {type(e).__name__}: {e}")
        raise
    finish(record, "finished")


def _run(exp: Experiment, record: Path, device: torch.device, dry_run: bool) -> None:
    setup, out = exp.setup, record / "outputs"
    tok = AutoTokenizer.from_pretrained(setup.backbone)
    collator = Collator(tok, setup.tasks)
    model = EncoderClassifier(setup, device)
    splits = ("test_mini",) if dry_run else ("test", "test_mismatched")
    test = {(t, s): encode(t, load_split(t, s), tok)
            for s in splits for t in setup.tasks if split_dir(t, s).exists()}
    seeds = exp.file.seeds[:1] if dry_run else exp.file.seeds
    results = _Appender(out / "results.csv", RESULT_FIELDS)
    selection = _Appender(out / "selection.csv", SELECTION_FIELDS)
    checkpoints = _Appender(out / "checkpoints.csv", CHECKPOINT_FIELDS)
    for seed in seeds:
        theta0 = load_theta0(setup, seed)
        experts = {t: load_expert(setup, t, seed) for t in setup.tasks}
        mtl_expert = (load_mtl_expert(setup, seed)
                      if any(m.recipe.init == "mtl_expert" for m in exp.methods) else None)
        for k in exp.file.k:
            train, val = ({t: encode(t, load_split(t, split, seed, k), tok) for t in setup.tasks}
                          for split in ("train", "val"))
            ctx = Context(seed, k, theta0, experts, train, val, mtl_expert)
            for method in exp.methods:
                start = time.time()
                prepared = prepare(model, method, ctx, collator)
                key = {"method": method.name, "seed": seed, "k": k}
                if prepared.lam is not None:
                    selection.add([{**key, "candidate": c, "val_score": v,
                                    "chosen": int(c == prepared.lam.value),
                                    "at_edge": int(c == prepared.lam.value
                                                   and prepared.lam.at_edge)}
                                   for c, v in prepared.lam.scores.items()])
                for task, trained in prepared.trained.items():
                    checkpoints.add([{**key, "task": task, "epoch": e, "val_score": v,
                                      "chosen": int(e == trained.best)}
                                     for e, v in trained.history])
                data = {**{(t, "val"): d for t, d in val.items()}, **test}
                rows = []
                for (task, split), d in data.items():
                    model.slots.activate(prepared.slots[task])
                    s = score(model, d, collator)
                    rows += [{**key, "task": task, "split": split, "metric": m, "value": v,
                              "n": len(d)} for m, v in s.metrics.items()]
                    write_json(out / "predictions" / method.name / f"seed{seed}_k{k}" / split
                               / f"{task}.json", {"predictions": s.preds.tolist(),
                                                  "labels": s.labels.tolist()})
                results.add(rows)
                main = [r for r in rows if r["metric"] == "main"]
                print(f"[seed {seed}, K {k}] {method.name}: " + ", ".join(
                    f"{sp} {np.mean([r['value'] for r in main if r['split'] == sp]) * 100:.1f}"
                    for sp in ("val", *splits)) + f" ({time.time() - start:.0f} s)", flush=True)
    _write_readme(exp, record, splits[0])


class _Appender:
    """A CSV written row by row, so a run that stops keeps what it finished."""

    def __init__(self, path: Path, fields: tuple[str, ...]) -> None:
        self.path, self.fields = path, fields
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(fields)

    def add(self, rows: list[dict]) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerows(rows)


def _write_readme(exp: Experiment, record: Path, split: str) -> None:
    rows = read_csv(record / "outputs" / "results.csv")
    selection = read_csv(record / "outputs" / "selection.csv")
    checkpoints = read_csv(record / "outputs" / "checkpoints.csv")
    methods = [m.name for m in exp.methods]
    display = {m.name: m.display for m in exp.methods}
    text, summary, paired = results_markdown(rows, selection, checkpoints, methods, display,
                                             exp.setup.tasks, exp.file.reference, split)
    gap_rows = gaps(rows, exp.file.reference, exp.file.gaps, exp.setup.tasks, split)
    if gap_rows:
        write_csv(record / "outputs" / "gaps.csv", gap_rows)
        text += "\n" + gaps_markdown(gap_rows, display, exp.setup.tasks, split)
    write_csv(record / "outputs" / "summary.csv", summary)
    if paired:
        write_csv(record / "outputs" / "paired.csv", paired)
    meta = read_json(record / "meta.json")
    setup = exp.setup
    lines = [f"# {exp.name}", "", "## Question", "", exp.file.question.strip(), "",
             "## Setup", "",
             f"- **Models**: `{setup.backbone}` × `{setup.peft.KIND}` "
             f"(reduction factor {setup.peft.reduction_factor}) × {len(setup.tasks)} GLUE "
             f"tasks; each seed's θ0 and experts from `models/adapters/{setup.tag}/`.",
             f"- **Seeds** {', '.join(map(str, exp.file.seeds))}; **K** "
             f"{', '.join(map(str, exp.file.k))} (each seed's own train/val split).",
             "- **Methods**: " + "; ".join(f"{m.display} ({exp.index[m.name].desc})"
                                          for m in exp.methods) + ".",
             "- **Held fixed** for every method: θ0, the experts, the split, the test sets "
             "(`dataset/share/`), and evaluation (fp32, max length 256).",
             *_training_lines(exp),
             *[line for line in exp.file.notes.strip().splitlines()],
             f"- **Commit** `{meta['commit']}`{' (dirty)' if meta['dirty'] else ''}; "
             f"**command** `{' '.join(meta['command'])}`; GPU {meta['gpu']}; "
             + ", ".join(f"{p} {v}" for p, v in meta["versions"].items()) + "."]
    if meta["dry_run"]:
        lines.append(f"- **Dry run**: `{split}` and one seed only. These numbers are not "
                     "results and are never cited.")
    lines += ["", "## Results", "", text, "## Conclusion", "",
              "_Written after reading the results._", ""]
    (record / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _training_lines(exp: Experiment) -> list[str]:
    """One Setup bullet per training spec, naming the methods trained with it."""
    specs: dict = {}
    for m in exp.methods:
        if m.recipe.train is not None:
            specs.setdefault(m.recipe.train, []).append(m)
    return [f"- **Training** ({', '.join(m.display for m in ms)}): shared adapter and every "
            "task head, from the experts' heads"
            + "".join(f" ({m.display}: each task's adapter and head on that task alone, "
                      "selected on its val)" for m in ms if m.recipe.adapters == "per_task")
            + f"; AdamW lr {s.lr:g}, batch {s.batch_size} "
            f"({s.batch_size // s.grad_accumulation} × {s.grad_accumulation}), {s.epochs} epochs, "
            f"warmup {s.warmup:g} then linear decay, weight decay {s.weight_decay:g}, "
            f"grad-norm clip {s.max_grad_norm:g}, {'bf16' if s.bf16 else 'fp32'}. The checkpoint "
            f"is the best val Avg of epochs {s.eval_every}, {2 * s.eval_every}, … and the last "
            "(ties to the earlier), kept in memory."
            for s, ms in specs.items()]


def finish(record: Path, status: str) -> None:
    meta = read_json(record / "meta.json")
    meta.update(finished=datetime.now().isoformat(timespec="seconds"), status=status)
    write_json(record / "meta.json", meta)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def command_line() -> list[str]:
    return ["uv", "run", "python", *sys.argv]
