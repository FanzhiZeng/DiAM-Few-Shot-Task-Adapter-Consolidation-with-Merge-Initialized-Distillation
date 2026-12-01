"""The efficiency table (docs/experiments.md): what each method stores, how long it takes
to prepare (merge and lam, teachers, training) and how long a forward pass takes, on seed
42 and K = 50. Run it with the GPU otherwise idle: it times.

    uv run python scripts/experiments/main/efficiency.py
"""

from __future__ import annotations

import time

import torch
from transformers import AutoTokenizer

from src.config import load_index, load_method, load_setup, method_hash
from src.data.glue import Collator, encode, load_split
from src.eval.efficiency import forward_ms, interleaved_ms, peak_mb, reset_peak, stored, table
from src.eval.report import write_csv
from src.experiment import command_line, finish, new_record
from src.methods.run import Context, prepare
from src.modeling.encoder import EncoderClassifier
from src.modeling.store import load_expert, load_theta0

METHODS = ("experts", "fewshot", "mtl", "adapter_distill", "mdre_only", "mdre_sft", "mdre_sft_kd")
SEED, K, BATCHES, ROUNDS, REPEATS, WARMUP = 42, 50, (1, 64), 5, 20, 5
QUESTION = ("How much does one merged adapter save in storage, and "
            "what do the methods cost to prepare and to run?")


def main() -> None:
    setup, index = load_setup("bert_seqbn_glue"), load_index()
    methods = [load_method(m, index) for m in METHODS]
    config = {"question": QUESTION, "seed": SEED, "k": K, "batches": list(BATCHES),
              "rounds": ROUNDS, "repeats": REPEATS, "warmup": WARMUP,
              "methods": {m.name: method_hash(m) for m in methods}}
    record = new_record("main", "efficiency", config, command_line())
    print(f"record: {record}", flush=True)
    costs, models, slots = [], {}, {}
    try:
        tok = AutoTokenizer.from_pretrained(setup.backbone)
        collator, device = Collator(tok, setup.tasks), torch.device("cuda")
        train, val = ({t: encode(t, load_split(t, s, SEED, K), tok) for t in setup.tasks}
                      for s in ("train", "val"))
        test = {t: encode(t, load_split(t, "test"), tok) for t in setup.tasks}
        ctx = Context(SEED, K, load_theta0(setup, SEED),
                      {t: load_expert(setup, t, SEED) for t in setup.tasks}, train, val)
        batches = {size: {t: collator(d.features[:size], task=t) for t, d in test.items()}
                   for size in BATCHES}
        for m in methods:   # a fresh model each, kept for the timing below
            base = reset_peak()
            model = EncoderClassifier(setup, device)
            start = time.perf_counter()
            prepared = prepare(model, m, ctx, collator)
            torch.cuda.synchronize()
            row = {"method": m.name, **stored(model, prepared.slots),
                   "prepare_s": time.perf_counter() - start, "prepare_peak_mb": peak_mb(base)}
            for size, b in batches.items():
                reset_peak()
                forward_ms(model, prepared.slots, b, repeats=1, warmup=0)
                row[f"infer_peak_mb_b{size}"] = peak_mb(base)
            costs.append(row)
            models[m.name], slots[m.name] = model, prepared.slots
            print(f"{m.name}: {row['prepare_s']:.0f} s", flush=True)
        latency = [{"batch": size, **r} for size, b in batches.items()
                   for r in interleaved_ms(models, slots, b, ROUNDS, REPEATS, WARMUP)]
    except BaseException as e:
        finish(record, f"failed: {type(e).__name__}: {e}")
        raise
    write_csv(record / "outputs" / "costs.csv", costs)
    write_csv(record / "outputs" / "latency.csv", latency)
    display = {m.name: m.display for m in methods}
    lines = [f"# {record.name}", "", "## Question", "", QUESTION, "", "## Setup", "",
             f"- `bert-base-uncased` × `seq_bn` (rf 16), GLUE 7; seed {SEED}, K = {K}; one run "
             "of each method, in the order listed, each on a fresh model kept for the timing. "
             "GPU, versions, command and commit in `meta.json`.",
             "- **Storage**: the adapters (one per distinct slot the tasks read) and the 7 "
             "heads, fp32. The backbone (shared by every method) is not counted.",
             "- **Prepare**: wall time of `prepare` (merge and λ on val, the teachers' "
             "logits or states, training and its val scoring), synchronised. Its peak, and the "
             "inference peak (one pass per task), are `torch.cuda.max_memory_allocated` less "
             "what was allocated, after a garbage collection, before the method's model was "
             "built (the earlier methods' models): the backbone is included. AdapterDistil "
             "starts from the adapter MTL trained just before, so its full cost is its row plus "
             "MTL's. The experts' own training is not timed here.",
             f"- **Forward**: one pass over the first {' or '.join(map(str, BATCHES))} test "
             "examples of each task, already on the GPU, fp32, timed after every method is "
             f"prepared, in {ROUNDS} rounds: each round times every method in turn, starting one "
             "method later each round, so the GPU warming up falls on every method alike. Per "
             f"round and task, the median of {REPEATS} passes, each timed with CUDA events, "
             f"after {WARMUP} warm-up passes; shown, per task the median over the rounds, then "
             "the mean over the 7 tasks.",
             "", "## Results", "", table(costs, latency, display, BATCHES), "## Conclusion",
             "", "_Written after reading the results._", ""]
    (record / "README.md").write_text("\n".join(lines), encoding="utf-8")
    finish(record, "finished")


if __name__ == "__main__":
    main()
