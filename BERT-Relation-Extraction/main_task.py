"""ALBERT关系分类：训练、验证集选模及最终测试。

默认ENTITY START基线可直接运行；CLS实验需先修改
src/model/ALBERT/modeling_albert.py中的两处课堂TODO。
"""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AlbertTokenizer
from src.model.ALBERT.modeling_albert import AlbertRelationClassifier

HERE = Path(__file__).resolve().parent
MARKERS = ["[E1]", "[/E1]", "[E2]", "[/E2]"]


def load_tokenizer(model_dir):
    # sentencepiece 0.2.0 on Windows fails to open a Unicode filename even
    # when Python can read it. Keep the original slow-tokenizer algorithm;
    # only its initial model-file load goes through an ASCII temporary path.
    vocab = Path(model_dir) / "spiece.model"
    with tempfile.TemporaryDirectory(prefix="albert_sentencepiece_") as tmp:
        temporary_vocab = Path(tmp) / "spiece.model"
        temporary_vocab.write_bytes(vocab.read_bytes())
        tokenizer = AlbertTokenizer.from_pretrained(str(model_dir),
            vocab_file=str(temporary_vocab), local_files_only=True)
    tokenizer.vocab_file = str(vocab)
    return tokenizer


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def read_semeval(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    index = 0
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        sid, quoted = lines[index].split("\t", 1)
        text = quoted[1:-1]
        for old, new in zip(["<e1>", "</e1>", "<e2>", "</e2>"], MARKERS):
            if text.count(old) != 1:
                raise ValueError(f"Invalid entity markers at sample {sid}")
            text = text.replace(old, new)
        rows.append({"id": int(sid), "text": text, "label": lines[index + 1].strip()})
        if not lines[index + 2].startswith("Comment"):
            raise ValueError(f"Invalid SemEval comment at {sid}")
        index += 3
    return rows


def stratified_split(rows, seed, dev_size=800):
    # One directional class has only one training example. Retain singleton
    # classes in train; apportion the remaining dev quota by largest remainder.
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["label"], []).append(i)
    quotas = {label: min(len(indices) - 1, int(len(indices) * dev_size / len(rows)))
              for label, indices in groups.items()}
    remaining = dev_size - sum(quotas.values())
    order = sorted(groups, key=lambda name: (-(len(groups[name]) * dev_size / len(rows) - quotas[name]), name))
    for name in order:
        if remaining and quotas[name] < len(groups[name]) - 1:
            quotas[name] += 1
            remaining -= 1
    if remaining:
        raise ValueError("Could not allocate requested stratified dev size")
    rng = random.Random(seed)
    train, dev = [], []
    for label, indices in groups.items():
        indices = indices.copy(); rng.shuffle(indices)
        dev.extend(indices[:quotas[label]])
        train.extend(indices[quotas[label]:])
    rng.shuffle(train); rng.shuffle(dev)
    return train, dev


def encode_rows(rows, tokenizer, label2id, max_length):
    marker_ids = [tokenizer.convert_tokens_to_ids(m) for m in MARKERS]
    if len(set(marker_ids)) != 4 or tokenizer.unk_token_id in marker_ids:
        raise ValueError("All four entity markers must be distinct known tokens")
    encoded = []
    for row in rows:
        ids = tokenizer.encode(row["text"], add_special_tokens=True)
        if len(ids) > max_length:
            # Never silently truncate away a target entity or drop a sample.
            raise ValueError(f"Sample {row['id']} has {len(ids)} tokens; max_length={max_length}")
        if ids[0] != tokenizer.cls_token_id or any(ids.count(m) != 1 for m in marker_ids):
            raise ValueError(f"Entity markers/CLS invalid for sample {row['id']}")
        encoded.append({"ids": ids, "starts": [ids.index(marker_ids[0]), ids.index(marker_ids[2])],
                        "label": label2id[row["label"]], "sample_id": row["id"]})
    return encoded


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        ids = pad_sequence([torch.tensor(r["ids"], dtype=torch.long) for r in rows],
                           batch_first=True, padding_value=self.pad_id)
        return {"input_ids": ids, "attention_mask": ids.ne(self.pad_id),
                "entity_starts": torch.tensor([r["starts"] for r in rows]),
                "labels": torch.tensor([r["label"] for r in rows]),
                "sample_ids": [r["sample_id"] for r in rows]}


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()
            if k in {"input_ids", "attention_mask", "entity_starts"}}


def check_run_directory(out):
    # Older versions wrote these setup files before checking the classroom
    # TODOs. A directory containing only setup files can safely be retried;
    # any training log, checkpoint or other output keeps overwrite protection.
    if out.exists():
        setup_files = {"config.json", "split.json", "tokenizer"}
        if any(path.name not in setup_files for path in out.iterdir()):
            raise FileExistsError(f"Run already contains training outputs: {out}. Select a fresh --run-dir.")


@torch.no_grad()
def check_model_forward(model, batch, device, amp, num_labels):
    # Check both classroom TODOs before recording a run. The check must not
    # consume the random stream used by the subsequent training procedure.
    modes = [(module, module.training) for module in model.modules()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            model.eval()
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(**move_batch(batch, device))
            if logits.shape != (len(batch["labels"]), num_labels):
                raise ValueError(f"Expected [batch, {num_labels}] logits, got {tuple(logits.shape)}")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite logits in initial forward check")
    finally:
        for module, training in modes:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def metrics(gold, pred, names):
    # Family-level macro F1 excluding Other, with direction required for TP.
    families = sorted({name.split("(")[0] for name in names if name != "Other"})
    actual = [names[x] for x in gold]
    predicted = [names[x] for x in pred]
    family_f1 = []
    for family in families:
        tp = sum(a == p and a.startswith(family + "(") for a, p in zip(actual, predicted))
        support = sum(a.startswith(family + "(") for a in actual)
        guesses = sum(p.startswith(family + "(") for p in predicted)
        family_f1.append(2 * tp / (support + guesses) if support + guesses else 0.)
    return {"accuracy": float(accuracy_score(gold, pred)),
            "macro_f1_19": float(f1_score(gold, pred, labels=list(range(len(names))), average="macro", zero_division=0)),
            "micro_f1_19": float(f1_score(gold, pred, average="micro", zero_division=0)),
            "semeval_macro_f1_9_excluding_other": float(np.mean(family_f1)),
            "n_samples": len(gold)}


@torch.no_grad()
def evaluate(model, loader, device, amp, names):
    model.eval()
    gold, predictions, ids = [], [], []
    loss_sum = 0.
    for batch in loader:
        labels = batch["labels"].to(device)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(**move_batch(batch, device))
            loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite evaluation loss")
        loss_sum += loss.item()
        gold.extend(labels.tolist())
        predictions.extend(logits.argmax(-1).tolist())
        ids.extend(batch["sample_ids"])
    result = metrics(gold, predictions, names)
    result["loss"] = loss_sum / len(gold)
    return result, ids, gold, predictions


def run(args):
    out = args.run_dir or HERE / "runs" / args.representation
    out = Path(out)
    check_run_directory(out)
    def save(name, value):
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    def event(**value):
        value["time_beijing"] = now()
        line = json.dumps(value, ensure_ascii=False)
        with (out / "events.jsonl").open("a", encoding="utf-8") as fp:
            fp.write(line + "\n")
        print(line, flush=True)

    started, start_beijing = time.perf_counter(), now()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.amp and device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rows = read_semeval(args.train_data)
    if len(rows) != 8000:
        raise ValueError("Expected the complete 8000-example SemEval training split")
    names = list(dict.fromkeys(r["label"] for r in rows))
    if len(names) != 19:
        raise ValueError("Expected 19 directional relation classes")
    label2id = {name: i for i, name in enumerate(names)}
    train_indices, dev_indices = stratified_split(rows, args.seed)
    tokenizer = load_tokenizer(args.model_dir)
    tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
    data = encode_rows(rows, tokenizer, label2id, args.max_length)
    train_data = [data[i] for i in train_indices]
    dev_data = [data[i] for i in dev_indices]
    split = {"seed": args.seed, "train_ids": [x["sample_id"] for x in train_data],
             "dev_ids": [x["sample_id"] for x in dev_data],
             "source_sha256": hashlib.sha256(args.train_data.read_bytes()).hexdigest(),
             "policy": "direction-stratified largest remainder; singleton retained in train"}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(device=str(device), amp_enabled=amp, effective_batch_size=args.batch_size * args.accum_steps,
                  train_size=len(train_data), dev_size=len(dev_data), label2id=label2id,
                  max_train_tokens=max(len(x["ids"]) for x in data),
                  freeze_policy="course shared FFN and classification head only",
                  optimizer="Adam", scheduler="MultiStepLR milestone2 gamma0.8",
                  validation_selection="maximum dev accuracy; earliest epoch on tie",
                  transformers_version=__import__("transformers").__version__, torch_version=torch.__version__)
    model = AlbertRelationClassifier.from_pretrained(str(args.model_dir), representation=args.representation)
    model.albert.resize_token_embeddings(len(tokenizer))
    model.freeze_like_course()
    model.to(device)
    collator = Collator(tokenizer.pad_token_id)
    check_model_forward(model, collator(train_data[:1]), device, amp, len(names))
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator,
                        collate_fn=collator, num_workers=0, pin_memory=device.type == "cuda")
    dev_loader = DataLoader(dev_data, batch_size=args.eval_batch_size, collate_fn=collator,
                           num_workers=0, pin_memory=device.type == "cuda")
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[2], gamma=0.8)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_epoch = -1., None
    out.mkdir(parents=True, exist_ok=True)
    save("split.json", split)
    save("config.json", config)
    tokenizer.save_pretrained(out / "tokenizer")
    event(event="training_start", trainable_parameters=sum(p.numel() for p in parameters), **config)
    training_started = time.perf_counter()
    epoch_history = []
    skipped_steps = 0
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train(); optimizer.zero_grad(set_to_none=True)
        seen, correct, loss_sum = 0, 0, 0.
        for step, batch in enumerate(loader):
            labels = batch["labels"].to(device)
            # Actual sample count in this accumulation window, including tail.
            window_start = (step // args.accum_steps) * args.accum_steps * args.batch_size
            window_size = min(args.batch_size * args.accum_steps, len(train_data) - window_start)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(**move_batch(batch, device))
                batch_loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
                loss = batch_loss / window_size
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite train loss at epoch={epoch} step={step}")
            scaler.scale(loss).backward()
            if (step + 1) % args.accum_steps == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, 1.)
                old_scale = scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                skipped_steps += int(scaler.get_scale() < old_scale)
                optimizer.zero_grad(set_to_none=True)
            seen += len(labels)
            correct += (logits.argmax(-1) == labels).sum().item()
            loss_sum += batch_loss.item()
            if (step + 1) % 100 == 0:
                event(event="training_progress", epoch=epoch, microbatch=step + 1,
                      samples=seen, train_loss=loss_sum / seen, train_accuracy=correct / seen,
                      epoch_elapsed_seconds=round(time.perf_counter() - epoch_started, 3))
        validation, _, _, _ = evaluate(model, dev_loader, device, amp, names)
        record = dict(epoch=epoch, train_loss=loss_sum / seen, train_accuracy=correct / seen,
                      dev=validation, lr=optimizer.param_groups[0]["lr"],
                      elapsed_seconds=round(time.perf_counter() - epoch_started, 3))
        epoch_history.append(record)
        if validation["accuracy"] > best:
            best, best_epoch = validation["accuracy"], epoch
            torch.save({"model_state_dict": model.state_dict(), "representation": args.representation,
                        "label2id": label2id, "epoch": epoch, "dev": validation,
                        "backbone_config": model.albert.config.to_dict()}, out / "best_model.pt")
        event(event="epoch_end", **record, best_epoch=best_epoch)
        save("training_history.json", epoch_history)
        scheduler.step()
    training_elapsed = time.perf_counter() - training_started
    state = torch.load(out / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    # Test labels/data are consumed only after model selection is complete.
    test_started = time.perf_counter()
    test_rows = read_semeval(args.test_data)
    if len(test_rows) != 2717:
        raise ValueError("Expected all 2717 SemEval test samples")
    test_data = encode_rows(test_rows, tokenizer, label2id, args.max_length)
    test_loader = DataLoader(test_data, batch_size=args.eval_batch_size, collate_fn=collator, num_workers=0)
    test, ids, gold, predictions = evaluate(model, test_loader, device, amp, names)
    test_elapsed = time.perf_counter() - test_started
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as fp:
        for sid, expected, predicted in zip(ids, gold, predictions):
            fp.write(json.dumps({"id": sid, "gold": names[expected], "prediction": names[predicted]}, ensure_ascii=False) + "\n")
    (out / "predicted_result.txt").write_text("".join(f"{sid}\t{names[pred]}\n" for sid, pred in zip(ids, predictions)), encoding="utf-8")
    save("classification_report.json", classification_report(gold, predictions, labels=list(range(19)), target_names=names, output_dict=True, zero_division=0))
    timing = {"start_beijing": start_beijing, "end_beijing": now(),
              "training_and_dev_seconds": round(training_elapsed, 3),
              "final_test_seconds": round(test_elapsed, 3),
              "total_seconds": round(time.perf_counter() - started, 3)}
    save("timing.json", timing)
    result = {"representation": args.representation, "best_epoch": best_epoch,
              "best_dev_accuracy": best, "test": test, "test_evaluation_count": 1,
              "baseline_accuracy_threshold": 0.74 if args.representation == "entity_start" else None,
              "accuracy_above_threshold": (test["accuracy"] > 0.74) if args.representation == "entity_start" else None,
              "amp_skipped_optimizer_steps": skipped_steps, "timing": timing,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0}
    save("results.json", result)
    event(event="completed", **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=["entity_start", "cls"], default="entity_start")
    parser.add_argument("--model-dir", type=Path, default=HERE / "models" / "albert-base-v2")
    parser.add_argument("--train-data", type=Path, default=HERE / "data" / "TRAIN_FILE.TXT")
    parser.add_argument("--test-data", type=Path, default=HERE / "data" / "TEST_FILE_FULL.TXT")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=7e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accum_steps, args.eval_batch_size) <= 0:
        parser.error("epochs and batch sizes must be positive")
    run(args)


if __name__ == "__main__":
    main()
