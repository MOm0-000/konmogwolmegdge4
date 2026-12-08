"""Run upstream OpenNRE CNN+ATT/AVG on full NYT10m, with auditable timing."""
import argparse
import datetime as dt
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import opennre


def convert(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=convert),
        encoding="utf-8",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aggr", choices=["att", "avg"], required=True)
    p.add_argument("--encoder", choices=["cnn", "pcnn"], default="cnn")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=160)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    a = p.parse_args()
    if min(a.epochs, a.batch_size) < 1 or a.lr <= 0:
        p.error("epochs, batch-size and lr must be positive")
    out = (a.output_dir or ROOT / "runs" / (a.encoder + "_" + a.aggr)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "best.pt").exists():
        raise FileExistsError("Use a fresh output directory")
    torch.set_num_threads(4)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    start = time.perf_counter()
    stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()
    data = ROOT / "resources" / "nyt10m"
    glove = ROOT / "resources" / "opennre_glove"
    rel2id = json.loads((data / "nyt10m_rel2id.json").read_text())
    word2id = json.loads((glove / "glove.6B.50d_word2id.json").read_text())
    word2vec = np.load(glove / "glove.6B.50d_mat.npy")
    encoder_class = opennre.encoder.CNNEncoder if a.encoder == "cnn" else opennre.encoder.PCNNEncoder
    encoder = encoder_class(
        token2id=word2id,
        max_length=128,
        word_size=50,
        position_size=5,
        hidden_size=230,
        blank_padding=True,
        kernel_size=3,
        padding_size=1,
        word2vec=word2vec,
        dropout=0.5,
    )
    cls = opennre.model.BagAttention if a.aggr == "att" else opennre.model.BagAverage
    model = cls(encoder, len(rel2id), rel2id)
    from bag_batches import BagSplit, aggregate
    from sklearn.metrics import auc

    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; check the environment or use --device cpu")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    torch.backends.cudnn.allow_tf32 = True
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=a.lr, weight_decay=1e-5)
    splits = {
        key: BagSplit(data / f"nyt10m_{key}.txt", rel2id, encoder, a.cache_dir)
        for key in ("train", "val", "test")
    }
    config = dict(
        seed=a.seed,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        encoder=a.encoder,
        device=str(device),
        aggr=a.aggr,
        max_length=128,
        full_bags=True,
        weight_decay=1e-5,
        hidden_size=230,
        started_at=stamp,
        data={
            key: dict(sentences=split.count, bags=len(split.names))
            for key, split in splits.items()
        },
    )
    print(json.dumps(config), flush=True)
    save(out / "run_config.json", config)
    positive_ids = [i for r, i in rel2id.items() if r != "NA"]
    id_to_relation = {idx: name for name, idx in rel2id.items()}
    relations = [id_to_relation[idx] for idx in positive_ids]

    def evaluate(split):
        model.eval()
        truth = []
        scores = []
        with torch.no_grad():
            for left in range(0, len(split.names), a.batch_size):
                idx = range(left, min(left + a.batch_size, len(split.names)))
                _, sizes, features = split.batch(idx, device)
                reps = torch.cat(
                    [
                        encoder(*piece)
                        for piece in zip(*(v.split(256) for v in features))
                    ]
                )
                scores.extend(
                    aggregate(model, a.aggr, reps, sizes, None)[:, positive_ids]
                    .cpu()
                    .numpy()
                )
                truth.extend(
                    [
                        [
                            (*split.names[i][:2], relation) in split.facts
                            for relation in relations
                        ]
                        for i in idx
                    ]
                )
        truth = np.asarray(truth)
        scores = np.asarray(scores)
        flat = truth.ravel()[np.argsort(-scores.ravel(), kind="stable")]
        tp = flat.cumsum()
        precision = tp / np.arange(1, 1 + len(tp))
        recall = tp / flat.sum()
        predicted = scores >= 0.5
        metrics = dict(
            auc=float(auc(recall, precision)),
            micro_f1=float(
                2 * (truth & predicted).sum() / (truth.sum() + predicted.sum())
            ),
            max_micro_f1=float(
                np.max(2 * precision * recall / (precision + recall + 1e-20))
            ),
            positive_facts=int(truth.sum()),
            entity_pairs=len(truth),
        )
        return metrics, precision, recall, scores, truth

    best = -1
    for epoch in range(1, a.epochs + 1):
        t = time.perf_counter()
        model.train()
        train = splits["train"]
        order = np.random.default_rng(a.seed + epoch).permutation(len(train.names))
        total_loss = 0
        for step, left in enumerate(range(0, len(order), a.batch_size), 1):
            indices = order[left : left + a.batch_size]
            label, sizes, features = train.batch(indices, device)
            # Cap transient activation storage for exceptionally large natural bags.
            # Checkpoint convolution segments in these batches and recompute on backward.
            if len(features[0]) > 650:
                from torch.utils.checkpoint import checkpoint

                reps = torch.cat(
                    [
                        checkpoint(encoder, *piece, use_reentrant=False)
                        for piece in zip(*(v.split(192) for v in features))
                    ]
                )
            else:
                reps = encoder(*features)
            logits = aggregate(model, a.aggr, reps, sizes, label)
            loss = torch.nn.functional.cross_entropy(logits, label)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
            if step == 1 or step % 100 == 0:
                print(
                    json.dumps(
                        dict(
                            epoch=epoch,
                            step=step,
                            bags=len(order),
                            loss=loss.item(),
                            seconds=time.perf_counter() - t,
                        )
                    ),
                    flush=True,
                )
        training = time.perf_counter() - t
        t = time.perf_counter()
        metrics, *_ = evaluate(splits["val"])
        row = dict(
            epoch=epoch,
            mean_train_loss=total_loss / len(order),
            training_seconds=training,
            val_seconds=time.perf_counter() - t,
            val=metrics,
        )
        save(out / f"epoch_{epoch}.json", row)
        print(json.dumps(row), flush=True)
        if metrics["auc"] > best:
            best = metrics["auc"]
            torch.save(
                dict(state_dict=model.state_dict(), epoch=epoch, val=metrics),
                out / "best.pt",
            )
    saved = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"])
    t = time.perf_counter()
    metrics, precision, recall, scores, truth = evaluate(splits["test"])
    np.savez_compressed(
        out / "test_pr_curve.npz",
        precision=precision,
        recall=recall,
        scores=scores,
        truth=truth,
        relation_ids=positive_ids,
    )
    summary = dict(
        status="completed",
        best_epoch=saved["epoch"],
        best_validation=saved["val"],
        test=metrics,
        test_seconds=time.perf_counter() - t,
        total_seconds=time.perf_counter() - start,
        started_at=stamp,
        finished_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        metric_notes="PR-AUC trapezoid on recalled facts, micro_f1 at fixed 0.5, max_micro_f1 on test curve for descriptive comparison.",
    )
    save(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
