"""Compact, on-disk token cache. Uses the pinned OpenNRE encoder's own tokenizer."""
from pathlib import Path
import hashlib, json, os
import numpy as np
import torch


class BagSplit:
    def __init__(self, path, rel2id, encoder, cache):
        self.bags = {}
        self.facts = set()
        self.relations = []
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        cache.mkdir(exist_ok=True, parents=True)
        with path.open(encoding="utf-8") as stream:
            sample = json.loads(next(stream))
        feature_count = len(encoder.tokenize(sample))
        sequence_length = encoder.max_length
        file = cache / (path.stem + "_" + digest + f"_{type(encoder).__name__}_{sequence_length}_v2.bin")
        temp = file.with_suffix(".part")
        build = not file.is_file()
        print(f"Preparing {path.name}: {'building token cache' if build else 'reusing token cache'}", flush=True)
        sink = temp.open("wb") if build else None
        try:
            with path.open(encoding="utf-8") as stream:
                for index, line in enumerate(stream):
                    item = json.loads(line)
                    h, t = item["h"]["id"], item["t"]["id"]
                    relation = item["relation"]
                    key = (h, t, relation) if path.stem.endswith("_train") else (h, t)
                    if key not in self.bags:
                        self.bags[key] = []
                        self.relations.append(rel2id[relation])
                    self.bags[key].append(index)
                    for truth in item.get("anno_relation_list", [relation]):
                        if truth != "NA":
                            self.facts.add((h, t, truth))
                    if build:
                        tokens = np.stack(
                            [x.numpy()[0] for x in encoder.tokenize(item)]
                        ).astype("<i4")
                        sink.write(tokens.tobytes())
                        if (index + 1) % 100000 == 0:
                            print(f"  cached {index + 1} sentences", flush=True)
            self.count = index + 1
        finally:
            if sink is not None:
                sink.close()
        if build:
            temp.replace(file)
        self.features = np.memmap(
            file, dtype="<i4", mode="r", shape=(self.count, feature_count, sequence_length)
        )
        self.names = list(self.bags)
        self.rows = list(self.bags.values())
        self.bags = None

    def batch(self, indices, device):
        rows = [self.rows[i] for i in indices]
        sizes = [len(row) for row in rows]
        features = torch.from_numpy(self.features[np.concatenate(rows)]).to(
            device, dtype=torch.long
        )
        targets = torch.tensor([self.relations[i] for i in indices], device=device)
        return targets, torch.tensor(sizes, device=device), features.unbind(1)


def aggregate(model, aggr, reps, sizes, labels):
    # Segment operations give the same variable-size bag means/attention as OpenNRE.
    bag = torch.repeat_interleave(
        torch.arange(len(sizes), device=sizes.device), sizes, output_size=len(reps)
    )
    if aggr == "avg":
        mean = (
            torch.zeros(
                (len(sizes), reps.shape[1]), device=reps.device, dtype=reps.dtype
            ).index_add_(0, bag, reps)
            / sizes[:, None]
        )
        logits = model.fc(model.drop(mean))
        return logits if labels is not None else logits.softmax(-1)
    if labels is not None:
        scores = (reps * model.fc.weight[labels[bag]] * model.diag).sum(-1)
        maxima = torch.full(
            (len(sizes),), -float("inf"), device=reps.device
        ).scatter_reduce_(0, bag, scores.detach(), reduce="amax")
        weights = (scores - maxima[bag]).exp()
        den = torch.zeros_like(maxima).index_add_(0, bag, weights)
        pooled = reps.new_zeros(len(sizes), reps.size(-1)).index_add_(
            0, bag, reps * (weights / den[bag])[:, None]
        )
        return model.fc(model.drop(pooled))
    # Test queries are every relation, independent of gold labels.
    matrix = (reps * model.diag) @ model.fc.weight.T
    by_bag = zip(reps.split(sizes.tolist()), matrix.split(sizes.tolist()))
    pooled = torch.stack([score.T.softmax(-1) @ vectors for vectors, score in by_bag])
    return model.fc(pooled).softmax(-1).diagonal(dim1=1, dim2=2)
