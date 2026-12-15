"""Train the course CNN; select epochs on held-out training data, then test once."""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from config import Config
from utils import WordEmbeddingLoader, RelationLoader, SemEvalDataLoader
from model_no_pf import CNN
from evaluate import Eval, semeval_scores


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, count = 0.0, 0
    for data, labels in loader:
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(data), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite CNN loss.')
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        count += len(labels)
    return total_loss / count


def train(model, criterion, loader, config, fresh_vectors, class_num):
    train_loader, dev_loader = loader.get_train(), loader.get_dev()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.L2_decay)
    evaluator = Eval(config)
    best_f1, best_epoch = -1.0, 0
    log_path = Path(config.model_dir) / 'training_log.jsonl'
    with log_path.open('w', encoding='utf-8') as log:
        for epoch in range(1, config.epoch + 1):
            started = time.perf_counter()
            train_loss = train_epoch(model, train_loader, optimizer, criterion, config.device)
            f1, dev_loss, _ = evaluator.evaluate(model, criterion, dev_loader)
            row = {'phase': 'selection', 'epoch': epoch, 'train_loss': train_loss,
                   'dev_loss': dev_loss, 'dev_macro_f1': f1,
                   'seconds': time.perf_counter() - started}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + '\n')
            log.flush()
            if round(f1, 4) > best_f1:
                best_f1, best_epoch = round(f1, 4), epoch
                torch.save(model.state_dict(), Path(config.model_dir) / 'best_dev_model.pkl')
        if config.refit_full:
            # Choose the epoch count above, never by looking at the test set.
            reset_seed(config.seed)
            model = CNN(fresh_vectors.clone(), class_num, config).to(config.device)
            full_loader = loader.get_full_train()
            optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.L2_decay)
            for epoch in range(1, best_epoch + 1):
                started = time.perf_counter()
                loss = train_epoch(model, full_loader, optimizer, criterion, config.device)
                row = {'phase': 'full_refit', 'epoch': epoch, 'train_loss': loss,
                       'seconds': time.perf_counter() - started}
                print(json.dumps(row), flush=True)
                log.write(json.dumps(row) + '\n')
                log.flush()
        else:
            model.load_state_dict(torch.load(Path(config.model_dir) / 'best_dev_model.pkl',
                                             map_location=config.device, weights_only=True))
    torch.save(model.state_dict(), Path(config.model_dir) / 'model.pkl')
    summary = {'selected_epoch': best_epoch, 'best_dev_macro_f1': best_f1,
               'selection_train_records': len(train_loader.dataset),
               'dev_records': len(dev_loader.dataset), 'refit_full': bool(config.refit_full),
               'final_training_records': len(full_loader.dataset) if config.refit_full else len(train_loader.dataset),
               'selection_rule': 'Earliest epoch with best dev macro F1; test never used for selection.'}
    save_json(Path(config.model_dir) / 'training_summary.json', summary)
    return model


def test(model, criterion, loader, config, id2rel):
    test_loader = loader.get_test()
    evaluator = Eval(config)
    _, loss, predicted = evaluator.evaluate(model, criterion, test_loader)
    metrics = semeval_scores(predicted, evaluator.gold)
    metrics.update(test_loss=loss, test_records=len(predicted),
                   metric='SemEval nine-relation direction-aware macro F1, excluding Other')
    output = Path(config.model_dir)
    save_json(output / 'test_metrics.json', metrics)
    rows = test_loader.dataset.records
    for name, labels in [('predicted_result.txt', predicted), ('gold_result.txt', evaluator.gold)]:
        (output / name).write_text(''.join(f"{row['id']}\t{id2rel[int(label)]}\n"
                                          for row, label in zip(rows, labels)), encoding='utf-8')
    print(f"test macro F1: {metrics['macro_f1']:.4f}; accuracy: {metrics['accuracy']:.4f}", flush=True)
    return metrics


def main():
    started = time.perf_counter()
    config = Config()
    config.print_config()
    word2id, vectors = WordEmbeddingLoader(config).load_embedding()
    fresh_vectors = vectors.clone()
    rel2id, id2rel, class_num = RelationLoader(config).get_relation()
    loader = SemEvalDataLoader(rel2id, word2id, config)
    model = CNN(vectors, class_num, config).to(config.device)
    criterion = nn.CrossEntropyLoss()
    if config.mode == 1:
        model = train(model, criterion, loader, config, fresh_vectors, class_num)
    else:
        model.load_state_dict(torch.load(Path(config.model_dir) / 'model.pkl',
                                        map_location=config.device, weights_only=True))
    test(model, criterion, loader, config, id2rel)
    elapsed = time.perf_counter() - started
    timing_name = 'timings.json' if config.mode == 1 else 'test_timings.json'
    save_json(Path(config.model_dir) / timing_name, {'run_seconds': elapsed})
    print(f'Run completed in {elapsed:.2f} seconds. Output: {config.model_dir}', flush=True)


if __name__ == '__main__':
    main()
