"""SemEval-2010 Task 8: nine-relation macro F1, direction-aware, excluding Other."""
import numpy as np
import torch


def semeval_scores(predict_label, true_label, class_num=10):
    predicted = np.asarray(predict_label).reshape(-1)
    gold = np.asarray(true_label).reshape(-1)
    if predicted.shape != gold.shape or not len(gold):
        raise ValueError('Prediction and gold arrays must be nonempty and equally long.')
    if ((predicted < 0) | (predicted > 18) | (gold < 0) | (gold > 18)).any():
        raise ValueError('Expected the supplied 19-class relation2id mapping.')
    pred_family, gold_family = (predicted + 1) // 2, (gold + 1) // 2
    scores = []
    for family in range(1, class_num):
        correct = int(((predicted == gold) & (gold_family == family)).sum())
        guessed = int((pred_family == family).sum())
        actual = int((gold_family == family).sum())
        precision = correct / guessed if guessed else 0.0
        recall = correct / actual if actual else 0.0
        f1 = 2 * correct / (guessed + actual) if guessed + actual else 0.0
        scores.append({'family': family, 'correct': correct, 'predicted': guessed,
                       'gold': actual, 'precision': precision, 'recall': recall, 'f1': f1})
    return {'macro_f1': float(np.mean([r['f1'] for r in scores])),
            'accuracy': float((predicted == gold).mean()), 'relations': scores}


def semeval_scorer(predict_label, true_label, class_num=10):
    return semeval_scores(predict_label, true_label, class_num)['macro_f1']


class Eval:
    def __init__(self, config):
        self.device = config.device

    def evaluate(self, model, criterion, data_loader):
        predicted, gold, total_loss = [], [], 0.0
        model.eval()
        with torch.no_grad():
            for data, labels in data_loader:
                data, labels = data.to(device=self.device), labels.to(device=self.device)
                logits = model(data)
                total_loss += criterion(logits, labels).item() * len(labels)
                predicted.extend(logits.argmax(1).cpu().tolist())
                gold.extend(labels.cpu().tolist())
        self.gold = np.asarray(gold, dtype=np.int64)
        predicted = np.asarray(predicted, dtype=np.int64)
        return semeval_scorer(predicted, self.gold), total_loss / len(gold), predicted
