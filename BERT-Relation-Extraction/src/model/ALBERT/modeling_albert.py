"""实验4提交文件：ENTITY MARKERS + ENTITY START 基线。

课堂任务：保持输入中的四个实体标记不变，将表示改为CLS。
需要同时完成下方分类层与select_representation中的两处TODO。
"""
import torch
from torch import nn
from transformers import AlbertModel


class AlbertRelationClassifier(nn.Module):
    def __init__(self, backbone, num_labels=19, representation="entity_start"):
        super().__init__()
        if representation not in {"entity_start", "cls"}:
            raise ValueError(representation)
        self.albert = backbone
        self.representation = representation
        # Consume the same RNG stream before resize_token_embeddings in both
        # variants so their four newly added (frozen) marker vectors match.
        width = backbone.config.hidden_size
        self.classification_layer = nn.Linear(2 * width, num_labels)
        if representation == "cls":
            # TODO 1：使用CLS表示时，按表示的维度重新定义分类层。
            # 保留fork_rng，避免分类层初始化改变后续实体标记向量的随机数序列。
            with torch.random.fork_rng(devices=[]):
                raise NotImplementedError("请先完成CLS分类层输入维度修改（TODO 1）")

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return cls(AlbertModel.from_pretrained(path, local_files_only=True,
                                               add_pooling_layer=False), **kwargs)

    def select_representation(self, hidden, entity_starts):
        if self.representation == "cls":
            # TODO 2：从最后一层hidden中选出每个样本的CLS表示。
            raise NotImplementedError("请先完成CLS表示选择（TODO 2）")
        batch = torch.arange(hidden.shape[0], device=hidden.device)
        return torch.cat((hidden[batch, entity_starts[:, 0]],
                          hidden[batch, entity_starts[:, 1]]), dim=-1)

    def forward(self, input_ids, attention_mask, entity_starts):
        hidden = self.albert(input_ids=input_ids, attention_mask=attention_mask,
                             return_dict=True).last_hidden_state
        return self.classification_layer(self.select_representation(hidden, entity_starts))

    def freeze_like_course(self):
        # The original trainer permits names containing the shared-layer FFN
        # prefix, which also matches ffn_output. Its unused pooler is omitted.
        for name, parameter in self.named_parameters():
            parameter.requires_grad = ("classification_layer" in name or
                "albert_layer_groups.0.albert_layers.0.ffn" in name)
