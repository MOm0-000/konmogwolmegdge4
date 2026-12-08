"""实验4.3：同时支持 ENTITY MARKERS + ENTITY START 与 ENTITY MARKERS + CLS。"""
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
        # variants so the four newly added (frozen) marker vectors match.
        width = backbone.config.hidden_size
        self.classification_layer = nn.Linear(2 * width, num_labels)
        if representation == "cls":
            with torch.random.fork_rng(devices=[]):
                self.classification_layer = nn.Linear(width, num_labels)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return cls(AlbertModel.from_pretrained(path, local_files_only=True,
                                               add_pooling_layer=False), **kwargs)

    def select_representation(self, hidden, entity_starts):
        if self.representation == "cls":
            return hidden[:, 0, :]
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
