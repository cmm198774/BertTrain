import os
import torch
from torch import nn
from Bert.Bert import BertModel


class BertForSentenceClassification(nn.Module):
    def __init__(self, config, pretrained_model_path):
        super().__init__()
        self.num_labels = config.num_labels
        if pretrained_model_path is not None and os.path.exists(pretrained_model_path):
            self.bert = BertModel.from_pretrained(config, pretrained_model_path)
        else:
            self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.output_probs_dropout)
        self.classifier = nn.Linear(in_features=config.d_model, out_features=self.num_labels)

    def forward(self, input_ids, padding_mask=None, position_ids=None, labels=None):
        pooled_output = self.bert(
            input_ids=input_ids, position_ids=position_ids,
            token_type_ids=None, padding_mask=padding_mask)[0]
        logits = self.classifier(pooled_output)
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits.contiguous().view(-1, logits.size(-1)), labels.contiguous().view(-1))
            return loss, logits
        else:
            return logits
