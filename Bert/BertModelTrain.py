import os
import torch
from torch import nn
from Bert.Bert import BertModel, get_activation


class BertForNextSentencePrediction(nn.Module):
    def __init__(self, config, pretrained_model_path):
        super().__init__()
        if pretrained_model_path is not None and os.path.exists(pretrained_model_path):
            self.bert = BertModel.from_pretrained(config, pretrained_model_path)
        else:
            self.bert = BertModel(config)
        self.classifier = nn.Linear(in_features=config.d_model, out_features=2)

    def forward(self, input_ids, padding_mask=None, position_ids=None, next_sentence_labels=None):
        pooled_output = self.bert(
            input_ids=input_ids, position_ids=position_ids,
            token_type_ids=None, padding_mask=padding_mask)[0]
        seq_relationship_score = self.classifier(pooled_output)
        if next_sentence_labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(
                seq_relationship_score.contiguous().view(-1, seq_relationship_score.size(-1)),
                next_sentence_labels.contiguous().view(-1))
            return loss
        else:
            return seq_relationship_score


class BertForLMTransformHead(nn.Module):
    def __init__(self, config, bert_model_embedding_weights=None):
        super().__init__()
        self.dense = nn.Linear(config.d_model, config.d_model)
        self.transform_act_fn = get_activation(config.hidden_act)
        self.LayerNorm = nn.LayerNorm(config.d_model)
        self.decoder = nn.Linear(config.d_model, config.vocab_size)
        if bert_model_embedding_weights is not None:
            self.decoder.weight = bert_model_embedding_weights
        self.decoder.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        hidden_states = self.decoder(hidden_states)
        return hidden_states


class BertForMaskedLM(nn.Module):
    def __init__(self, config, pretrained_model_path):
        super().__init__()
        if pretrained_model_path is not None and os.path.exists(pretrained_model_path):
            self.bert = BertModel.from_pretrained(config, pretrained_model_path)
        else:
            self.bert = BertModel(config)
        weights = None
        if config.use_embedding_weight:
            weights = self.bert.embedding_layer.word_embeddings.embedding.weight
        self.classifier = BertForLMTransformHead(config, weights)
        self.config = config

    def forward(self, input_ids, padding_mask=None, position_ids=None, masked_lm_labels=None):
        all_encoder_outputs = self.bert(
            input_ids=input_ids, position_ids=position_ids,
            token_type_ids=None, padding_mask=padding_mask)[1]
        sequence_output = all_encoder_outputs[-1]
        prediction_output = self.classifier(sequence_output)
        if masked_lm_labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            masked_lm_loss = loss_fn(
                prediction_output.contiguous().view(-1, prediction_output.size(-1)),
                masked_lm_labels.contiguous().view(-1))
            return masked_lm_loss
        else:
            return prediction_output


class BertForPretrainingModel(nn.Module):
    def __init__(self, config, pretrained_model_path):
        super().__init__()
        if pretrained_model_path is not None and os.path.exists(pretrained_model_path):
            self.bert = BertModel.from_pretrained(config, pretrained_model_path)
        else:
            self.bert = BertModel(config)
        weights = None
        if config.use_embedding_weight:
            weights = self.bert.embedding_layer.word_embeddings.embedding.weight

        self.mlm_prediction = BertForLMTransformHead(config, weights)
        self.nsp_prediction = nn.Linear(in_features=config.d_model, out_features=2)
        self.config = config

    def forward(self, input_ids, padding_mask=None, token_type_ids=None, position_ids=None,
                next_sentence_labels=None, masked_lm_labels=None):
        pooled_output, all_encoder_outputs = self.bert(
            input_ids=input_ids, position_ids=position_ids,
            token_type_ids=token_type_ids, padding_mask=padding_mask)
        sequence_output = all_encoder_outputs[-1]
        mlm_prediction = self.mlm_prediction(sequence_output)
        nsp_prediction_logits = self.nsp_prediction(pooled_output)
        if masked_lm_labels is not None and next_sentence_labels is not None:
            loss_fct_mlm = nn.CrossEntropyLoss(ignore_index=0)
            loss_fct_nsp = nn.CrossEntropyLoss()
            mlm_loss = loss_fct_mlm(
                mlm_prediction.contiguous().view(-1, mlm_prediction.size(-1)),
                masked_lm_labels.contiguous().view(-1))
            nsp_loss = loss_fct_nsp(
                nsp_prediction_logits.contiguous().view(-1, nsp_prediction_logits.size(-1)),
                next_sentence_labels.contiguous().view(-1))
            total_loss = mlm_loss + nsp_loss
            return total_loss, mlm_loss, nsp_loss, mlm_prediction, nsp_prediction_logits
        else:
            return mlm_prediction, nsp_prediction_logits
