import math
import os
import logging
import torch
from torch import nn
from copy import deepcopy

logger = logging.getLogger()


class SelfAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, Q, K, V, mask=None, padding_mask=None):
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        if padding_mask is not None:
            padding_mask = padding_mask.contiguous().view(
                padding_mask.size(0), 1, 1, padding_mask.size(1)
            ).expand(padding_mask.size(0), scores.size(1), scores.size(2), padding_mask.size(1))
            scores = scores.masked_fill(padding_mask == 0, float('-inf'))
        attn = self.softmax(scores)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)
        return out, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.heads = n_heads
        self.w_q = nn.Linear(in_features=d_model, out_features=d_model)
        self.w_k = nn.Linear(in_features=d_model, out_features=d_model)
        self.w_v = nn.Linear(in_features=d_model, out_features=d_model)
        self.fc = nn.Linear(in_features=d_model, out_features=d_model)
        self.attention = SelfAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, q, k, v, att_mask=None, padding_mask=None):
        batch_size = q.size(0)
        Q = self.w_q(q).contiguous().view(batch_size, -1, self.heads, self.d_k).transpose(1, 2)
        K = self.w_k(k).contiguous().view(batch_size, -1, self.heads, self.d_k).transpose(1, 2)
        V = self.w_v(v).contiguous().view(batch_size, -1, self.heads, self.d_k).transpose(1, 2)
        out, attn = self.attention(Q, K, V, att_mask, padding_mask)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.heads * self.d_k)
        out = self.fc(out)
        out = self.dropout(out)
        return self.norm(out + q), attn


def get_activation(activation_string):
    act = activation_string.lower()
    if act == 'linear':
        return None
    elif act == 'relu':
        return nn.ReLU()
    elif act == 'gelu':
        return nn.GELU()
    elif act == 'tanh':
        return nn.Tanh()
    else:
        raise ValueError(f"Activation Function {act} not reconized")


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, initializer_range=0.02):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)
        self._reset_parameters(initializer_range=initializer_range)

    def forward(self, x):
        return self.embedding(x)

    def _reset_parameters(self, initializer_range=0.02):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0, std=initializer_range)


class PositionalEmbedding(nn.Module):
    def __init__(self, embedding_dim, max_position_embedding=512, initializer_range=0.02):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=max_position_embedding, embedding_dim=embedding_dim)
        self._reset_parameters(initializer_range=initializer_range)

    def forward(self, x):
        return self.embedding(x)

    def _reset_parameters(self, initializer_range=0.02):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0, std=initializer_range)


class SegmentEmbedding(nn.Module):
    def __init__(self, embedding_dim=768, type_vocab_size=2, initializer_range=0.02):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=type_vocab_size, embedding_dim=embedding_dim)
        self._reset_parameters(initializer_range=initializer_range)

    def forward(self, x):
        return self.embedding(x)

    def _reset_parameters(self, initializer_range=0.02):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0, std=initializer_range)


class BertEmbedding(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.word_embeddings = TokenEmbedding(
            vocab_size=config.vocab_size, embedding_dim=config.d_model, initializer_range=config.initializer_range)
        self.position_embedding = PositionalEmbedding(
            embedding_dim=config.d_model, max_position_embedding=config.max_position_embedding,
            initializer_range=config.initializer_range)
        self.seg_embedding = SegmentEmbedding(
            embedding_dim=config.d_model, type_vocab_size=config.type_vocab_size,
            initializer_range=config.initializer_range)
        self.dropout = nn.Dropout(config.d_dropout)
        self.LayerNorm = nn.LayerNorm(config.d_model)
        self.register_buffer('position_ids', torch.arange(config.max_position_embedding).unsqueeze(0))

    def forward(self, input_ids=None, position_ids=None, token_type_ids=None):
        seq_len = input_ids.size(1)
        token_embedding = self.word_embeddings(input_ids)
        if position_ids is None:
            position_ids = self.position_ids[:, :seq_len]
        pos_embedding = self.position_embedding(position_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids, device=input_ids.device)
        segment_embedding = self.seg_embedding(token_type_ids)
        embeddings = token_embedding + pos_embedding + segment_embedding
        embeddings = self.LayerNorm(embeddings)
        return self.dropout(embeddings)


class BertAttention(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.multi_head_attention = MultiHeadAttention(
            d_model=config.d_model, n_heads=config.num_attention_heads, dropout=config.attention_probs_dropout)

    def forward(self, q, k, v, padding_mask=None):
        return self.multi_head_attention(q, k, v, att_mask=None, padding_mask=padding_mask)[0]


class BertIntermediate(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.dense_intermediate = nn.Linear(in_features=config.d_model, out_features=config.intermediate_size)
        self.intermediate_fn = get_activation(config.hidden_act)
        self.dense_output = nn.Linear(in_features=config.intermediate_size, out_features=config.d_model)
        self.Norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.output_probs_dropout)

    def forward(self, x):
        out = self.dense_intermediate(x)
        if self.intermediate_fn is not None:
            out = self.intermediate_fn(out)
        out = self.dense_output(out)
        out = self.dropout(out)
        return self.Norm(x + out)


class BertEncoderLayer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.bert_attention = BertAttention(config)
        self.bert_intermediate = BertIntermediate(config)

    def forward(self, x, padding_mask=None):
        out = self.bert_attention(x, x, x, padding_mask)
        out = self.bert_intermediate(out)
        return out


class BertEncoder(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config
        self.bert_layers = nn.ModuleList([BertEncoderLayer(self.config) for _ in range(self.config.num_hidden_layer)])

    def forward(self, x, padding_mask=None):
        all_encoder_layers = []
        output = x
        for layer_module in self.bert_layers:
            output = layer_module(output)
            all_encoder_layers.append(output)
        return all_encoder_layers


class BertPool(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.dense = nn.Linear(in_features=config.d_model, out_features=config.d_model)
        self.activation = nn.Tanh()
        self.config = config

    def forward(self, x):
        if 'pooler_type' not in self.config.__dict__:
            raise ValueError("Pooler Type 不存在")
        if self.config.pooler_type == 'first_token_transform':
            token_tensor = x[:, 0, :]
        elif self.config.pooler_type == 'all_token_average':
            token_tensor = torch.mean(x, dim=1)
        pooled_output = self.dense(token_tensor)
        return self.activation(pooled_output)


class BertModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.embedding_layer = BertEmbedding(config)
        self.encoder_layer = BertEncoder(config)
        self.pool_layer = BertPool(config)
        self.config = config

    def forward(self, input_ids=None, position_ids=None, token_type_ids=None, padding_mask=None):
        embedding_output = self.embedding_layer(
            input_ids=input_ids, position_ids=position_ids, token_type_ids=token_type_ids)
        all_encoder_outputs = self.encoder_layer(embedding_output, padding_mask=padding_mask)
        pooled_output = self.pool_layer(all_encoder_outputs[-1])
        return pooled_output, all_encoder_outputs

    @classmethod
    def from_pretrained(cls, config, pretrained_model_path):
        model = cls(config)
        if not os.path.exists(pretrained_model_path):
            raise ValueError(f"文件<{pretrained_model_path}>不存在，请先下载！")
        loaded_params = torch.load(pretrained_model_path, weights_only=True)
        state_dict = deepcopy(model.state_dict())
        loaded_params_names = list(loaded_params.keys())[:-8]
        state_dict_names = list(state_dict.keys())[1:]
        for i in range(len(loaded_params_names)):
            if state_dict[state_dict_names[i]].shape == loaded_params[loaded_params_names[i]].shape:
                state_dict[state_dict_names[i]] = loaded_params[loaded_params_names[i]]
                logger.debug(f"成功将参数{loaded_params_names[i]} 复制给{state_dict_names[i]}")
            else:
                raise TypeError(
                    f"赋值权重错误，期望赋值的size是{state_dict[state_dict_names[i]].shape},"
                    f"实际值是{loaded_params[loaded_params_names[i]].shape}")
        model.load_state_dict(state_dict)
        return model
