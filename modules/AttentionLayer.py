import math
import os

import torch
from torch import nn

class Attention(nn.Module):
    def __init__(self, hidden_dim, num_heads, is_cross_attention=False, dropout=0.,
                position_embedding_type=None, max_position_embeddings=512):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"The hidden size ({hidden_dim}) is not a multiple of the number of attention "
                f"heads ({num_heads})"
            )

        self.num_heads = num_heads
        self.head_dim = int(hidden_dim / num_heads)
        self.hidden_dim = hidden_dim

        self.query = nn.Linear(hidden_dim, self.hidden_dim)
        self.key = nn.Linear(hidden_dim, self.hidden_dim)
        self.value = nn.Linear(hidden_dim, self.hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.position_embedding_type = position_embedding_type
        self.is_cross_attention = is_cross_attention

        if self.position_embedding_type == "relative_key" or self.position_embedding_type == "relative_key_query":
            self.max_position_embeddings = max_position_embeddings
            self.distance_embedding = nn.Embedding(2 * max_position_embeddings - 1, self.head_dim)


    def transpose(self, x):
        return x.view(x.size()[:-1] + (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask = None,
        other_hidden_states = None, other_attention_mask = None,
        return_attentions = False):

        mixed_query_layer = self.query(hidden_states)

        if self.is_cross_attention:
            if other_hidden_states is None:
                raise ValueError("other_hidden_states can't be None, because this is a cross_attention")
            key_layer = self.transpose(self.key(other_hidden_states))
            value_layer = self.transpose(self.value(other_hidden_states))
            attention_mask = other_attention_mask
        else:
            key_layer = self.transpose(self.key(hidden_states))
            value_layer = self.transpose(self.value(hidden_states))

        query_layer = self.transpose(mixed_query_layer)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        if self.position_embedding_type == "relative_key" or self.position_embedding_type == "relative_key_query":
            query_length, key_length = query_layer.shape[2], key_layer.shape[2]

            position_ids_l = torch.arange(query_length, dtype=torch.long, device=hidden_states.device).view(-1, 1)
            position_ids_r = torch.arange(key_length, dtype=torch.long, device=hidden_states.device).view(1, -1)
            distance = position_ids_l - position_ids_r

            positional_embedding = self.distance_embedding(distance + self.max_position_embeddings - 1)
            positional_embedding = positional_embedding.to(dtype=query_layer.dtype)  # fp16 compatibility

            if self.position_embedding_type == "relative_key":
                relative_position_scores = torch.einsum("bhld,lrd->bhlr", query_layer, positional_embedding)
                attention_scores = attention_scores + relative_position_scores
            elif self.position_embedding_type == "relative_key_query":
                relative_position_scores_query = torch.einsum("bhld,lrd->bhlr", query_layer, positional_embedding)
                relative_position_scores_key = torch.einsum("bhrd,lrd->bhlr", key_layer, positional_embedding)
                attention_scores = attention_scores + relative_position_scores_query + relative_position_scores_key

        attention_scores = attention_scores / math.sqrt(self.head_dim)
        if attention_mask is not None:

            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
            attention_scores = attention_scores + (attention_mask - 1) * 10000.0

        # Normalize the attention scores to probabilities.
        attention_probs = nn.functional.softmax(attention_scores, dim=-1)

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        attention_probs = self.dropout(attention_probs)

        self.attention_probs = attention_probs

        outputs = torch.matmul(attention_probs, value_layer)

        outputs = outputs.permute(0, 2, 1, 3).contiguous()
        shape = outputs.size()[:-2] + (self.hidden_dim,)
        outputs = outputs.view(shape)

        if return_attentions:
            outputs = (outputs, self.get_attention_probs())
        else:
            outputs = (outputs,)

        return outputs

    def get_attention_probs(self):
        return self.attention_probs


class AttentionOutput(nn.Module):
    def __init__(self, hidden_dim, layernorm_eps, dropout=0.):
        super().__init__()
        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.LN = nn.LayerNorm(hidden_dim, eps=layernorm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, input_tensor):

        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        # LN(res)
        hidden_states = self.LN(hidden_states + input_tensor)
        return hidden_states


class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads, is_cross_attention=False, attdropout=0., mlpdropout=0.,
                layernorm_eps=1e-12, position_embedding_type=None):
        super().__init__()
        self.attention = Attention(hidden_dim, num_heads, is_cross_attention=is_cross_attention, dropout=attdropout,
                            position_embedding_type=position_embedding_type)
        self.output = AttentionOutput(hidden_dim, layernorm_eps, dropout=mlpdropout)
        self.pruned_heads = set()

    def prune_heads(self, heads):
        if len(heads) == 0:
            return
        heads, index = find_pruneable_heads_and_indices(
            heads, self.self.num_heads, self.self.head_dim, self.pruned_heads
        )

        # Prune linear layers
        self.self.query = prune_linear_layer(self.self.query, index)
        self.self.key = prune_linear_layer(self.self.key, index)
        self.self.value = prune_linear_layer(self.self.value, index)
        self.output.dense = prune_linear_layer(self.output.dense, index, dim=1)

        # Update hyper params and store pruned heads
        self.self.num_heads = self.self.num_heads - len(heads)
        self.self.hidden_dim = self.self.head_dim * self.self.num_heads
        self.pruned_heads = self.pruned_heads.union(heads)

    def get_attention_probs(self):
        return self.attention.get_attention_probs()

    def forward(self, hidden_states, attention_mask, other_hidden_states = None,
                other_attention_mask = None, return_attentions = False):
        self_outputs = self.attention(
            hidden_states,
            attention_mask,
            other_hidden_states,
            other_attention_mask,
            return_attentions,
        )
        attention_output = self.output(self_outputs[0], hidden_states)
        return attention_output


if  __name__ == '__main__':
    torch.manual_seed(0)
    cross_att = AttentionLayer(24, 8, is_cross_attention=True)
    self_att = AttentionLayer(24, 8, is_cross_attention=False)
    tensor1 = torch.randn(2, 3, 24)
    tensor2 = torch.randn(2, 5, 24)
    mask = torch.tensor([[1,1,0], [1,1,0]])
    print(self_att(tensor1, mask))
    # print(cros_att(tensor1, None, tensor2, None))
