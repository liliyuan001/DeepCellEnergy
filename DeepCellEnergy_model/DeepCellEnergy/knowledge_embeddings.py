from typing import Optional

import torch
import torch.nn as nn

from collections import OrderedDict


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)

class ContinuousValueEncoder(nn.Module):
    """
    Encode real number values to a vector using neural nets projection.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_value: int = 255):
        super().__init__()
        self.max_value = max_value
        self.linear1 = nn.Linear(1, d_model)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len]
        """

        x = x.unsqueeze(-1)
        x = x.float().cuda()
        x = torch.clamp(x, max=self.max_value)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        x = self.norm(x)
        x = self.dropout(x)
        return x


class PriorEmbedding(nn.Module):
    def __init__(self, d_in, d_model):
        super().__init__()
        self.linear1 = nn.Linear(d_in, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        return x


class KnowledgeBertEmbeddings(nn.Module):
    def __init__(self, config, knowledges):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.use_values = config.to_dict().get('use_values', False)
        self.use_energy = config.to_dict().get('use_energy', False)
        self.value_dim = 1

        num_hidden = 0
        

        if self.use_energy:
            if knowledges.get('energy_knowledge', None) is not None:
                self.register_buffer('energy_knowledge', knowledges['energy_knowledge'])
                self.energy_embeddings = PriorEmbedding(knowledges['energy_knowledge'].size(1), config.hidden_size)
                num_hidden += 1
            else:
                raise ValueError("Energy knowledge base not found in knowledges dict!")
        concat_in_dim = config.hidden_size * (1 + num_hidden)
        if self.use_values:
            concat_in_dim += self.value_dim
        
        self.concat_embeddings = nn.Sequential(OrderedDict([
            ("cat_fc", nn.Linear(concat_in_dim, config.hidden_size)),
            ("cat_ln", nn.LayerNorm(config.hidden_size)),
            ("cat_gelu", QuickGELU()),
            ("cat_proj", nn.Linear(config.hidden_size, config.hidden_size))
        ]))
                

        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))
        self.register_buffer(
            "token_type_ids", torch.zeros(self.position_ids.size(), dtype=torch.long), persistent=False
        )

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        values: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values_length: int = 0,
        emb_warmup_alpha: float = 1.,
        **kwargs
    ) -> torch.Tensor:
        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)

        if self.use_values and values is not None:
            values_feat = values.unsqueeze(-1).float()
            inputs_embeds = torch.cat([inputs_embeds, values_feat], dim=2)

        if self.use_energy:
            energy_inputs = self.energy_knowledge[input_ids]
            energy_embeds = self.energy_embeddings(energy_inputs)
            inputs_embeds = torch.cat((inputs_embeds, emb_warmup_alpha * energy_embeds), dim=2)
        
        inputs_embeds = self.concat_embeddings(inputs_embeds)
        
        if token_type_ids is None:
            token_type_ids = self.token_type_ids[:, :seq_length].expand(input_shape[0], seq_length)
        
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = inputs_embeds + token_type_embeddings
        
        if position_ids is None:
            position_ids = self.position_ids[:, past_key_values_length : seq_length + past_key_values_length]
        
        embeddings += self.position_embeddings(position_ids)
        
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings
