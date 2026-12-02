
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from transformers.utils import ModelOutput


@dataclass
class MaskedLMOutputBoth(ModelOutput):
    """
   Output structure for DeepCellEnergy masked pretraining.

    Args:
        loss (`torch.Tensor`, *optional*):
            Scalar total loss used for model optimization, computed as
            `0.2 * id_loss + 0.8 * value_loss + aux_loss_weight * aux_loss`.
            The auxiliary loss weight is specified by `config.aux_loss_weight`
            and defaults to 1000.0.

        id_loss (`torch.Tensor`, *optional*):
            Scalar cross-entropy loss for predicting the original gene tokens
            at positions selected for masked prediction (`labels != -100`),
            before applying its coefficient in the total loss.

        value_loss (`torch.Tensor`, *optional*):
            Scalar mean squared error loss for predicting the original
            normalized expression values at the same selected positions,
            before applying its coefficient in the total loss.

        aux_loss (`torch.Tensor`, *optional*):
            Scalar KL divergence loss between pathway feature distributions
            derived from the model's input representations and the reference
            EMPK vectors. This loss is computed at selected gene positions
            with nonzero EMPK vectors, before applying `aux_loss_weight`.
    """

    loss: Optional[torch.FloatTensor] = None
    value_loss: Optional[torch.FloatTensor] = None
    id_loss: Optional[torch.FloatTensor] = None
    aux_loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None

