import torch
from typing import List, Union, Dict, Any, Tuple, Optional
from transformers import DataCollatorForLanguageModeling
from collections.abc import Mapping

class DataCollatorForLanguageModelingModified(DataCollatorForLanguageModeling):    
    def torch_call(self, examples: List[Union[List[int], Any, Dict[str, Any]]]) -> Dict[str, Any]:

        if isinstance(examples[0], Mapping):
            batch = self.tokenizer.pad(examples, return_tensors="pt")
        else:
            raise ValueError("Examples should be a list of dicts containing input_ids and values.")


        if self.mlm:
            special_tokens_mask = batch.pop("special_tokens_mask", None)
            
            batch["input_ids"], batch["values"], batch["labels"], batch["labels_values"] = self.torch_mask_tokens(
                batch["input_ids"], batch["values"], special_tokens_mask=special_tokens_mask
            )
        else:
            labels = batch["input_ids"].clone()
            if self.tokenizer.pad_token_id is not None:
                labels[labels == self.tokenizer.pad_token_id] = -100
            batch["labels"] = labels
            
        return batch

    def torch_mask_tokens(self, inputs: Any, values: Any, special_tokens_mask: Optional[Any] = None) -> Tuple[Any, Any, Any, Any]:
        labels = inputs.clone()       
        labels_values = values.clone() 


        probability_matrix = torch.full(labels.shape, self.mlm_probability)
        
        if special_tokens_mask is None:
            special_tokens_mask = [
                self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in labels.tolist()
            ]
            special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
        else:
            special_tokens_mask = special_tokens_mask.bool()

        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        
        if self.tokenizer.pad_token_id is not None:
            probability_matrix.masked_fill_(labels == self.tokenizer.pad_token_id, value=0.0)
            
        masked_indices = torch.bernoulli(probability_matrix).bool()
        
        labels[~masked_indices] = -100 
        
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        inputs[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
        values[indices_replaced] = -1 

        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        inputs[indices_random] = random_words[indices_random]
        values[indices_random] = -1 

        return inputs, values, labels, labels_values