import os
import pickle
import torch
import numpy as np
from pathlib import Path


path1 = Path(__file__).resolve()
PRIOR_EMBEDDING_PATH = path1.parents[1] / 'prior_knowledge'
TOKEN_DICTIONARY_PATH = PRIOR_EMBEDDING_PATH / 'Dictionary/dict_pickle/gene_token_dict.pickle'
ID_TO_SYMBOL_PATH = PRIOR_EMBEDDING_PATH / 'Dictionary/dict_pickle/symbol_to_ensemble_dict_reverse.pickle'

ENERGY_PATH = PRIOR_EMBEDDING_PATH / 'Energy_knowledge/metabolic_energy_knowledge_768_complete.pickle'



def load_prior_embedding(
    token_dictionary_or_path=TOKEN_DICTIONARY_PATH,
    id2symbol_path=ID_TO_SYMBOL_PATH,
    energy_path=ENERGY_PATH
):
    if isinstance(token_dictionary_or_path, (str, Path)):
        with open(token_dictionary_or_path, 'rb') as fp:
            token_dictionary = pickle.load(fp)
    else:
        token_dictionary = token_dictionary_or_path

    with open(id2symbol_path, 'rb') as fp:
        id2symbol = pickle.load(fp)

    with open(energy_path, 'rb') as fp:
        energy_embeds = pickle.load(fp)

    def build_tensor(state_embeds):
        if not state_embeds:
            raise ValueError("Energy metabolism knowledge is empty, please check the contents of the pickle file.")
            
        sample_val = next(iter(state_embeds.values()))
        dim = sample_val.shape[0]
        
        token2vec = {}
        for k, v in token_dictionary.items():
            if k not in ['<pad>', '<mask>', '<cls>', '<eos>']:
                if 'ENSG' in k:
                    symbol = id2symbol.get(k, None)
                    if symbol and symbol in state_embeds:
                        token2vec[v] = state_embeds[symbol]
                    else:
                        token2vec[v] = np.zeros(dim)
                else:
                    raise ValueError(f"Invalid token: {k}, expected 'ENSG' in the token.")
            else:
                token2vec[v] = np.zeros(dim)
                
        return torch.as_tensor(np.stack([token2vec[k] for k in sorted(token2vec.keys())]), dtype=torch.float32)

    return build_tensor(energy_embeds)

if __name__ == '__main__':
    energy = load_prior_embedding()
    print(f"Energy metabolism knowledge: {energy.shape}")
