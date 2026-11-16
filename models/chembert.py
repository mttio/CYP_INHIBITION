import numpy as np
import torch
from torch import nn
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from models.readouts import build_readout

from transformers import AutoTokenizer, AutoModel
import transformers

class Smiles(Dataset):
    def __init__(self, X: list[str], y):
        self.X, self.y = X, torch.tensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return {'smiles': self.X[i], 'y': self.y[i]}


class ChemBertModel(nn.Module):

    def __init__(self, cfg, readout: str, n_targets: int, data_dir: str, device: str):
        super().__init__()
        model_name = "DeepChem/ChemBERTa-77M-MTR"
        self.cfg = cfg
        self.tokenizer: transformers.models.roberta.tokenization_roberta.RobertaTokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model: transformers.models.roberta.modeling_roberta.RobertaModel = AutoModel.from_pretrained(model_name).to(device)
        self.model.requires_grad_(not cfg.freeze_encoder)
        self.readout: nn.Module = build_readout(readout, self.model.config.hidden_size, n_targets).to(device)

    @property
    def device(self):
        return self.model.device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.model.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame: pd.DataFrame, targets: list[str], batch_size, shuffle=False):
        # use the tokenizer to generate the embeddings of each smile in the frame

        smiles = frame["canonical_smiles"].to_list()

        y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        dataset = Smiles(smiles, y)

        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.model.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):

        tokenized = self.tokenizer(
            batch["smiles"],
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        tokenized = {
            k: v.to(self.device)
            for k, v in tokenized.items()
        }

        outputs = self.model(**tokenized)

        molecule_embedding = outputs.last_hidden_state[:, 0, :]

        return self.readout(molecule_embedding)



# class AtomJEPAModel(nn.Module):
#     def __init__(self, cfg, readout, n_targets, data_dir, device):
#         super().__init__()
#         self.cfg, self.folder = cfg, data_dir / cfg.conformers_folder
#         self.encoder = AtomJEPA.from_pretrained(
#             cfg.checkpoint, 
#             device=device,
#             precision=cfg.precision, 
#             cuequivariance=False
#         )
#         self.encoder.set_grad_checkpointing(not cfg.freeze_encoder)
#         self.encoder.requires_grad_(not cfg.freeze_encoder)
#         self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

#     @property
#     def device(self):
#         return self.encoder.device

#     def train(self, mode=True):
#         super().train(mode)
#         if self.cfg.freeze_encoder:
#             self.encoder.eval()
#         return self

#     def fit_preprocessing(self, train):
#         pass

#     def loader(self, frame, targets, batch_size, shuffle=False):
#         # since finetune.py passes shuffle=True only for the training loader 
#         # we can use it to make sure our randomized conformers
#         # are used in training only.
#         # validation and test will still be using conformer-0
#         random_conformer = shuffle and self.cfg.get('random_conformer', False)
#         dataset = Conformers(frame, self.folder, targets,
#                              random_conformer=random_conformer, seed=torch.initial_seed())
#         return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

#     def param_groups(self):
#         groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
#         if not self.cfg.freeze_encoder:
#             groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
#         return groups

#     def forward(self, batch):
#         return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
