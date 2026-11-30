import numpy as np
import torch
from torch import nn
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from models.readouts import build_readout

from transformers import AutoTokenizer, AutoModel
import transformers
from models.baselines import *


class SmilesAndFeatures(Dataset):
    """"""
    def __init__(self, smiles: list[str], features, y):
        self.smiles = smiles
        self.features = torch.tensor(features, dtype=torch.float32) 
        self.y = torch.tensor(y)

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, i):
        return {'smiles': self.smiles[i], 'features' : self.features[i], 'y': self.y[i]}
    

class ChemBertWithFeatures(nn.Module):
    """Model using both embeddings from a ChemBert model and features from the dataset"""

    def __init__(self, cfg, readout: str, n_targets: int, data_dir: Path, device: str):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / 'features'

        self.kwargs = {n: OmegaConf.to_container(cfg[n]) if n in cfg else {} for n in cfg.featurizers}
        dim_features = sum(len(FEATURIZERS[n]('C', **self.kwargs[n])) for n in cfg.featurizers)
        self.scaler = None

        model_name = "DeepChem/ChemBERTa-77M-MTR"
        self.tokenizer: transformers.models.roberta.tokenization_roberta.RobertaTokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model: transformers.models.roberta.modeling_roberta.RobertaModel = AutoModel.from_pretrained(model_name).to(device)
        self.model.requires_grad_(not cfg.freeze_encoder)

        self.readout: nn.Module = build_readout(
            readout, 
            in_dim=self.model.config.hidden_size+dim_features, 
            n_targets=n_targets
        ).to(device)

    @property
    def device(self):
        return self.model.device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.model.eval()
        return self

    def features(self, frame):
        return np.concatenate(
            [
                load_features(
                    frame, 
                    n, 
                    self.kwargs[n], 
                    self.folder,
                    self.cfg.feature_workers
                )
            for n in self.cfg.featurizers], 
            axis=1
        )

    def fit_preprocessing(self, train):
        if self.cfg.scaling == 'quantile':
            X = self.features(train)
            self.scaler = QuantileTransformer(n_quantiles=min(1000, len(X)), subsample=len(X),
                                              random_state=0).fit(X)
        elif self.cfg.scaling != 'none':
            raise ValueError(f'Unknown scaling {self.cfg.scaling!r}')

    def loader(self, frame: pd.DataFrame, targets: list[str], batch_size, shuffle=False):
        # use the tokenizer to generate the embeddings of each smile in the frame

        smiles = frame["canonical_smiles"].to_list()
        features = self.features(frame)
        if self.scaler is not None:
            features = self.scaler.transform(features)

        y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        dataset = SmilesAndFeatures(
            smiles, 
            features,
            y
        )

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

        molecule_embedding: torch.Tensor = outputs.last_hidden_state[:, 0, :]
        batch_features: torch.Tensor = batch["features"].to(self.device)

        hidden_tensor = torch.cat((molecule_embedding, batch_features), dim=1)

        return self.readout(hidden_tensor)

    