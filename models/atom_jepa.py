"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout


class Conformers(Dataset):
    def __init__(self, frame, folder, targets, random_conformer=False, seed=0):
        self.frame, self.folder = frame.reset_index(drop=True), folder
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        self.random_conformer = random_conformer      # setting randomization 
        self.rng = np.random.default_rng(seed)        # setting up a random generator


    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        with np.load(self.folder / f'{self.frame.iloc[i].key}.npz') as d:
            z, pos = d['z'], d['pos']
            if pos.ndim == 3:          #if the files contains a set of conformers we treat choose a random one                         # K-conformer file: [K, N, 3]
                n = int(d['n_generated'])                   # we need to choose one conformer from index 0 to n_generated-1
                j = int(self.rng.integers(n)) if self.random_conformer else 0
                pos = pos[j]                                # shape [N, 3], one conformer


            return {'atomic_numbers': torch.tensor(z, dtype=torch.long),
                    'node_coordinates': torch.tensor(pos, dtype=torch.float32),
                    'y': torch.tensor(self.y[i])}


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / cfg.conformers_folder
        self.encoder = AtomJEPA.from_pretrained(
            cfg.checkpoint, 
            device=device,
            precision=cfg.precision, 
            cuequivariance=False
        )
        self.encoder.set_grad_checkpointing(not cfg.freeze_encoder)
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        # since finetune.py passes shuffle=True only for the training loader 
        # we can use it to make sure our randomized conformers
        # are used in training only.
        # validation and test will still be using conformer-0

        random_conformer = shuffle and self.cfg.get('random_conformer', False)
        dataset = Conformers(frame, self.folder, targets,
                             random_conformer=random_conformer, seed=torch.initial_seed())
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
