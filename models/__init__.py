"""Models selectable with model.type. A model is an nn.Module taking
(model_cfg, readout_cfg, n_targets, data_dir, device) with fit_preprocessing(train),
loader(frame, targets, batch_size, shuffle), param_groups() and
forward(batch) -> [batch, n_targets] predictions. Readout heads are in models/readouts.py.
The LightGBM baseline (models/gbm.py, model.type=lightgbm) is handled separately in finetune.py."""
from models.atom_jepa import AtomJEPAModel
from models.baselines import FeatureModel
from models.chembert import ChemBertModel_77M_MLM, ChemBertModel_77M_MTR, MolFormer
from models.chembert_with_features import ChemBertWithFeatures

MODELS = {
    'atom_jepa': AtomJEPAModel, 
    'features': FeatureModel, 
    "chembert_77M_MTR": ChemBertModel_77M_MTR,
    "chembert_77M_MLM": ChemBertModel_77M_MLM,
    "chembert_100M_MLM": ChemBertModel_77M_MLM,
    "molformer" : MolFormer,
    "chembert_with_features": ChemBertWithFeatures,
}
