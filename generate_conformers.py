#!/usr/bin/env python3
"""
This file generates K conformers per molecule for the existing train/val/test splits of prepare_data.py.
Writes <out>/conformers_k<K>/<key>.npz with z [N], pos [K, N, 3] and n_generated.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from atom_jepa.conformers import smiles_to_samples
from rdkit import rdBase                                                         
from prepare_data import ATOM_JEPA_VERSION, TASK_LABELS                          # reuses prepare_data.py's constants


#   Create up to k conformers for a single molecule and writes them in the file
#   if it can't create enough it will fill empty spaces with the original conformer
def conformer(job):
    key, smiles, folder, seed, k, original_folder = job                          # added k (number of wanted conformers) and original_folder (where original conformers where created by prepare_data.py)
    path = Path(folder) / f'{key}.npz'
    if path.exists():   #skips work if molecule was already processed in another run
        return key, ''
    with np.load(Path(original_folder) / f'{key}.npz') as d:   #loads original conformer, that we call conformer 0                     
        z, pos = d['z'], d['pos']                                            
    try:
        samples = smiles_to_samples(smiles, num_conformers=k - 1, seed=seed + 1,       # now generate the other k - 1 conformers, seed + 1 to prevent it from recreating conformer 0
                                    mmff_max_iters=500) if k > 1 else []
        if any(not np.array_equal(s['atomic_numbers'].numpy(), z) for s in samples):   # sanity check
            raise ValueError('atom order differs from the original conformer')         
        error = ''                                                                     
    except Exception as exc:
        samples, error = [], str(exc)        # replaced key with []
    n = 1 + len(samples)                     #number of actual created conformers (counting also conf 0)                
    pos = np.stack([pos] + [s['node_coordinates'].numpy() for s in samples] + [pos] * (k - n))  # create the array filling missing conformers spaces with conf 0
    tmp = path.with_suffix(f'.{os.getpid()}.npz')
    np.savez_compressed(tmp, z=z, pos=pos.astype(np.float32), n_generated=np.int64(n))  # Added the n_generated field to say how many different conformers we generated
    tmp.replace(path) #using tmp replace to do an atomic write.
    return key, error                                                           



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('data'))
    p.add_argument('--k', type=int, default=3)                # added number 'k' of desired conformers for each molecule
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, help='Small preparation smoke test only: first N rows')
    args = p.parse_args()
    if (args.workers < 1 or not 0 <= args.seed < 2**31 - 2 or args.k < 1 or      
        (args.limit is not None and args.limit < 1)):
        p.error('Use k >= 1, workers >= 1, limit >= 1 and a valid seed')         
    folder = args.out / f'conformers_k{args.k}'                                  # output folder name changed to feature k number
    folder.mkdir(exist_ok=True)
    config = {'k': args.k, 'seed': args.seed, 'rdkit': rdBase.rdkitVersion,      # since we don't care about training split sizes in this file we replace them with value 'k'
              'protocol': 'atom-jepa-' + ATOM_JEPA_VERSION}
    manifest_path = folder / 'multiple_conformers_manifest.json'                                     
    if manifest_path.exists() and json.loads(manifest_path.read_text())['config'] != config:
        raise ValueError(f'Settings changed; delete {folder} or use another --k')  # added 'k'
    manifest_path.write_text(json.dumps({'config': config}, indent=2))           # no need for sha256 because the hashed keys were already generated in prepare_data.py
    frame = pd.concat([pd.read_csv(args.out / task / f'{split}.csv', usecols=['key', 'SMILES'])  #reads from the existing splits instead of recreating them
                       for task in TASK_LABELS for split in ['train', 'val', 'test']])
    if args.limit:
        frame = frame.head(args.limit).copy()
    unique = frame.drop_duplicates('key')
    work = [(r.key, r.SMILES, str(folder), args.seed, args.k, str(args.out / 'conformers'))  # added k and original folder to job tuple
            for r in unique.itertuples()]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(conformer, work), 1): #executes all jobs
            results.append(result)
            if i % 100 == 0:
                print(f'Conformers {i}/{len(work)}', flush=True)
    report = pd.DataFrame(results, columns=['key', 'error'])
    
                                 
    report.to_csv(folder / 'conformer_report.csv', index=False)                 
    manifest = {'config': config,                                                # added counts and failures for conformers stats
                'counts': {'molecules': len(report),
                           'all_k_generated': int((report.n_generated == args.k).sum())},
                'failed_conformers': int((report.n_generated < args.k).sum()),
                }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
