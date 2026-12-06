"""Verify both exported trained models against PyTorch checkpoint predictions."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
import torch
from train import model_for,probabilities
p=argparse.ArgumentParser();p.add_argument('results');a=p.parse_args();root=Path(a.results)
for name in ['nn_engineered','nn_native']:
    checkpoint=torch.load(root/f'{name}.pt',map_location='cpu',weights_only=True);model=model_for(checkpoint['input_dim']);model.load_state_dict(checkpoint['state_dict']);model.eval()
    pack=json.loads((root/f'{name}-model.json').read_text());fixture=json.loads((root/f'{name}-parity.json').read_text());x=np.asarray(fixture['raw_features']);norm=pack['normalization'];expected=probabilities(model,(x-np.asarray(norm['mean']))/np.asarray(norm['scale']))
    actual=json.loads(subprocess.check_output(['node',str(Path(__file__).resolve().parents[1]/'emotion/parity.mjs'),str(root/f'{name}-model.json'),str(root/f'{name}-parity.json')],text=True))
    error=float(np.max(np.abs(expected-np.asarray(actual))));assert error<1e-5,(name,error);print(f'PASS {name}: maximum Python/JavaScript probability error {error:.3g}')
