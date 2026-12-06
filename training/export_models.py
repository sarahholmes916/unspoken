"""Export the deployment checkpoint of each representation for the browser.

Usage (from training/): python export_models.py --processed processed-ablation --results ablation-results --out ../emotion/models

Deployment checkpoint per representation = the seed with the highest *validation* macro F1 (ties: first seed).
The abstention policy is also fitted on validation only. Test results are never read here.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train import model_for, probabilities, confidence_policy, SCHEMA

REPS = {'engineered': 48, 'native': 312, 'combined': 360}


def export(processed, results, out):
    processed, results, out = Path(processed), Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(processed / 'data.npz')
    meta = json.loads((processed / 'metadata.json').read_text())
    report = json.loads((results / 'results.json').read_text())
    selection = json.loads((results / 'selection.json').read_text())
    y, va = d['y'], d['validation']
    manifest = {'format': 'unspoken.emotion_model_manifest', 'schema_version': 1, 'selected': None, 'models': [],
                'note': 'Single participant, posed cue-labeled expressions; not evidence of genuine emotion recognition.'}
    for rep, dim in REPS.items():
        runs = report['runs']['nn_' + rep]
        top = max(r['validation']['macro_f1'] for r in runs)
        best = next(r for r in runs if r['validation']['macro_f1'] == top)  # ties -> first listed seed
        ckpt = torch.load(results / 'checkpoints' / f"{best['key']}.pt", map_location='cpu')
        model = model_for(dim)
        model.load_state_dict(ckpt['state_dict'])
        model.eval()
        policy = confidence_policy(probabilities(model, d[rep][va]), y[va])
        model_id = f"{best['key']}-{meta['dataset_sha256'][:12]}"
        pack = {'format': 'unspoken.emotion_model', 'schema_version': 1, 'model_id': model_id, 'representation': rep, 'architecture': [dim, 16, 8, 5],
                'classes': SCHEMA['classes'], 'feature_config': meta['feature_config'], 'normalization': meta['representations'][rep],
                'layers': [{'weights': l.weight.detach().numpy().tolist(), 'biases': l.bias.detach().numpy().tolist(), 'activation': 'relu' if i < 2 else 'linear'}
                           for i, l in enumerate([model[0], model[3], model[6]])],
                'policy': policy,
                'selection': {'metric': 'validation_macro_f1', 'checkpoint': best['key'], 'seed': best['seed'], 'best_epoch': best['best_epoch'], 'validation_macro_f1': best['validation']['macro_f1']},
                'dataset_sha256': meta['dataset_sha256'], 'synthetic': meta['synthetic'],
                'training': 'controlled 2-4 s hold windows; live inference uses causal event-relative windows (documented mismatch)'}
        (out / f'nn_{rep}.json').write_text(json.dumps(pack), encoding='utf-8')
        rows = va[:5]
        (out / f'nn_{rep}-parity.json').write_text(json.dumps({'raw_features': d[rep + '_raw'][rows].tolist(), 'probabilities': probabilities(model, d[rep][rows]).tolist(), 'tolerance': 1e-5}), encoding='utf-8')
        manifest['models'].append({'id': f'nn_{rep}', 'representation': rep, 'file': f'nn_{rep}.json', 'checkpoint': best['key'], 'model_id': model_id})
    manifest['selected'] = selection['architecture']
    assert manifest['selected'] in {m['id'] for m in manifest['models']}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Exported', [m['checkpoint'] for m in manifest['models']], '; selected architecture', manifest['selected'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--processed', default='processed-ablation')
    p.add_argument('--results', default='ablation-results')
    p.add_argument('--out', default='../emotion/models')
    a = p.parse_args()
    export(a.processed, a.results, a.out)
