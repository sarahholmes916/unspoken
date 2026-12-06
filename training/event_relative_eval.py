"""Secondary, post-hoc check of the frozen deployment checkpoints on causal event-relative windows (the live definition).
Not used for any selection. Usage: python event_relative_eval.py processed-ablation ablation-results"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from train import model_for, probabilities, metrics

REPS = {'engineered': 48, 'native': 312, 'combined': 360}


def run(processed, results):
    processed, results = Path(processed), Path(results)
    d = np.load(processed / 'data.npz')
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'emotion/models/manifest.json').read_text())
    y, out = d['y'], {}
    for entry in manifest['models']:
        rep = entry['representation']
        model = model_for(REPS[rep])
        model.load_state_dict(torch.load(results / 'checkpoints' / f"{entry['checkpoint']}.pt", map_location='cpu')['state_dict'])
        model.eval()
        out[entry['id']] = {'checkpoint': entry['checkpoint']}
        for part in ['validation', 'test']:
            idx = d[part]
            x = d[rep + '_event_relative'][idx]
            valid = np.isfinite(x).all(1)
            pred = np.full(len(idx), -1)
            if valid.any():
                pred[valid] = probabilities(model, x[valid]).argmax(1)
            answered = valid.sum()
            out[entry['id']][part] = {'trials_in_partition': int(len(idx)), 'trials_with_live_style_window': int(answered),
                                       'accuracy_on_windowed_trials': float((pred[valid] == y[idx][valid]).mean()) if answered else None,
                                       'accuracy_all_trials_missing_as_error': float((pred == y[idx]).mean()),
                                       'classes_present': sorted(set(y[idx][valid].tolist()))}
    (results / 'event_relative_check.json').write_text(json.dumps({'note': 'Post-hoc; windows exist only for trials with a recorded expression event; no selection used this.', 'results': out}, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    run(*(sys.argv[1:3] or ['processed-ablation', 'ablation-results']))
