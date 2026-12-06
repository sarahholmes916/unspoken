#!/usr/bin/env python3
"""Evaluate a MediaPipe facial feedback experiment CSV and save a plot + report.

Usage: python analyze_results.py webcam_facial_feedback.csv
Only 'real' CSV measurements can be reported as real experimental results.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def calculate(rows, col):
    usable = [r for r in rows if r['segment'] in ('neutral', 'rest', 'furrow') and float(r['seconds_into_segment']) >= .4]
    tp = fp = fn = tn = episodes = 0
    prev_rest = False
    found_trials = set()
    for r in usable:
        pred = int(r[col]) == 1
        actual = r['segment'] == 'furrow'
        if pred and actual:
            tp += 1
            found_trials.add(int(r['trial']))
        elif pred and not actual:
            fp += 1
        elif not pred and actual:
            fn += 1
        else:
            tn += 1
        if not actual:
            if pred and not prev_rest:
                episodes += 1
            prev_rest = pred
        else:
            prev_rest = False
    delays = []
    for trial in range(1, 9):
        matches = [float(r['seconds_into_segment']) for r in rows
                   if r['segment'] == 'furrow' and int(r['trial']) == trial
                   and float(r['seconds_into_segment']) >= .4 and int(r[col]) == 1]
        if matches:
            delays.append(min(matches))
    return dict(precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                tp=tp, fp=fp, fn=fn, tn=tn,
                false_trigger_episodes=episodes,
                trials_detected=len(found_trials),
                mean_cue_delay_s=mean(delays) if delays else None)


def evaluate(rows):
    if not rows:
        raise ValueError('CSV has no valid measurements.')
    return dict(source=rows[0]['source'], threshold=float(rows[0]['threshold']),
                smoothing_window=int(rows[0]['smoothing_window']),
                total_frames=len(rows),
                scored_frames=sum(float(r['seconds_into_segment']) >= .4 for r in rows),
                baseline=calculate(rows, 'baseline_trigger'),
                iteration=calculate(rows, 'iteration_trigger'))


def fmt_percent(x):
    return f'{100*x:.1f}%' if x is not None else 'n/a'


def fmt_seconds(x):
    return f'{x:.2f} s' if x is not None else 'n/a'


def summary(data):
    b, i = data['baseline'], data['iteration']
    origin = 'SYNTHETIC PREVIEW — NOT REAL EXPERIMENTAL EVIDENCE' if data['source']=='synthetic' else 'WEB-CAM MEASUREMENTS — CUE-BASED LABELS'
    return f'''{origin}
Project: Unspoken — MediaPipe baseline and first development iteration

Method: Compare mean browDownLeft/browDownRight blendshape score against a fixed
threshold ({data['threshold']:.2f}). Iteration: same threshold on trailing
{data['smoothing_window']}-frame moving average. Scripted test has 18 seconds of neutral
expression followed by 8 relax/furrow trials (8x [2 seconds relax,
3 seconds furrow]). Score frames only after a 0.4-second transition period.

Results ({data['total_frames']} valid frames, {data['scored_frames']} scored):
                              Baseline (raw)   Iteration (smoothed)
Precision:                    {fmt_percent(b['precision']):<15} {fmt_percent(i['precision'])}
Recall:                       {fmt_percent(b['recall']):<15} {fmt_percent(i['recall'])}
False-positive frames:        {b['fp']:<15} {i['fp']}
False-trigger rest episodes:  {b['false_trigger_episodes']:<15} {i['false_trigger_episodes']}
Trials detected (out of 8):   {b['trials_detected']:<15} {i['trials_detected']}
Mean cue detection delay:     {fmt_seconds(b['mean_cue_delay_s']):<15} {fmt_seconds(i['mean_cue_delay_s'])}

Caveats: Participant cue timings approximate actual movement timings. Scores
measure a brow movement, not confusion, engagement, or emotion. This is a
single-session pilot, not a validation of emotion recognition.
'''


def plot(rows, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10.4, 3.5))
    t = [float(r['time_seconds']) for r in rows]
    ax.plot(t, [float(r['raw_score']) for r in rows], label='Raw brow score', lw=1.15)
    ax.plot(t, [float(r['smoothed_score']) for r in rows], label='Smoothed brow score', lw=1.6)
    ax.axhline(float(rows[0]['threshold']), ls='--', lw=1.3, label='Threshold')
    for j in range(8):
        a=18+5*j+2
        ax.axvspan(a,a+3,alpha=.075)
    ax.set(xlim=(0,58), ylim=(0,1), xlabel='Time (seconds)', ylabel='Blendshape score',
           title=('SYNTHETIC EXAMPLE (not experimental evidence)' if rows[0]['source']=='synthetic' else 'Webcam experiment: brow-lowering score and smoothing'))
    ax.legend(loc='upper right',fontsize=8,frameon=False)
    fig.tight_layout()
    fig.savefig(out,dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description='Analyze facial-feedback experiment CSV.')
    parser.add_argument('csv_file',type=Path)
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with args.csv_file.open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    data=evaluate(rows)
    (args.out/'metrics.json').write_text(json.dumps(data,indent=2))
    (args.out/'report_paragraph.txt').write_text(summary(data))
    plot(rows,args.out/'score_plot.png')
    print(summary(data))
    print('Saved metrics, report paragraph, and score plot to',args.out.resolve())

if __name__ == '__main__': main()
