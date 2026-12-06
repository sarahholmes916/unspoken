#!/usr/bin/env python3
"""Create a Google Docs-friendly .docx progress report from metrics.json.

Usage:
  python make_report.py
  python make_report.py --results-json results/metrics.json --out My_Report.docx
"""
import argparse
import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE=Path(__file__).resolve().parent
NAVY=RGBColor(20,42,65)
TEAL=RGBColor(0,111,104)
GRAY=RGBColor(82,102,120)


def add_heading(d,text,level=1):
    return d.add_heading(text,level)


def bold_para(d,lead,rest='',style=None):
    p=d.add_paragraph(style=style)
    r=p.add_run(lead);r.bold=True
    if rest:p.add_run(rest)
    return p


def bullet(d,text):
    p=d.add_paragraph(style='List Bullet');p.add_run(text)


def table(d,headers,rows,widths=None):
    t=d.add_table(rows=1,cols=len(headers));t.style='Light Shading Accent 1';t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for c,head in zip(t.rows[0].cells,headers):c.text=head
    for row in rows:
        cells=t.add_row().cells
        for c,value in zip(cells,row): c.text=str(value)
    for row in t.rows:
        for cell in row.cells:
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(2)
    return t


def percent(v):return f'{100*v:.1f}%' if v is not None else 'n/a'

def dt(v):return f'{v:.2f} s' if v is not None else 'n/a'


def main():
    p=argparse.ArgumentParser();p.add_argument('--results-json',type=Path,default=BASE/'example_SYNTHETIC'/'metrics.json');p.add_argument('--out',type=Path,default=BASE/'Unspoken_Project_Report.docx');args=p.parse_args()
    data=json.loads(args.results_json.read_text(encoding='utf-8'))
    # Accept both the browser-exported JSON and the offline analyzer JSON.
    for label in ('baseline','iteration'):
        m=data[label]
        if 'false_trigger_episodes' not in m: m['false_trigger_episodes']=m.get('falseEpisodes')
        if 'trials_detected' not in m: m['trials_detected']=m.get('trialsDetected')
        if 'mean_cue_delay_s' not in m: m['mean_cue_delay_s']=m.get('meanDelay')
    if 'smoothing_window' not in data: data['smoothing_window']=data.get('window',8)
    sample=data['source']=='synthetic'
    doc=Document(); sec=doc.sections[0]
    sec.top_margin=Inches(.74);sec.bottom_margin=Inches(.70);sec.left_margin=Inches(.85);sec.right_margin=Inches(.85)
    normal=doc.styles['Normal'];normal.font.name='Aptos';normal.font.size=Pt(9.6);normal.font.color.rgb=NAVY
    normal.paragraph_format.space_after=Pt(5);normal.paragraph_format.line_spacing=1.12
    for name,size in [('Title',23),('Heading 1',13),('Heading 2',10.5)]:
        st=doc.styles[name];st.font.name='Aptos Display' if name=='Title' else 'Aptos';st.font.size=Pt(size)
        st.font.bold=True;st.font.color.rgb=TEAL if name!='Title' else NAVY
        st.paragraph_format.space_before=Pt(11 if name!='Title' else 0);st.paragraph_format.space_after=Pt(5)
    for name in ['List Bullet']:
        doc.styles[name].paragraph_format.space_after=Pt(2)
    header=sec.header.paragraphs[0];header.text='UNSPOKEN  /  SEMESTER PROJECT';header.style='Caption';header.runs[0].font.color.rgb=TEAL
    footer=sec.footer.paragraphs[0];footer.text='Progress report   •   October 2026   •   December 10 final presentation';footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;footer.runs[0].font.size=Pt(8)
    doc.add_paragraph('Unspoken',style='Title')
    p0=doc.add_paragraph('Real-time facial feedback for adaptive LLM interactions');p0.style='Subtitle'
    bold_para(doc,'Report status: ', 'October progress checkpoint. The app and automated scoring workflow are implemented; a human webcam recording is still needed to validate performance.')
    if sample:
        p=doc.add_paragraph('DATA DISCLOSURE — All numerical results shown below are from a deterministic SYNTHETIC TEST. They are software-check examples, not measurements from a real face.');p.style='Normal'
        for r in p.runs:r.bold=True;r.font.color.rgb=RGBColor(156,78,19)
    else:
        bold_para(doc,'Evidence: ','Results imported from a recorded webcam experiment with scripted, approximate movement labels; this is a single-session pilot, not a validation study.')

    add_heading(doc,'3. Goals and audience')
    doc.add_paragraph('Goal: develop an opt-in facial-feedback loop that measures subtle facial movements during typed LLM interactions and uses them as tentative signals to guide follow-up explanations. The system is designed to notice changes, not claim access to the user’s true emotions.')
    bullet(doc,'Primary audience: students using LLMs for tutoring or difficult explanations.')
    bullet(doc,'Other potential users: conversational-assistant users who want an additional, nonverbal feedback channel.')
    bullet(doc,'Measures of success: movement-detection precision/recall, false triggers, adaptation delay, and perceived usefulness of LLM clarifications.')

    add_heading(doc,'4. Pipeline design')
    doc.add_paragraph('Webcam (user opt-in)  →  MediaPipe Face Landmarker (blendshapes)  →  time-window analysis  →  tentative reaction cue  →  context-aware LLM reprompt  →  adapted response.')
    bold_para(doc,'Current prototype: ','Local browser-based webcam tracking and blendshape extraction are implemented in the provided HTML app. It compares the mean browDownLeft/right score against a fixed threshold and the same score after temporal smoothing. Camera frames are not saved.')
    bold_para(doc,'Planned downstream component: ','Connect validated movement cues with the ongoing chat context. Favor a neutral clarification question over assuming a detected movement means confusion.')
    bold_para(doc,'Technology: ','MediaPipe Face Landmarker (JavaScript), HTML/CSS, browser webcam API; later an LLM API and lightweight backend if needed.')

    doc.add_page_break()
    add_heading(doc,'5. Baseline methodology and preliminary results')
    doc.add_paragraph(f'Baseline rule: detect an intentional brow-lowering movement when the mean of browDownLeft and browDownRight exceeds {data["threshold"]:.2f}. A scripted protocol contains 18 s of neutral expression and eight cycles of 2 s relax / 3 s furrow. The first 0.4 s of each segment is excluded from frame-based scoring to reduce cue-transition ambiguity.')
    if sample: doc.add_paragraph('This first run uses synthetic signals with deliberate spikes and known movement windows to verify the calculation pipeline. No webcam-based precision or recall has yet been measured.')
    else: doc.add_paragraph('The numerical measurements below were calculated from a webcam session. Prompt timings approximate movement onset and may overestimate detection delay.')
    a,b=data['baseline'],data['iteration']
    table(doc,['Metric','Baseline: raw','Iteration: moving average'],[
        ['Frame precision',percent(a['precision']),percent(b['precision'])],
        ['Frame recall',percent(a['recall']),percent(b['recall'])],
        ['False-positive frames',a['fp'],b['fp']],
        ['False trigger episodes (rest)',a.get('false_trigger_episodes',a.get('falseEpisodes')),b.get('false_trigger_episodes',b.get('falseEpisodes'))],
        ['Trials detected / 8',a.get('trials_detected',a.get('trialsDetected')),b.get('trials_detected',b.get('trialsDetected'))],
        ['Mean cue detection delay',dt(a.get('mean_cue_delay_s',a.get('meanDelay'))),dt(b.get('mean_cue_delay_s',b.get('meanDelay')))]])
    p=doc.add_paragraph(f'Samples: {data["total_frames"]} available score measurements; {data["scored_frames"]} used for accuracy metrics. ' + ('Synthetic demonstration only — do not cite as human participant results.' if sample else 'One guided participant-cued session.'))
    for r in p.runs:r.italic=True;r.font.color.rgb=GRAY

    add_heading(doc,'6. Results of the first development iteration')
    doc.add_paragraph(f'Iteration: replace the instantaneous brow score with a trailing {data["smoothing_window"]}-frame moving average, keeping the baseline threshold unchanged. The objective is to suppress isolated spikes; the tradeoff is that genuine movement may take longer to trigger.')
    if sample:
        doc.add_paragraph(f'In the deterministic software preview, false-trigger episodes declined from {a["false_trigger_episodes"]} to {b["false_trigger_episodes"]} and precision rose from {percent(a["precision"])} to {percent(b["precision"])}. Recall fell from {percent(a["recall"])} to {percent(b["recall"])} and cue-to-detection delay increased from {dt(a["mean_cue_delay_s"])} to {dt(b["mean_cue_delay_s"])}. These are properties of the generated test sequence, not evidence of performance with real facial video.')
    else:
        doc.add_paragraph(f'In the guided webcam pilot, false-trigger episodes were {a["false_trigger_episodes"]} (baseline) and {b["false_trigger_episodes"]} (iteration); precision was {percent(a["precision"])} vs. {percent(b["precision"])}; recall was {percent(a["recall"])} vs. {percent(b["recall"])}. Cue-to-detection delays were {dt(a["mean_cue_delay_s"])} vs. {dt(b["mean_cue_delay_s"])}. These observations require replication with annotated movement onset.')
    chart=args.results_json.parent/'score_plot.png'
    if chart.exists():
        doc.add_picture(str(chart),width=Inches(6.55))
        cp=doc.add_paragraph('Figure 1. Raw and smoothed brow scores, detection threshold, and prompted movement intervals.' + (' SYNTHETIC TEST DATA.' if sample else ' Guided webcam run.'))
        cp.style='Caption'

    doc.add_page_break()
    add_heading(doc,'7. Plan for improvements')
    bullet(doc,'Replace global fixed thresholds with individual neutral-face calibration; test whether false alarms decrease.')
    bullet(doc,'Collect manually annotated onset/end times for deliberate movements and repeat trials under varied lighting and head position.')
    bullet(doc,'Explore additional blendshapes and optionally compare with OpenFace action units. Avoid equating any single movement with confusion.')
    bullet(doc,'Connect the detector to the LLM with cooldowns, confidence gates, and user confirmation; evaluate whether responses become more useful.')
    bullet(doc,'Add opt-in controls, local processing by default, and clear consent and data-retention disclosures for any user study.')

    add_heading(doc,'8. Timeline, milestones, member duties')
    table(doc,['Dates','Milestone / target'],[
      ['Sept. 27–30','Choose project idea; define audience, objectives, and research question'],
      ['Oct. 1–10','Review MediaPipe/OpenFace; implement scoring pipeline, baseline, smoothing iteration, and progress report'],
      ['Oct. 11–18','Run webcam pilot, validate output, add calibration and visualization refinements'],
      ['Oct. 19–Nov. 1','Build LLM chat interface; connect facial signal to suggested clarifications'],
      ['Nov. 2–15','Test end-to-end prototype; expand to more movements and users'],
      ['Nov. 16–29','Improve triggering logic and evaluate adapted conversation quality'],
      ['Nov. 30–Dec. 6','Final controlled tests, plots, discussion, UI polish'],
      ['Dec. 7–10','Live demo, slides, and final presentation on Dec. 10']])
    doc.add_paragraph('Member duties: Computer vision — webcam/MediaPipe and signals; LLM integration — prompt policy and chat interface; evaluation — protocol, annotations, metrics, and figures. If completed individually, these responsibilities belong to the project lead.')
    add_heading(doc,'Evaluation limitations')
    doc.add_paragraph('A furrowed brow may reflect effort, lighting, pose, or attention rather than confusion. Prompt windows do not establish precise ground-truth movement onset, and a short single-user pilot cannot establish generalization. Larger, consented testing and user confirmation are necessary before using feedback to change responses autonomously.')
    add_heading(doc,'Technical source')
    doc.add_paragraph('Google AI Edge, “Face landmark detection guide for Web,” https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js (accessed October 2026).')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    doc.save(args.out)
    print('Wrote',args.out)

if __name__=='__main__':main()
