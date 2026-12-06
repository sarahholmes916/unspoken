"""Generate explanatory figures, not participant results."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]/'docs/figures';out.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(figsize=(10,2.4));colors=['#dceafa','#ffe6ac','#ccebdc','#edd9ec']
for (start,end,label),color in zip([(0,1,'Neutral'),(1,2,'Transition'),(2,4,'Retained hold'),(4,5,'Relax')],colors):ax.barh(0,end-start,left=start,color=color,height=.6);ax.text((start+end)/2,0,label,ha='center',va='center')
ax.set_xlim(0,5);ax.set_yticks([]);ax.set_xlabel('Trial time (seconds)');ax.set_title('Five-second protocol: full sequence saved; magnitude statistics use 2–4 seconds');fig.tight_layout();fig.savefig(out/'emotion-protocol.png',dpi=180);plt.close(fig)
t=np.linspace(0,5,151);pulse=np.clip((t-1)*2,0,1)*np.clip((5-t)*2,0,1);fig,ax=plt.subplots(figsize=(10,4));
for i,name in enumerate(['Brow furrow','Brow raise','Smile','Squint','Mouth opening']):
 y=.025+(.13 if i==0 else .025/(i+1))*pulse+.003*np.sin(t*5+i);ax.plot(t,y,label=name)
ax.axhline(.15,ls='--',color='black',label='Example brow threshold');ax.axvspan(2,4,alpha=.12,color='green',label='Stable interval');ax.set_xlabel('Seconds');ax.set_ylabel('Expression score');ax.set_title('ILLUSTRATIVE signals and threshold — not a webcam recording');ax.legend(ncol=3,fontsize=8);fig.tight_layout();fig.savefig(out/'emotion-example-signals.png',dpi=180);plt.close(fig)
