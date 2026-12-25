"""Draws all figures from the CSV files in figures/. usage: python plot.py"""
import csv,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
F=Path(__file__).resolve().parent/'figures'; INK,GREY='#191919','#666666'
PARTS=[('copy','Perfect copy (control)','#8a8a8a'),('ai','AI neuron','#257de0'),('weak','10% too weak','#00b894'),('removed','Removed','#f47230')]
TASKS=[('sugar','Sugar: feeding','seen in training','Feeding neuron MN9 (spikes/s)'),('water','Water: feeding','never seen in training','Feeding neuron MN9 (spikes/s)'),('bitter','Sugar + bitter: feeding held back','never seen in training','Feeding neuron MN9 (spikes/s)'),('groom','Touch on the antennae: grooming','partly seen in training','Grooming neuron aDN1 (spikes/s)')]
def read(f): return list(csv.DictReader(open(f)))
def panel(ax,t,title,seen,ylab):
    N0={r['task']:r for r in read(F/'normal_brain.csv')}[t]; R=read(F/f'{t}.csv'); W={r['part']:r for r in read(F/f'{t}_whole_brain.csv')}; n=max(int(r['neurons_replaced']) for r in R); lo,hi=float(N0['low_95']),float(N0['high_95']); ax.axhspan(lo,hi,color='#ededed',lw=0,zorder=0); ax.axhline(float(N0['mean']),color=GREY,lw=.8,ls=(0,(4,4)),zorder=1); gap=n*1.09; run=False; top=hi
    for i,(p,name,c) in enumerate(PARTS):
        M=np.full((5,n+1),np.nan); A=np.zeros((5,n+1),int)
        for r in R:
            if r['part']==p: M[int(r['order'])-1,int(r['neurons_replaced'])]=float(r['mean_spikes_per_s']); A[int(r['order'])-1,int(r['neurons_replaced'])]=int(r['runaway_trials'])
        x=np.arange(n+1); [ax.plot(x,q,color=c,lw=.6,alpha=.33,zorder=2) for q in M]; ax.plot(x,M.mean(0),color=c,lw=2,label=name,zorder=4+(p=='ai')); o,k=np.nonzero(A); top=max(top,M.max())
        if len(o): ax.plot(k,M[o,k],'x',color=INK,ms=5,mew=1.1,zorder=7); run=True
        y=float(W[p]['mean_spikes_per_s']); X=gap+i*n*.028; ax.plot([X],[y],'o',color=c,ms=8,mec='white',mew=1.2,zorder=6,clip_on=False); top=max(top,y)
        if int(W[p]['runaway_trials']): ax.plot([X],[y],'x',color=INK,ms=6,mew=1.2,zorder=8,clip_on=False); run=True
    ax.axvline(n*1.045,color='#d0d0d0',lw=.8); ax.set_xlim(0,n*1.2); ax.set_ylim(0,top*1.08); tk=[k for k in range(0,n-20,100 if n>250 else 50)]+[n]; ax.set_xticks(tk+[gap+n*.042],[*map(str,tk),'whole\nbrain']); ax.set_ylabel(ylab)
    ax.set_title(title,loc='left',fontsize=12.5,fontweight='bold',pad=20); ax.text(0,1.025,f'AI neuron: this input was {seen}',transform=ax.transAxes,fontsize=9.5,color=GREY)
    ax.grid(axis='y',color='#dedede',lw=.6); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in('top','right','left')]; ax.tick_params(length=0); return run
def finish(fig,axs,run,y,top):
    h,l=axs[0].get_legend_handles_labels(); h+=[plt.Rectangle((0,0),1,1,color='#e4e4e4'),plt.Line2D([],[],color=GREY,lw=.8,ls=(0,(4,4)))]; l+=['Normal brain: 95% of single trials','Normal brain: average']
    if run: h.append(plt.Line2D([],[],color=INK,marker='x',lw=0,ms=6)); l.append('Runaway activity in at least one trial')
    fig.legend(h,l,frameon=False,loc='upper left',bbox_to_anchor=(y,top),ncol=4,fontsize=9.5,handlelength=1.5,columnspacing=1.6)
if __name__=='__main__':
    plt.rcParams.update({'font.family':['Liberation Sans','DejaVu Sans'],'font.size':10.5,'text.color':INK,'axes.labelcolor':GREY,'xtick.color':GREY,'ytick.color':GREY})
    note='Simulated fly brain (model of Shiu et al. 2024). Thin lines: five random orders, 40 trials per step. Thick: their average.\nDots, "whole brain": every neuron except the stimulated sensory ones replaced at once, 200 trials; "Removed" also keeps the measured neuron.\nCurves: the measured neuron (MN9 or aDN1) is never replaced, so "Removed" falls to zero through the loss of other neurons.'
    fig,ax=plt.subplots(2,2,figsize=(14,10.2),dpi=150); run=[panel(a,*t) for a,t in zip(ax.flat,TASKS)]; [a.set_xlabel('Neurons replaced so far, one at a time') for a in ax[1]]
    fig.suptitle('Replacing a fly brain’s neurons one at a time: how does behaviour change?',x=.05,ha='left',fontsize=17,fontweight='bold',y=.985); finish(fig,ax.flat,any(run),.042,.957); fig.text(.05,.012,note,fontsize=9,color=GREY); fig.subplots_adjust(left=.05,right=.985,top=.84,bottom=.11,hspace=.36,wspace=.13); fig.savefig(F/'one_neuron_at_a_time.png'); plt.close(fig)
    for t in TASKS:
        fig,a=plt.subplots(figsize=(10.5,6),dpi=150); r=panel(a,*t); a.set_xlabel('Neurons replaced so far, one at a time'); finish(fig,[a],r,.055,.99); fig.text(.065,.012,note,fontsize=8.5,color=GREY); fig.subplots_adjust(left=.065,right=.98,top=.79,bottom=.17); fig.savefig(F/f'{t[0]}.png'); plt.close(fig)
    print('figures written to',F)
