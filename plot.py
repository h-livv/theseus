"""Draws all figures in figures/ from the CSV files in results/. usage: python plot.py"""
import csv,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
HERE=Path(__file__).resolve().parent; F1,F2=HERE/'figures/behaviour',HERE/'figures/complexity'; D1,D2=HERE/'results/behaviour',HERE/'results/complexity'; INK,GREY='#191919','#666666'
PARTS=[('copy','Perfect copy (control)','#8a8a8a'),('ai','AI neuron','#257de0'),('weak','10% too weak','#00b894'),('removed','Removed','#f47230')]
TASKS=[('sugar','Sugar: feeding','seen in training','Feeding neuron MN9 (spikes/s)'),('water','Water: feeding','never seen in training','Feeding neuron MN9 (spikes/s)'),('bitter','Sugar + bitter: feeding held back','never seen in training','Feeding neuron MN9 (spikes/s)'),('groom','Touch on the antennae: grooming','partly seen in training','Grooming neuron aDN1 (spikes/s)')]
def read(f): return list(csv.DictReader(open(f)))
def panel(ax,t,title,seen,ylab):
    N0={r['task']:r for r in read(D1/'normal_brain.csv')}[t]; R=read(D1/f'{t}.csv'); W={r['part']:r for r in read(D1/f'{t}_whole_brain.csv')}; n=max(int(r['neurons_replaced']) for r in R); lo,hi=float(N0['low_95']),float(N0['high_95']); ax.axhspan(lo,hi,color='#ededed',lw=0,zorder=0); ax.axhline(float(N0['mean']),color=GREY,lw=.8,ls=(0,(4,4)),zorder=1); gap=n*1.09; run=False; top=hi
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
def behaviour():
    note='Simulated fly brain (model of Shiu et al. 2024). Thin lines: five random orders, 40 trials per step. Thick: their average.\nDots, "whole brain": every neuron except the stimulated sensory ones replaced at once, 200 trials; "Removed" also keeps the measured neuron.\nCurves: the measured neuron (MN9 or aDN1) is never replaced, so "Removed" falls to zero through the loss of other neurons.'
    fig,ax=plt.subplots(2,2,figsize=(14,10.2),dpi=150); run=[panel(a,*t) for a,t in zip(ax.flat,TASKS)]; [a.set_xlabel('Neurons replaced so far, one at a time') for a in ax[1]]
    fig.suptitle('Replacing a fly brain’s neurons one at a time: how does behaviour change?',x=.05,ha='left',fontsize=17,fontweight='bold',y=.985); finish(fig,ax.flat,any(run),.042,.957); fig.text(.05,.012,note,fontsize=9,color=GREY); fig.subplots_adjust(left=.05,right=.985,top=.84,bottom=.11,hspace=.36,wspace=.13); fig.savefig(F1/'overview.png'); plt.close(fig)
    for t in TASKS:
        fig,a=plt.subplots(figsize=(10.5,6),dpi=150); r=panel(a,*t); a.set_xlabel('Neurons replaced so far, one at a time'); finish(fig,[a],r,.055,.99); fig.text(.065,.012,note,fontsize=8.5,color=GREY); fig.subplots_adjust(left=.065,right=.98,top=.79,bottom=.17); fig.savefig(F1/f'{t[0]}.png'); plt.close(fig)
CELLS=dict(sugar={'720575940623211725':'Roundup'},water={'720575940623211725':'Roundup'},bitter={'720575940624600840':'CB0219, the brake'},groom={'720575940630907434':'aBN1','720575940629806974':'aDN2'})
def hinge():
    """Every active neuron removed on its own."""
    R=read(D1/'one_removed.csv'); N={r['task']:float(r['mean']) for r in read(D1/'normal_brain.csv')}; fig,ax=plt.subplots(1,4,figsize=(15,4.9),dpi=150)
    for a,t in zip(ax,TASKS):
        g=sorted(((float(r['mean_in_200_new_trials'] or r['mean_spikes_per_s']),r['neuron_removed']) for r in R if r['task']==t[0])); n=len(g); y=np.array([v for v,_ in g]); a.axhline(N[t[0]],color=GREY,lw=.8,ls=(0,(4,4)),zorder=1); a.plot(range(1,n+1),y,'o',color='#9a9a9a',ms=3.5,mew=0,zorder=2)
        for i,(v,j) in enumerate(g,1):
            if j in CELLS[t[0]]: low=i<n/2; a.plot([i],[v],'o',color='#f47230',ms=8,mec='white',mew=1.2,zorder=4,clip_on=False); a.annotate(CELLS[t[0]][j],(i,v),xytext=(8 if low else -8,7 if v<2 else -1),textcoords='offset points',va='center',ha='left' if low else 'right',fontsize=9.5)
        a.set_xlim(-n*.02,n*1.02); a.set_ylim(0,max(y.max(),N[t[0]])*1.12); a.set_xticks([1,n]); a.set_title(t[1],loc='left',fontsize=11.5,fontweight='bold'); a.set_xlabel('Neuron removed, sorted by effect'); tidy(a)
    ax[0].set_ylabel('Firing of the measured neuron (spikes/s)'); fig.suptitle('Removing just one neuron: does a behaviour hang on it?',x=.045,ha='left',fontsize=14,fontweight='bold',y=.975); fig.text(.045,.015,'Each dot: one active neuron removed on its own, all others intact. 20 trials each; the five lowest and five highest in each panel were measured again with 200 new trials, which are shown. Dashed: normal brain.',fontsize=8.5,color=GREY); fig.subplots_adjust(left=.045,right=.99,top=.83,bottom=.18,wspace=.16); fig.savefig(F1/'hinge.png'); plt.close(fig)
def tidy(a,axis='y'): a.grid(axis=axis,color='#dedede',lw=.6); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in('top','right','left')]; a.tick_params(length=0)
def curves(t,part,f='curves.csv'):
    """Neurons replaced, and complexity as orders x steps."""
    R=[r for r in read(D2/f) if r['task']==t and r['part']==part]; o=sorted({r['order'] for r in R}); return np.array([int(r['neurons_replaced']) for r in R if r['order']==o[0]]),np.array([[float(r['complexity']) for r in R if r['order']==k] for k in o])
def reference(t,brain): return np.array([float(r['complexity']) for r in read(D2/'reference_brains.csv') if r['task']==t and r['brain']==brain])
def panel2(a,t,title):
    N=reference(t,'normal'); u=N.mean()/100; lo,hi=np.quantile(N/u,[.025,.975]); a.axhspan(lo,hi,color='#ededed',lw=0,zorder=0,label='Normal brain: 95% of repeats'); a.axhline(100,color=GREY,lw=.8,ls=(0,(4,4)),zorder=1); a.axhline(reference(t,'all synapses at 60%').mean()/u,color=INK,lw=1.2,ls=(0,(1,2)),zorder=3,label='All synapses at 60% ("anaesthesia")'); top=hi; W={r['part']:float(r['complexity'])/u for r in read(D2/'whole_brain.csv') if r['task']==t}
    for i,(p,name,c) in enumerate(PARTS):
        x,Y=curves(t,p); Y=Y/u; [a.plot(x,y,color=c,lw=.6,alpha=.33,zorder=2) for y in Y]; a.plot(x,Y.mean(0),color=c,lw=2,label=name,zorder=4+(p=='ai')); n=x[-1]; top=max(top,Y.max())
        if p in W: a.plot([n*(1.09+i*.028)],[W[p]],'o',color=c,ms=8,mec='white',mew=1.2,zorder=6,clip_on=False); top=max(top,W[p])
    a.axvline(n*1.045,color='#d0d0d0',lw=.8); a.set_xlim(0,n*1.2); a.set_ylim(0,top*1.06); k=[*range(0,n-20,100 if n>250 else 50),n]; a.set_xticks([*k,n*1.118],[*map(str,k),'whole\nbrain']); a.set_ylabel('Complexity of the response (% of normal)'); a.set_title(title,loc='left',fontsize=12.5,fontweight='bold'); tidy(a)
def complexity():
    note='Simulated fly brain (model of Shiu et al. 2024). Complexity: make 50 neurons fire once and count the different patterns in the response of the behaviour\'s neurons over the next 100 ms.\nThin lines: five random orders, measured every 10 neurons, each point 10 pulses x 40 trials. Thick: their average. Dots, "whole brain": every neuron except the stimulated sensory ones replaced at once.\nThe pulsed neurons are never replaced in the curves. This is a signature that is linked to consciousness in people, not a measurement of consciousness itself.'
    def legend(fig,a,x,y,n): h,l=a.get_legend_handles_labels(); k=[2,3,4,5,0,1]; fig.legend([h[i] for i in k],[l[i] for i in k],frameon=False,loc='upper left',bbox_to_anchor=(x,y),ncol=n,fontsize=9.5,handlelength=1.5,columnspacing=1.6)
    fig,ax=plt.subplots(2,2,figsize=(14,10.2),dpi=150); [panel2(a,t[0],t[1]) for a,t in zip(ax.flat,TASKS)]; [a.set_xlabel('Neurons replaced so far, one at a time') for a in ax[1]]; fig.suptitle('Replacing a fly brain’s neurons one at a time: how does a signature of consciousness change?',x=.05,ha='left',fontsize=17,fontweight='bold',y=.985); legend(fig,ax.flat[0],.042,.957,6); fig.text(.05,.012,note,fontsize=9,color=GREY); fig.subplots_adjust(left=.05,right=.985,top=.885,bottom=.125,hspace=.27,wspace=.13); fig.savefig(F2/'overview.png'); plt.close(fig)
    for t in TASKS: fig,a=plt.subplots(figsize=(10.5,6.2),dpi=150); panel2(a,t[0],t[1]); a.set_xlabel('Neurons replaced so far, one at a time'); legend(fig,a,.055,.995,3); fig.text(.065,.012,note.replace(' Dots, "whole','\nDots, "whole').replace('\nThe pulsed',' The pulsed').replace(' This is a sig','\nThis is a sig'),fontsize=7.6,color=GREY); fig.subplots_adjust(left=.065,right=.98,top=.83,bottom=.215); fig.savefig(F2/f'{t[0]}.png'); plt.close(fig)
def comparison():
    """AI neurons and weak neurons against perfect copies: first run and repeat."""
    R={(r['run'],r['task'],r['part']):(float(r['difference_percent']),float(r['standard_error_percent'])) for r in read(D2/'comparison.csv')}; C={p:c for p,_,c in PARTS}; S=[('first','ai','AI neuron, first run','o',C['ai'],-.24),('repeat','ai','AI neuron, repeat with everything random drawn anew','D',C['ai'],0),('first','weak','10% too weak, first run','o',C['weak'],.24)]; fig,a=plt.subplots(figsize=(10.5,5),dpi=150); a.axvline(0,color=INK,lw=1)
    for run,p,name,m,c,dy in S:
        for i,t in enumerate(TASKS):
            if (run,t[0],p) in R: d,e=R[run,t[0],p]; a.plot([d-2*e,d+2*e],[i+dy]*2,color=c,lw=2,solid_capstyle='round'); a.plot([d],[i+dy],m,color=c if m=='o' else 'white',mec=c,mew=2,ms=8,label=name if name not in a.get_legend_handles_labels()[1] else None); a.annotate(f'{d:+.0f}%',(d+2*e,i+dy),xytext=(7,0),textcoords='offset points',va='center',fontsize=9,color=GREY)
    a.set_yticks(range(4),[t[1] for t in TASKS]); a.set_ylim(3.55,-.55); a.set_xlabel('Complexity compared with perfect copies, second half of the replacements (%)'); a.margins(x=.09); tidy(a,'x'); fig.legend(frameon=False,loc='upper left',bbox_to_anchor=(.012,.925),ncol=3,fontsize=9.5); fig.suptitle('Do AI neurons change the brain’s response?',x=.02,ha='left',fontsize=14,fontweight='bold',y=.98); fig.text(.02,.015,'Bars: 2 standard errors either side, from five random orders per part. "Removed" is not shown: it lies between -40% and -59%.' ,fontsize=8.5,color=GREY); fig.subplots_adjust(left=.245,right=.97,top=.83,bottom=.17); fig.savefig(F2/'ai_against_perfect_copies.png'); plt.close(fig)
LOOK=dict(sugar=('#257de0','o'),water=('#00a3a3','s'),bitter=('#b0568f','^'),groom=('#c98500','D'))      # colour and marker of each behaviour
def measure_check():
    R=read(D2/'measure_check.csv'); fig,ax=plt.subplots(1,3,figsize=(14,4.9),dpi=150,sharey=True)
    for a,(what,col,title,xl) in zip(ax,[('all synapses','complexity','Score used, weaker synapses','Strength of all synapses (% of normal)'),('inhibition','complexity','Score used, stronger inhibition','Strength of inhibition (% of normal)'),('all synapses','complexity_divided_by_entropy','Divided by entropy (rejected), weaker synapses','Strength of all synapses (% of normal)')]):
        a.axhline(100,color=GREY,lw=.8,ls=(0,(4,4)))
        for t in TASKS:
            g=lambda w,x: np.array([float(r[col]) for r in R if r['task']==t[0] and r['changed']==w and float(r['times'])==x]); u=g('all synapses',1.).mean()/100; xs=[1.]+sorted({float(r['times']) for r in R if r['changed']==what and float(r['times'])!=1}); Y=[g('all synapses' if x==1 else what,x)/u for x in xs]; m=[y.mean() for y in Y]; e=[2*y.std(ddof=1)/len(y)**.5 for y in Y]; o=np.argsort(xs); a.errorbar(np.array(xs)[o]*100,np.array(m)[o],np.array(e)[o],color=LOOK[t[0]][0],lw=2,marker=LOOK[t[0]][1],ms=7,mec='white',elinewidth=1,label=t[1].split(':')[0])
        if what=='all synapses': a.invert_xaxis()
        a.set_xticks(np.array(xs)*100); a.set_title(title,loc='left',fontsize=12,fontweight='bold'); a.set_xlabel(xl); tidy(a)
    ax[0].set_ylim(0); ax[0].set_ylabel('% of normal'); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,loc='upper left',bbox_to_anchor=(.042,.92),ncol=4,fontsize=9.5); fig.suptitle('Does the score fall when the brain is weakened?',x=.05,ha='left',fontsize=14,fontweight='bold',y=.975); fig.text(.05,.015,'Original neurons only. Points: average of 8 repeats of 10 pulses x 40 trials. Bars: 2 standard errors either side.',fontsize=8.5,color=GREY); fig.subplots_adjust(left=.05,right=.985,top=.79,bottom=.185,wspace=.08); fig.savefig(F2/'measure_check.png'); plt.close(fig)
def tipping_point():
    R=read(D2/'tipping_point.csv'); fig,ax=plt.subplots(1,2,figsize=(12,4.8),dpi=150); K=sorted({int(r['neurons_pulsed']) for r in R})
    for a,col,title in[(ax[0],'neurons_that_fired','Neurons that fired within 0.7 s'),(ax[1],'spikes_in_the_last_100_ms','Spikes in the last 0.1 s')]:
        for p,name,c in[('original','Original neurons','#8a8a8a'),*PARTS[1:3]]: a.plot(range(len(K)),[int(next(r[col] for r in R if r['part']==p and int(r['neurons_pulsed'])==k)) for k in K],color=c,lw=2,marker='o',ms=7,mec='white',label=name)
        a.set_xticks(range(len(K)),K); a.set_xlabel('Best connected neurons pulsed (steps not evenly spaced)'); a.set_title(title,loc='left',fontsize=12,fontweight='bold'); a.yaxis.set_major_formatter(lambda v,_:f'{v:,.0f}'); a.set_ylim(0); tidy(a)
    h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,loc='upper left',bbox_to_anchor=(.055,.92),ncol=3,fontsize=9.5); fig.suptitle('Tipping point: one pulse to a silent brain can start activity that keeps itself going',x=.065,ha='left',fontsize=14,fontweight='bold',y=.975); fig.text(.065,.015,'No stimulus. Every neuron except the sugar neurons is of the type shown. One run per point: without a stimulus the model has no randomness.',fontsize=8.5,color=GREY); fig.subplots_adjust(left=.065,right=.985,top=.79,bottom=.19,wspace=.17); fig.savefig(F2/'tipping_point.png'); plt.close(fig)
def response_maps():
    R=read(D2/'response_maps.csv'); names=list(dict.fromkeys(r['brain'] for r in R)); G={}
    for r in R: G.setdefault(r['neuron'],{}).setdefault(r['brain'],[]).append(int(r['ms_after_pulse']))
    rows=sorted(G,key=lambda n:(names[0] not in G[n],min(G[n].get(names[0],[99])),-len(G[n].get(names[0],[])),n)); fig,ax=plt.subplots(1,len(names),figsize=(14,6.4),dpi=150,sharey=True)
    for a,b in zip(ax,names):
        M=np.zeros((len(rows),10)); [M.__setitem__((i,m//10),1) for i,n in enumerate(rows) for m in G[n].get(b,[])]; a.pcolormesh(np.arange(0,101,10),np.arange(len(rows)+1),M,cmap=matplotlib.colors.ListedColormap(['#f1f1f1','#257de0']),edgecolors='white',lw=.4); a.set_title(f'{b}\n',loc='left',fontsize=11,fontweight='bold'); a.text(0,1.015,f'score {float(next(r["complexity"] for r in R if r["brain"]==b)):.3f}, {int(M.sum())} cells changed',transform=a.transAxes,fontsize=9.5,color=GREY); a.set_xticks(range(0,100,20)); a.set_xlabel('ms after the pulse'); [a.spines[s].set_visible(False) for s in a.spines]; a.tick_params(length=0)
    ax[0].invert_yaxis(); ax[0].set_ylabel(f'The {len(rows)} of 341 neurons that changed in at least one of the four'); ax[0].set_yticks([]); fig.suptitle('What is being scored: which neurons changed their firing after one pulse, and when (sugar)',x=.035,ha='left',fontsize=14,fontweight='bold',y=.985); fig.text(.035,.015,'Blue: firing changed consistently over 40 trials with and without the pulse. The same pulse, trials and neuron order in all four, sorted by the normal brain. This is the first of ten pulses; scores vary a lot from pulse to pulse.',fontsize=8.5,color=GREY); fig.subplots_adjust(left=.035,right=.985,top=.83,bottom=.13,wspace=.06); fig.savefig(F2/'response_maps.png'); plt.close(fig)
def both():
    """Behaviour and signature side by side, both in % of the normal brain."""
    N={r['task']:float(r['mean']) for r in read(D1/'normal_brain.csv')}; fig,ax=plt.subplots(2,4,figsize=(15,7.4),dpi=150)
    for i,(p,name,c) in enumerate([PARTS[1],PARTS[3]]):
        for a,t in zip(ax[i],TASKS):
            B={}; [B.setdefault(int(r['neurons_replaced']),[]).append(float(r['mean_spikes_per_s'])) for r in read(D1/f'{t[0]}.csv') if r['part']==p]; x=np.array(sorted(B)); y=np.array([np.mean(B[k]) for k in x])/N[t[0]]*100; X,Y=curves(t[0],p); Y=Y.mean(0)/reference(t[0],'normal').mean()*100
            a.axhline(100,color=GREY,lw=.8,ls=(0,(4,4))); a.plot(x/x[-1]*100,y,color=INK,lw=1.6,label='Behaviour (firing of the neuron that drives it)'); a.plot(X/X[-1]*100,Y,color='#257de0',lw=2.2,label='Complexity of the response to a pulse'); a.set_ylim(0,max(130,y.max()*1.08)); a.set_xlim(0,100); tidy(a)
            a.set_title(t[1] if not i else '',loc='left',fontsize=11,fontweight='bold'); a.set_xlabel('Share of the active neurons replaced (%)' if i else '')
        ax[i,0].set_ylabel(f'{name}\n% of normal',fontsize=11,color=INK)
    h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,loc='upper left',bbox_to_anchor=(.045,.95),ncol=2,fontsize=10); fig.suptitle('Behaviour and complexity side by side',x=.052,ha='left',fontsize=14,fontweight='bold',y=.99); fig.text(.052,.012,'Averages of five random orders. Note the different scale for sugar + bitter with neurons removed: losing the brake lets feeding rise far above normal.',fontsize=8.5,color=GREY); fig.subplots_adjust(left=.052,right=.99,top=.86,bottom=.105,hspace=.2,wspace=.16); fig.savefig(F2/'behaviour_and_complexity.png'); plt.close(fig)
if __name__=='__main__':
    plt.rcParams.update({'font.family':['Liberation Sans','DejaVu Sans'],'font.size':10.5,'text.color':INK,'axes.labelcolor':GREY,'xtick.color':GREY,'ytick.color':GREY}); [f.mkdir(parents=True,exist_ok=True) for f in(F1,F2)]
    for f in(behaviour,hinge,complexity,comparison,measure_check,tipping_point,response_maps,both): f(); print('drawn:',f.__name__,flush=True)
    print('figures written to',HERE/'figures')
