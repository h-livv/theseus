"""Experiment 1, behaviour. Replace the neurons of a fly brain one at a time and measure the behaviour at every step.
usage: python run.py [processes] [threads each]        all runs (about 2 hours on 12 threads); every finished order is kept, rerun to resume; then writes results/behaviour/*.csv
       python run.py sample                            a few steps only, under a minute, writes nothing
       python run.py normal                            the normal brain, 20,000 trials per behaviour: which neurons are active (data/neurons.json) and the usual range (results/behaviour/normal_brain.csv)"""
import csv,json,os,sys,time,zlib,numpy as np
from multiprocessing import Pool
from flybrain import Brain,TASKS,HERE,seed
PARTS=['copy','ai','weak','removed']; NAME=dict(copy='copy',ai='gru32',weak='low10',removed='silence')           # NAME: labels inside the random seeds, kept so that the runs reproduce
ORDERS,TRIALS,WHOLE=5,40,200; OUT=HERE/'runs'; CSV=HERE/'results/behaviour'
def init(th):
    global B; B=Brain(th)
def step(p,t,o,n,q): c=B.trial(t,p,q[:n],TRIALS,seed('onebyone',NAME[p],t,o,n)); return c[:,B.ro[t]],B.others(c,t)
def job(x):
    p,t,o=x; t0=time.time(); f=OUT/f'{p}_{t}_{o}.npz'; g=OUT/f'{p}_{t}_{o}.part.npz'
    if o=='all': c=B.trial(t,p,np.setdiff1d(np.arange(B.N),[*B.stim[t],B.ro[t]] if p=='removed' else B.stim[t]),WHOLE,seed('onebyone all',NAME[p],t)); R,A=c[:,B.ro[t]],B.others(c,t)
    else:
        q=B.order(t,o); R=np.zeros((len(q)+1,TRIALS),np.float32); A=np.zeros(R.shape,int); n0=0
        if g.exists(): z=np.load(g); R,A,n0=z['R'],z['A'],int(z['n'])
        for n in range(n0,len(q)+1):
            R[n],A[n]=step(p,t,o,n,q)
            if n%25==24: np.savez(str(g)+'.tmp.npz',R=R,A=A,n=n+1); os.replace(str(g)+'.tmp.npz',g)
    np.savez(f,R=R,A=A); g.unlink(missing_ok=True); return p,t,o,time.time()-t0
def normal(t,chunks=40):
    """Original brain. Returns the readout of every trial and the neurons with at least 0.5 spikes/s in the first 2,000 trials, without the stimulated ones and the one we read."""
    ro=[]; s=np.zeros(B.N)
    for k in range(chunks):
        c=B.trial(t,None,[],500,1_000_000+zlib.crc32(repr(('base',t,500*k)).encode())%2_000_000_000); ro.append((c[:,B.ro[t]],B.others(c,t)))
        if k<4: s+=c.sum(0)
    a=s/2000>=.5; a[B.stim[t]]=0; a[B.ro[t]]=0; return *map(np.concatenate,zip(*ro)),[int(B.ids[i]) for i in np.flatnonzero(a)]
def write_normal():
    I=json.load(open(HERE/'data/neurons.json')); rows=[]
    for t in TASKS: r,a,I['active'][t]=normal(t); rows.append([t,f'{r.mean():.4f}',*np.quantile(r,[.025,.975]),f'{r.std(ddof=1):.4f}',len(r),int((a>2000).sum())]); print(rows[-1],len(I['active'][t]),'active neurons',flush=True)
    json.dump(I,open(HERE/'data/neurons.json','w'),indent=0)
    with open(CSV/'normal_brain.csv','w',newline='') as h: w=csv.writer(h); w.writerow(['task','mean','low_95','high_95','sd_of_trials','trials','runaway_trials']); w.writerows(rows)
def write_csv():
    for t in TASKS:
        with open(CSV/f'{t}.csv','w',newline='') as h, open(CSV/f'{t}_whole_brain.csv','w',newline='') as k:
            w=csv.writer(h); v=csv.writer(k); w.writerow(['part','order','neurons_replaced','mean_spikes_per_s','trials','runaway_trials']); v.writerow(['part','neurons_replaced','mean_spikes_per_s','sd_of_trials','trials','runaway_trials'])
            for p in PARTS:
                for o in range(ORDERS): z=np.load(OUT/f'{p}_{t}_{o}.npz'); w.writerows([p,o+1,n,f'{x.mean():.4f}',len(x),int((a>2000).sum())] for n,(x,a) in enumerate(zip(z['R'],z['A'])))
                z=np.load(OUT/f'{p}_{t}_all.npz'); v.writerow([p,'all except the stimulated sensory neurons'+(' and the one read out' if p=='removed' else ''),f"{z['R'].mean():.4f}",f"{z['R'].std(ddof=1):.4f}",len(z['R']),int((z['A']>2000).sum())])
if __name__=='__main__':
    if 'sample' in sys.argv:
        init(8)
        for t in TASKS: q=B.order(t,0); print(t,'spikes/s after 0, 50 and 200 swaps:',{p:[round(float(step(p,t,0,n,q)[0].mean()),1) for n in(0,50,200)] for p in PARTS},flush=True)
        sys.exit()
    if 'normal' in sys.argv: init(os.cpu_count()); write_normal(); sys.exit()
    P,th=[int(x) for x in sys.argv[1:3]] if len(sys.argv)>2 else (6,2); OUT.mkdir(exist_ok=True); t0=time.time()
    jobs=[(p,t,o) for t in TASKS for o in ['all',*range(ORDERS)] for p in PARTS if not (OUT/f'{p}_{t}_{o}.npz').exists()]; jobs.sort(key=lambda j:(j[2]!='all' or j[0]!='copy',-dict(ai=3,copy=2).get(j[0],1)*(3 if j[1]=='groom' else 1)))
    with Pool(P,init,(th,)) as pool:
        for i,(p,t,o,s) in enumerate(pool.imap_unordered(job,jobs),1): print(f'{i}/{len(jobs)} {p} {t} order {o}: {s:.0f}s, {time.time()-t0:.0f}s in all',flush=True)
    write_csv(); print('numbers written to',CSV)
