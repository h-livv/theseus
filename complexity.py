"""Experiment 2, a proposed signature of consciousness. Replace neurons one at a time and measure how complex the brain's response to a pulse is.
Perturbational complexity ("zap and zip", after Casali et al. 2013): make 50 neurons fire once, mark which neurons change their firing and when, and count the different patterns in that map.
usage: python complexity.py [processes]        all runs (about 100 minutes on 12 threads); every finished order is kept, rerun to resume; then writes results/complexity/curves.csv
       python complexity.py repeat [processes] AI neurons against perfect copies again, for water and grooming, with new orders, pulses and trials (about 20 minutes); then writes repeat.csv
       python complexity.py csv                only rewrites the CSV files, including the comparison with perfect copies"""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import csv,ctypes as C,sys,time,numpy as np
from multiprocessing import Pool
from flybrain import Brain,TASKS,HERE,I,seed
from run import PARTS,NAME
ORDERS,TRIALS,PULSES,STEP=5,40,10,10; AT,WINDOW,BIN=300,100,10; REPEATS=40; WEAKENED=.6; OUT=HERE/'runs'; CSV=HERE/'results/complexity'      # pulse at 300 ms, response followed for 100 ms in 10 ms bins
SIGNS=np.random.default_rng(0).choice([-1.,1.],(100,TRIALS))
def init(th=1):
    global B,W0; B=Brain(th); W0=B.w
def pulses(t,name='pulse'):
    """Ten groups of 50 neurons, drawn from the 500 with the most synapses onto the behaviour's neurons. None of them is replaced one at a time or stimulated, so the pulse is the same at every step."""
    to=np.zeros(B.N,bool); to[B.active[t]]=1; s=np.bincount(np.repeat(np.arange(B.N),np.diff(B.ptr)),weights=abs(B.syn)*to[B.post],minlength=B.N); s[[*B.active[t],*B.stim[t],B.ro[t]]]=0; pool=np.argsort(-s,kind='stable')[:500]
    return [np.random.default_rng(seed(name,t,k)).choice(pool,50,False) for k in range(PULSES)]
def maps(t,part,which,sd,P):
    """One map per pulse, neurons x time bins: 1 where the pulse changed the firing. The same trials run with and without the pulse, so every difference is caused by it."""
    w=np.r_[B.active[t],B.ro[t]]; f=lambda p: B.trial(t,part,which,TRIALS,sd,w,p,AT,AT+WINDOW)[:,:,AT:].reshape(TRIALS,len(w),-1,BIN).sum(-1); a=f(None)
    for p in P: d=(f(p)-a).reshape(TRIALS,-1); se=np.sqrt((d**2).sum(0)+1e-9); th=np.quantile(np.abs(SIGNS@d/se).max(1),.99); yield (np.abs(d.sum(0))/se>max(th,1e-6)).reshape(len(w),-1)      # changes that are consistent across trials (sign-flip test, 1%, corrected for the whole map)
def score(M):
    """Complexity; share of the map that changed; and complexity divided by the entropy of the map, as in the original index (not used, see RESEARCH.md)."""
    x=np.ascontiguousarray(M[np.argsort(M.sum(1),kind='stable')].T.ravel()).astype(np.uint8); n,p=len(x),M.mean()
    if not x.any(): return 0.,0.,0.
    c=B.zip.lz76(x.ctypes.data_as(C.c_void_p),C.c_int64(n))*np.log2(n)/n; return c,p,c/(-p*np.log2(p)-(1-p)*np.log2(1-p))
def complexity(t,part,which,sd,P=None): return np.mean([score(M)[:2] for M in maps(t,part,which,sd,P or pulses(t))],0)
def job(x):
    p,t,o=x; t0=time.time(); f=OUT/f'complexity_{p}_{t}_{o}.npz'
    if p in('normal','anaesthetised'): B.w=W0 if p=='normal' else (W0*WEAKENED).astype(np.float32); n=np.zeros(REPEATS,int); R=[complexity(t,None,[],seed('complexity',p,t,k)) for k in range(REPEATS)]; B.w=W0
    elif o=='all': n=[-1]; R=[complexity(t,p,np.setdiff1d(np.arange(B.N),B.stim[t]),seed('complexity all',NAME[p],t))]
    elif str(o).startswith('repeat'): i=int(o[6:]); q=B.order(t,100+i); n=[*range(0,len(q),STEP),len(q)]; n=n[len(n)//2:]; R=[complexity(t,p,q[:k],seed('fresh',p,t,i,k),pulses(t,'fresh pulse')) for k in n]
    else: q=B.order(t,o); n=[*range(0,len(q),STEP),len(q)]; R=[complexity(t,p,q[:k],seed('complexity',NAME[p],t,o,k)) for k in n]
    np.savez(f,n=n,R=R); return p,t,o,time.time()-t0
MAIN=[(p,t,0) for t in TASKS for p in('normal','anaesthetised')]+[(p,t,'all') for t in TASKS for p in PARTS if p!='removed']+[(p,t,o) for o in range(ORDERS) for t in TASKS for p in PARTS]
REPEAT=[(p,t,f'repeat{o}') for t in('water','groom') for p in('ai','copy') for o in range(ORDERS)]
def load(p,t,o): z=np.load(OUT/f'complexity_{p}_{t}_{o}.npz'); return z['n'],z['R']
def table(f,head,rows):
    with open(CSV/f,'w',newline='') as h: w=csv.writer(h); w.writerow(head); w.writerows(rows)
def half(p,t,repeat=False):
    """Average complexity over the second half of the replacements, one number per order."""
    return np.array([(lambda y: y if repeat else y[len(y)//2:])(load(p,t,f'repeat{o}' if repeat else o)[1][:,0]).mean() for o in range(ORDERS)])
def write_csv():
    CSV.mkdir(parents=True,exist_ok=True); have=lambda J: all((OUT/'complexity_{}_{}_{}.npz'.format(*j)).exists() for j in J); out=[]
    if have(MAIN):
        table('curves.csv',['task','part','order','neurons_replaced','complexity','share_of_map_changed'],[[t,p,o+1,n,f'{a:.5f}',f'{b:.5f}'] for p,t,o in MAIN if o!='all' and p in PARTS for n,(a,b) in zip(*load(p,t,o))])
        table('reference_brains.csv',['task','brain','repeat','complexity','share_of_map_changed'],[[t,dict(anaesthetised='all synapses at 60%').get(p,p),k+1,f'{a:.5f}',f'{b:.5f}'] for p,t,o in MAIN if p not in PARTS for k,(a,b) in enumerate(load(p,t,o)[1])])
        table('whole_brain.csv',['task','part','neurons_replaced','complexity','share_of_map_changed'],[[t,p,'all except the stimulated sensory neurons',*[f'{v:.5f}' for v in load(p,t,o)[1][0]]] for p,t,o in MAIN if o=='all'])
        out+=[('first',t,p) for t in TASKS for p in PARTS[1:]]
    if have(REPEAT):
        table('repeat.csv',['task','part','order','neurons_replaced','complexity','share_of_map_changed'],[[t,p,int(o[6:])+1,n,f'{a:.5f}',f'{b:.5f}'] for p,t,o in REPEAT for n,(a,b) in zip(*load(p,t,o))]); out+=[('repeat',t,'ai') for t in('water','groom')]
    rows=[]
    for r,t,p in out: x,y=half(p,t,r=='repeat'),half('copy',t,r=='repeat'); se=np.hypot(x.std(ddof=1),y.std(ddof=1))/ORDERS**.5; rows.append([r,t,p,f'{x.mean():.5f}',f'{y.mean():.5f}',f'{(x.mean()/y.mean()-1)*100:.1f}',f'{se/y.mean()*100:.1f}',int((x[:,None]<y).all()),int((x[:,None]>y).all())])
    table('comparison.csv',['run','task','part','complexity','complexity_of_perfect_copies','difference_percent','standard_error_percent','every_order_below_every_copy','every_order_above_every_copy'],rows); print('numbers written to',CSV)
if __name__=='__main__':
    a=sys.argv[1:]
    if 'csv' in a: write_csv(); sys.exit()
    J=REPEAT if 'repeat' in a else MAIN; P=int((a[-1:] if a and a[-1].isdigit() else [os.cpu_count()])[0]); OUT.mkdir(exist_ok=True); t0=time.time(); J=[j for j in J if not (OUT/'complexity_{}_{}_{}.npz'.format(*j)).exists()]
    J.sort(key=lambda j:(j[2]!='all' or j[0]=='weak',-len(I['active'][j[1]])*dict(copy=2,ai=3).get(j[0],1)))      # longest first
    with Pool(P,init) as pool:
        for i,(p,t,o,s) in enumerate(pool.imap_unordered(job,J),1): print(f'{i}/{len(J)} {p} {t} order {o}: {s:.0f}s, {time.time()-t0:.0f}s in all',flush=True)
    write_csv()
