"""Checks around experiment 2. usage: python checks.py [processes]     about 5 minutes on 12 threads; writes results/complexity/measure_check.csv, tipping_point.csv and response_maps.csv
1. Does the score fall when the brain is weakened, as it should? All synapses weaker, or only inhibition stronger.
2. Tipping point: a brain without stimulus gets a pulse to its k best connected neurons. When does activity keep itself going, and is that state the same with other parts?
3. The maps behind the score, for one pulse, to look at."""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,time,numpy as np,complexity as X
from multiprocessing import Pool
from flybrain import TASKS,seed
DOSES=[('all synapses',g) for g in(1.,.9,.8,.7,.6)]+[('inhibition',g) for g in(1.25,1.5,2.,3.)]; HUBS=(5,10,12,14,15,16,17,18,19,20,30,50,100); REPEATS=8
def dose(t,what,g):
    B=X.B; B.w=(X.W0*g if what=='all synapses' else np.where(X.W0<0,X.W0*g,X.W0)).astype(np.float32); P=X.pulses(t); r=[[t,what,g,k+1,*[f'{v:.5f}' for v in np.mean([X.score(M) for M in X.maps(t,None,[],seed('dose',t,what,g,k),P)],0)]] for k in range(REPEATS)]; B.w=X.W0; return 'dose',r
def tip(part,k):
    B=X.B; s=np.bincount(np.repeat(np.arange(B.N),np.diff(B.ptr)),weights=abs(B.syn),minlength=B.N); hub=np.argsort(-s,kind='stable')[:k]; which=np.setdiff1d(np.arange(B.N),B.stim['sugar']) if part!='original' else []; a=dict(pulse=hub,at=300,ms=1000,rate=0); part=None if part=='original' else part
    c=B.trial('sugar',part,which,1,1,**a)[0]; w=np.flatnonzero(c); return 'tip',[[part or 'original',k,len(w),int(B.trial('sugar',part,which,1,1,watch=w,**a)[0][:,-100:].sum()) if len(w) else 0]]
def grid(name,part,share,g):
    B=X.B; t='sugar'; q=B.order(t,0); B.w=(X.W0*g).astype(np.float32); M=next(X.maps(t,part,q[:int(share*len(q))],seed('map',t),X.pulses(t)[:1])); c=X.score(M)[0]; B.w=X.W0; w=np.r_[B.active[t],B.ro[t]]; return 'map',[[name,B.ids[w[i]],b*X.BIN,f'{c:.5f}'] for i,b in np.argwhere(M)]
def go(j): return globals()[j[0]](*j[1:])
if __name__=='__main__':
    t0=time.time(); J=[('tip',p,k) for p in('ai','weak','original') for k in HUBS[::-1]]+[('dose',t,*d) for t in TASKS for d in DOSES]+[('grid','Normal brain',None,0,1),('grid','All 340 replaced by AI neurons','ai',1,1),('grid','All synapses at 60%',None,0,.6),('grid','Half of the 340 removed','removed',.5,1)]; R=dict(dose=[],tip=[],map=[])
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else os.cpu_count(),X.init) as pool:
        for i,(k,r) in enumerate(pool.imap(go,J),1): R[k]+=r; print(f'{i}/{len(J)} {k}, {time.time()-t0:.0f}s',flush=True)
    X.CSV.mkdir(parents=True,exist_ok=True); X.table('measure_check.csv',['task','changed','times','repeat','complexity','share_of_map_changed','complexity_divided_by_entropy'],R['dose']); X.table('tipping_point.csv',['part','neurons_pulsed','neurons_that_fired','spikes_in_the_last_100_ms'],sorted(R['tip'],key=lambda r:(r[0],r[1]))); X.table('response_maps.csv',['brain','neuron','ms_after_pulse','complexity'],R['map'])
