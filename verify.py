"""Quick check, under a minute: does the engine still match the authors' model, and do the published numbers come back? usage: python verify.py"""
import csv,sys,numpy as np
from flybrain import Brain,TASKS,HERE,seed
from run import NAME
B=Brain(8); ok=True
def check(n,c,x=''): global ok; ok&=bool(c); print('PASS' if c else 'FAIL',n,x,flush=True)
for f in sorted((HERE/'reference').glob('*.npz')):          # spikes of the authors' own Brian2 model under a fixed input
    z=np.load(f); _,sp=B.plain(z['stim'],events=(z['ev_step'],z['ev_id']),record=400000); a=set(zip(z['step'].tolist(),z['id'].tolist())); b=set(zip(sp[0][0].tolist(),sp[0][1].tolist())); check(f'{f.stem}: every spike matches the authors\' model',a==b,f'{len(a&b)} of {len(a)} spikes, {len(a^b)} mismatched')
for t in TASKS:
    o=B.trial(t,None,[],20,7); check(f'{t}: experiment engine equals the plain model',(o==B.plain(B.stim[t],rate=TASKS[t][1],trials=20,sd=7)).all()); check(f'{t}: perfect copies equal the original',(o==B.trial(t,'copy',B.active[t],20,7)).all())
    R={(r['part'],r['order'],r['neurons_replaced']):float(r['mean_spikes_per_s']) for r in csv.DictReader(open(HERE/f'results/behaviour/{t}.csv'))}; q=B.order(t,0); d={p:abs(float(B.trial(t,p,q[:100],40,seed('onebyone',NAME[p],t,0,100))[:,B.ro[t]].mean())-R[p,'1','100']) for p in NAME}
    check(f'{t}: published numbers come back at step 100',max(d[p] for p in d if p!='ai')<1e-3 and d['ai']<4,f'largest difference {max(d.values()):.4f}')          # the AI neuron uses fast maths, so another processor may differ slightly
print('ALL PASS' if ok else 'SOME CHECKS FAILED'); sys.exit(not ok)
