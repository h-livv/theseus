"""AI neurons against perfect copies over the whole curve instead of its second half. complexity.py repeat measures only the second half; this adds the first half, with the same orders, pulses and seeds.
usage: python whole_curve.py [processes]     about 8 minutes on 12 threads; writes results/complexity/repeat_first_half.csv and whole_curve.csv
       python whole_curve.py csv             only rewrites whole_curve.csv"""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import csv,sys,time,numpy as np,complexity as X
from multiprocessing import Pool
from flybrain import I,TASKS
def point(j): t,p,o,k=j; return *j,*X.complexity(t,p,X.B.order(t,100+o)[:k],X.seed('fresh',p,t,o,k),X.pulses(t,'fresh pulse'))
def curves(*files):
    """(task, part) -> average complexity of every order."""
    d={}
    for f in files:
        for r in csv.DictReader(open(X.CSV/f)): d.setdefault((r['task'],r['part']),{}).setdefault(r['order'],{})[int(r['neurons_replaced'])]=float(r['complexity'])
    return {k:np.array([np.mean(list(o.values())) for _,o in sorted(v.items())]) for k,v in d.items()}
def compare():
    rows=[]
    for run,d in(('first',curves('curves.csv')),('repeat',curves('repeat.csv','repeat_first_half.csv'))):
        for t in TASKS:
            for p in X.PARTS[1:]:
                if (t,p) in d: x,y=d[t,p],d[t,'copy']; se=np.hypot(x.std(ddof=1),y.std(ddof=1))/len(x)**.5; rows.append([run,t,p,f'{x.mean():.5f}',f'{y.mean():.5f}',f'{(x.mean()/y.mean()-1)*100:.1f}',f'{se/y.mean()*100:.1f}',int(x.max()<y.min()),int(x.min()>y.max())])
    X.table('whole_curve.csv',['run','task','part','complexity','complexity_of_perfect_copies','difference_percent','standard_error_percent','every_order_below_every_copy','every_order_above_every_copy'],rows)
if __name__=='__main__':
    if 'csv' not in sys.argv:
        J=[]; t0=time.time()
        for t in('water','groom'): n=len(I['active'][t]); K=[*range(0,n,X.STEP),n]; J+=[(t,p,o,k) for k in K[:len(K)//2] for p in('ai','copy') for o in range(X.ORDERS)]
        with Pool(int(sys.argv[1]) if len(sys.argv)>1 else os.cpu_count(),X.init) as pool: R=sorted(pool.imap_unordered(point,sorted(J,key=lambda j:-j[3])))
        X.table('repeat_first_half.csv',['task','part','order','neurons_replaced','complexity','share_of_map_changed'],[[t,p,o+1,k,f'{a:.5f}',f'{b:.5f}'] for t,p,o,k,a,b in R]); print(len(R),f'points, {time.time()-t0:.0f}s')
    compare(); print('numbers written to',X.CSV)
