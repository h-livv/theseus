"""Is there one neuron that a behaviour hangs on? Removes every active neuron on its own from an otherwise intact brain. usage: python hinge.py [processes]     about 2 minutes on 12 threads; writes results/behaviour/one_removed.csv
Each neuron gets 20 trials. The five that lower and the five that raise the behaviour most are measured again with 200 new trials, because the extremes of a long list are partly luck."""
import csv,os,sys,time,numpy as np
from multiprocessing import Pool
from flybrain import Brain,TASKS,HERE,seed
TRIALS,AGAIN=20,200
def init():
    global B; B=Brain(1)
def rate(x): t,j,n,name=x; return B.trial(t,'removed',np.array([j]),n,seed(name,t,j))[:,B.ro[t]].mean()
def synapses(B,t,j): k=slice(B.ptr[j],B.ptr[j+1]); return int(B.syn[k][B.post[k]==B.ro[t]].sum())
if __name__=='__main__':
    t0=time.time(); init(); J=[(t,int(j)) for t in TASKS for j in B.active[t]]
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else os.cpu_count(),init) as pool:
        R=dict(zip(J,pool.map(rate,[(*j,TRIALS,'one removed') for j in J],chunksize=8))); X=[]
        for t in TASKS: s=sorted((j for j in J if j[0]==t),key=R.get); X+=s[:5]+s[-5:]
        A=dict(zip(X,pool.map(rate,[(*j,AGAIN,'one removed again') for j in X],chunksize=1)))
    with open(HERE/'results/behaviour/one_removed.csv','w',newline='') as h:
        w=csv.writer(h); w.writerow(['task','neuron_removed','synapses_onto_measured_neuron','mean_spikes_per_s','mean_in_200_new_trials',*[f'position_in_order_{o+1}' for o in range(5)]])
        for t in TASKS:
            Q=[list(B.order(t,o)) for o in range(5)]
            for j in sorted((j for j in J if j[0]==t),key=R.get): w.writerow([t,B.ids[j[1]],synapses(B,t,j[1]),f'{R[j]:.4f}',f'{A[j]:.4f}' if j in A else '',*[q.index(j[1])+1 for q in Q]])
    print(f'done in {time.time()-t0:.0f}s')
