"""The simulated fly brain: Shiu et al.'s spiking model, plus replacement of any neuron by another part."""
import csv,ctypes as C,json,subprocess,zlib,numpy as np,pandas as pd
from pathlib import Path
HERE=Path(__file__).resolve().parent; ENGINE=HERE/'engine'; DATA=HERE/'data'
I=json.load(open(DATA/'neurons.json'))                                     # FlyWire IDs of the stimulated groups, the two neurons we read, and the neurons active in each behaviour
TOUCH=('JON_CE','JON_F','JON_D_m')
TASKS=dict(sugar=(('sugar',),100,'mn9'),water=(('water',),200,'mn9'),bitter=(('sugar','bitter'),100,'mn9'),groom=(TOUCH,160,'DN1_1'))      # stimulated groups, Hz, neuron read out
ORIG,COPY,GRU,SILENT,PARAM=0,1,2,5,6; NATIVE,SPIKES=0,3                    # codes used by engine/hybrid.cpp
class P(C.Structure): _fields_=[(n,C.c_double) for n in('dt','tm','tau','vth','kick')]+[(n,C.c_int32) for n in('rfc','delay','steps')]
class Net(C.Structure): _fields_=[('H',C.c_int32),('soft',C.c_int32)]+[(n,C.c_void_p) for n in('Wi','bi','Wh','bh','wo')]+[('bo',C.c_float)]
class Q(C.Structure): _fields_=[('mode',C.c_int32),('floor',C.c_float),('tauf',C.c_float)]
_p=lambda a:None if a is None else a.ctypes.data_as(C.c_void_p)
def build():
    """Compiles the engines on first use."""
    def cc(out,*src,flags=()):
        o=ENGINE/out
        if not o.exists() or o.stat().st_mtime<max((ENGINE/s).stat().st_mtime for s in src): subprocess.check_call(['g++','-O3','-march=native','-fPIC',*flags,*[str(ENGINE/s) for s in src],'-o',str(o)+'.new']); Path(str(o)+'.new').rename(o)
        return str(o)
    cc('gru.o','gru.cpp',flags=('-ffast-math','-c')); a=C.CDLL(cc('libhybrid.so','hybrid.cpp','gru.o',flags=('-fopenmp','-shared'))); b=C.CDLL(cc('liblif.so','lif.cpp',flags=('-fopenmp','-shared'))); a.hybrid_run.restype=C.c_int32; b.lif_run.restype=C.c_int64; c=C.CDLL(cc('liblz.so','lz.cpp',flags=('-shared',))); c.lz76.restype=C.c_int64; return a,b,c
def seed(*k): return 3_000_000_000+zlib.crc32(repr(k).encode())%2_000_000_000
class Brain:
    def __init__(s,threads=8):
        s.ids=pd.read_csv(DATA/'brain/completeness_630.csv',index_col=0).index.values; s.N=len(s.ids); s.idx={int(x):i for i,x in enumerate(s.ids)}
        d=pd.read_parquet(DATA/'brain/connectivity_630.parquet',columns=['Presynaptic_Index','Postsynaptic_Index','Excitatory x Connectivity']); pre=d.iloc[:,0].values; o=np.argsort(pre,kind='stable')
        s.post=d.iloc[:,1].values[o].astype(np.int32); s.syn=d.iloc[:,2].values[o].astype(np.int32); s.w=(s.syn*.275).astype(np.float32); s.ptr=np.r_[0,np.cumsum(np.bincount(pre,minlength=s.N))].astype(np.int64)
        s.th=threads; s.p=P(.1,20.,5.,7.,250*.275,22,18,10000); s.mix,s.lif,s.zip=build(); z=np.load(DATA/'ai_neuron.npz'); s.net={k:z[k] for k in z.files}
        s.stim={t:np.array([s.idx[i] for g in v[0] for i in I['groups'][g]],np.int32) for t,v in TASKS.items()}; s.ro={t:s.idx[I['read'][v[2]]] for t,v in TASKS.items()}; s.active={t:np.array([s.idx[i] for i in I['active'][t]]) for t in TASKS}
    def trial(s,task,part,which,trials,sd,watch=None,pulse=None,at=0,ms=1000,rate=None):
        """Replaces the neurons `which` by `part` and runs the behaviour. Returns spike counts, trials x neurons. Stimulated sensory neurons always stay original: they are the input.
        With `watch`, returns the spikes of those neurons instead, trials x neurons x ms. `pulse`: neurons that all fire one extra spike `at` ms. `rate`: stimulus in Hz, if not the usual one."""
        kind=np.zeros(s.N,np.uint8); gain=np.ones(s.N,np.float32); zero=np.zeros(s.N,np.float32); mode=NATIVE; arr=(Net*1)(); nn=0
        if part and len(which):
            kind[which]={'copy':COPY,'ai':GRU,'weak':PARAM,'removed':SILENT}[part]
            if part=='weak': gain[:]=.9
            if part=='ai': mode=SPIKES; n=s.net; nn=1; arr=(Net*1)(Net(int(n['H']),0,*[n[k].ctypes.data for k in('Wi','bi','Wh','bh','wo')],float(n['bo'])))
        st=s.stim[task]; kind[st]=ORIG; r=np.full(len(st),float(TASKS[task][1] if rate is None else rate)); c=np.zeros((trials,s.N),np.float32); nw=0 if watch is None else len(watch); tr=np.zeros((trials,max(nw,1),ms),np.float32); q=P(*[getattr(s.p,f[0]) for f in P._fields_]); q.steps=ms*10; watch,pulse=[None if a is None else np.asarray(a,np.int32) for a in (watch,pulse)]
        s.mix.hybrid_run(C.c_int32(s.N),_p(s.ptr),_p(s.post),_p(s.w),C.byref(q),C.byref(Q(mode,0.,0.)),C.c_int32(len(st)),_p(st),_p(r),_p(kind),_p(gain),_p(zero),_p(zero.copy()),_p(zero.copy()),_p(np.zeros(s.N,np.int32)),arr,C.c_int32(nn),C.c_int32(trials),C.c_uint64(sd),C.c_int32(s.th),_p(c),C.c_int32(nw),_p(watch),_p(tr),C.c_int32(0 if pulse is None else len(pulse)),_p(pulse),C.c_int32(at*10)); return tr if nw else c
    def plain(s,stim,rate=None,events=None,trials=1,sd=1,record=0):
        """The unmodified model in its own small engine. events=(step,neuron) gives a fixed input. Returns counts, and spikes (step,neuron) if record>0."""
        stim=np.asarray(stim,np.int32); r=None if rate is None else np.full(len(stim),float(rate)); es,ei=(None,None) if events is None else (np.asarray(x,np.int32) for x in events); c=np.zeros((trials,s.N),np.int32); n=np.zeros(trials,np.int64); a=np.zeros((trials,max(record,1)),np.int32); b=np.zeros_like(a)
        s.lif.lif_run(C.c_int32(s.N),_p(s.ptr),_p(s.post),_p(s.w),C.byref(s.p),C.c_int32(len(stim)),_p(stim),_p(r),C.c_int64(0 if es is None else len(es)),_p(es),_p(ei),None,C.c_int32(trials),C.c_uint64(sd),C.c_int32(s.th),_p(c),C.c_int64(record),_p(a),_p(b),_p(n)); assert not record or n.max()<=record
        return (c,[(a[t,:n[t]],b[t,:n[t]]) for t in range(trials)]) if record else c
    def others(s,c,task): m=np.ones(s.N,bool); m[s.stim[task]]=0; return (c[:,m]>=1).sum(1)                   # active neurons per trial; more than 2,000 counts as runaway activity
    def order(s,task,o): return np.random.default_rng(seed('onebyone',task,o)).permutation(s.active[task])   # random order number o, the same for every part
