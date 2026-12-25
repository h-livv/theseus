"""How the AI neuron was made: record what the model's neurons receive and send, then train one small recurrent network to imitate them.
Trained on sugar (50, 100, 200 Hz), one group of touch neurons (100, 200 Hz) and the Ir94e taste neurons (150 Hz). Never on water or bitter.
usage: python train.py [steps]     Needs requirements-train.txt; uses the GPU if there is one. Writes data/ai_neuron_new.npz and leaves the published neuron alone.
On the machine used for the figures (RTX 4050 laptop GPU, torch 2.16.0) this gives exactly the published weights; other hardware may differ slightly."""
import sys,numpy as np,scipy.sparse as sp,torch,torch.nn as nn
from flybrain import Brain,DATA,I
INPUTS=[('sugar',50),('sugar',100),('sugar',200),('JON_CE',100),('JON_CE',200),('Ir94e',150)]; H,T,W=32,1000,200
def record(B,trials=8,n_active=250,n_silent=80):
    """Input (mV) and output spikes of neurons in the original brain, in 1 ms steps: up to 250 active and 80 silent ones per trial."""
    M=sp.csr_matrix((B.syn*.275,B.post,B.ptr),shape=(B.N,B.N)).T.tocsr().astype(np.float32); g=np.random.default_rng(0); X,Y=[],[]
    for k,(name,hz) in enumerate(INPUTS):
        s=np.array([B.idx[i] for i in I['groups'][name]]); c,S=B.plain(s,rate=hz,trials=trials,sd=1000+k,record=60000)
        for t,(st,i) in enumerate(S):
            one=np.ones(len(i),np.float32); inp=M@sp.csr_matrix((one,(i,np.minimum((st+18)//10,T))),shape=(B.N,T+1)); out=sp.csr_matrix((one,(i,st//10)),shape=(B.N,T)); tot=np.asarray(abs(inp).sum(1)).ravel(); ok=np.ones(B.N,bool); ok[s]=0      # a spike arrives 1.8 ms later
            q=np.r_[g.permutation(np.flatnonzero((c[t]>0)&ok))[:n_active],g.permutation(np.flatnonzero((c[t]==0)&ok&(tot>20)))[:n_silent]]; X.append(inp[q][:,:T].toarray()); Y.append(out[q].toarray().astype(np.uint8))
    return np.concatenate(X).astype(np.float32),np.concatenate(Y)
class Neuron(nn.Module):
    """Input: excitation and inhibition in each ms. Output: expected spikes in that ms."""
    def __init__(s): super().__init__(); s.g=nn.GRU(2,H,batch_first=True); s.o=nn.Linear(H,1); nn.init.constant_(s.o.bias,.05)
    def forward(s,x):
        o,h=s.g(torch.zeros(1,400,2,device=x.device)); s.drift=((o[0,-1]-o[0,200])**2).sum()                # start from rest; rest must be stable
        h,_=s.g(torch.stack([x.clamp(min=0)/10,(-x).clamp(min=0)/10],-1),h.expand(1,len(x),H).contiguous()); return torch.relu(s.o(h)[...,0])
def felt(y,tau=5.):
    """What a downstream neuron feels: the output passed through the 5 ms synapse."""
    a=torch.exp(torch.tensor(-1/tau)).item(); n=int(8*tau); k=(a**torch.arange(n,device=y.device,dtype=y.dtype)).flip(0)[None,None]; return nn.functional.conv1d(nn.functional.pad(y[:,None],(n-1,0)),k)[:,0]
def train(X,Y,steps):
    D='cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(0); x=torch.tensor(X).to(D); y=torch.tensor(Y).to(D).float(); u=Neuron().to(D); opt=torch.optim.Adam(u.parameters(),6e-3)
    for n in range(steps):
        for p in opt.param_groups: p['lr']=6e-3*(1-n/steps)**1.5+1e-5
        i=torch.randint(len(y),(1024,),device=D); s=int(torch.randint(0,T-W,(1,)))
        if torch.rand(1)<.3: s=0
        p,q=u(x[i,s:s+W]),y[i,s:s+W]; m=40 if s else 0; loss=((felt(p)-felt(q))[:,m:]**2).mean()+200*((p-q)[:,m:].mean(1)**2).mean()+u.drift
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(u.parameters(),1.); opt.step()
        if n%500==499: print(f'step {n+1} of {steps}, error {loss.item():.4f}',flush=True)
    d={k:v.detach().cpu().numpy().astype(np.float32) for k,v in u.state_dict().items()}; return dict(Wi=d['g.weight_ih_l0'].T.ravel(),bi=d['g.bias_ih_l0'],Wh=d['g.weight_hh_l0'].T.ravel(),bh=d['g.bias_hh_l0'],wo=d['o.weight'].ravel(),bo=float(d['o.bias'][0]),H=H)
if __name__=='__main__': X,Y=record(Brain()); print(len(X),'recordings of 1 second'); np.savez(DATA/'ai_neuron_new.npz',**train(X,Y,int(sys.argv[1]) if len(sys.argv)>1 else 6000)); print('written to data/ai_neuron_new.npz; to use it, rename it to ai_neuron.npz')
