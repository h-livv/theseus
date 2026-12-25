// Event-driven simulator of the Shiu et al. 2024 LIF model, matching Brian2's step order:
//   state update -> threshold -> synapses (and external kicks) -> reset.
// Between inputs a neuron follows a closed-form solution, so only neurons that receive
// input or could still reach threshold are touched. Units: mV relative to rest, steps of dt.
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>
struct Rng{ uint64_t s; uint64_t next(){ uint64_t z=(s+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31);} 
  double u(){ return ((next()>>11)+0.5)*(1.0/9007199254740992.0);} };
struct P{ double dt,tm,tau,vth,kick; int32_t rfc,delay,steps; };
extern "C" {
// Stimulus: either Poisson (rate per stimulated neuron) or fixed events (ev_step sorted, ev_id).
// counts: trials x N spike counts. Spikes optionally recorded for each trial up to cap.
int64_t lif_run(int32_t N,const int64_t*ptr,const int32_t*post,const float*w,const P*p,
  int32_t ns,const int32_t*stim,const double*rate,int64_t nev,const int32_t*ev_step,const int32_t*ev_id,
  const uint8_t*silent,int32_t trials,uint64_t seed,int32_t nth,int32_t*counts,
  int64_t cap,int32_t*sp_step,int32_t*sp_id,int64_t*nsp){
 const double em=exp(-p->dt/p->tm),eg=exp(-p->dt/p->tau),k=p->tau/(p->tm-p->tau);
 const int T=p->steps; std::vector<double> EM(T+2),EG(T+2);
 for(int i=0;i<T+2;i++){EM[i]=exp(-i*p->dt/p->tm);EG[i]=exp(-i*p->dt/p->tau);}
 double cmax=0; for(int i=0;i<T+2;i++) cmax=std::max(cmax,k*(EM[i]-EG[i])); cmax*=1.0000001;
 int64_t total=0;
 #pragma omp parallel for schedule(dynamic,1) num_threads(nth) reduction(+:total)
 for(int tr=0;tr<trials;tr++){
  std::vector<double> u(N,0.),g(N,0.); std::vector<int32_t> last(N,0),ls(N,-1000000),rf(N,p->rfc); std::vector<uint8_t> hot(N,0);
  std::vector<int32_t> H; std::vector<std::vector<int32_t>> ring(p->delay+1); 
  for(int i=0;i<ns;i++) rf[stim[i]]=0;
  Rng r{seed*1000003ULL+(uint64_t)tr*7919ULL+17ULL}; r.next();
  std::vector<int32_t> nxt(ns,T+1);
  auto gap=[&](double hz)->int32_t{ double q=hz*p->dt*1e-3; if(q<=0) return T+1; if(q>=1) return 1; double x=floor(log(r.u())/log1p(-q)); return x>T?T+1:(int32_t)x+1; };
  if(rate) for(int i=0;i<ns;i++) nxt[i]=gap(rate[i])-1;
  int64_t e=0,rec=0; int32_t*C=counts+(int64_t)tr*N;
  auto adv=[&](int j,int m){ int d=m-last[j]; if(d>0){ if(u[j]!=0||g[j]!=0){ u[j]=u[j]*EM[d]+g[j]*k*(EM[d]-EG[d]); g[j]*=EG[d]; } last[j]=m; } };
  auto chk=[&](int j){ if(!hot[j] && std::max(u[j],0.)+std::max(g[j],0.)*cmax>p->vth){hot[j]=1;H.push_back(j);} };
  std::vector<int32_t> S;
  for(int m=0;m<T;m++){
   S.clear(); size_t o=0;
   for(size_t a=0;a<H.size();a++){ int j=H[a]; adv(j,m);
     if(u[j]>p->vth){ S.push_back(j); ls[j]=m; hot[j]=0; }
     else if(std::max(u[j],0.)+std::max(g[j],0.)*cmax>p->vth) H[o++]=j; else hot[j]=0; }
   H.resize(o);
   std::sort(S.begin(),S.end());
   auto&D=ring[m%(p->delay+1)];               // spikes emitted at m-delay
   for(int i:D) if(!silent||!silent[i]) for(int64_t q=ptr[i];q<ptr[i+1];q++){ int j=post[q];
       if(m==ls[j]||m-ls[j]<rf[j]) continue; adv(j,m); g[j]+=w[q]; chk(j); }
   D.clear();
   if(rate){ for(int i=0;i<ns;i++) if(nxt[i]==m){ int j=stim[i]; nxt[i]=m+gap(rate[i]); if(m!=ls[j]){adv(j,m);u[j]+=p->kick;chk(j);} } }
   else while(e<nev&&ev_step[e]==m){ int j=ev_id[e++]; if(m!=ls[j]){adv(j,m);u[j]+=p->kick;chk(j);} }
   for(int j:S){ u[j]=g[j]=0; last[j]=m; C[j]++; if(rec<cap){sp_step[tr*cap+rec]=m;sp_id[tr*cap+rec]=j;} rec++; }
   ring[(m+p->delay)%(p->delay+1)]=S;
  }
  if(nsp) nsp[tr]=rec; total+=rec;
 }
 return total; }
}
