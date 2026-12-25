// Brain with any mixture of original and replaced neurons. Original path identical in order to lif.cpp.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
extern "C" void gru_step(int,const float*,const float*,const float*,const float*,float,float,float*);
struct Rng{ uint64_t s; uint64_t next(){ uint64_t z=(s+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31);} double u(){return ((next()>>11)+0.5)*(1.0/9007199254740992.0);} };
struct P{ double dt,tm,tau,vth,kick; int32_t rfc,delay,steps; };
enum{ORIG=0,COPY=1,GRU=2,CLASSIC=3,CONST=4,SILENT=5,PARAM=6,ADAPT=7};
enum{NATIVE=0,CONT=1,RANDOM=2,DETERM=3};
struct Net{ int32_t H,soft; const float*Wi,*bi,*Wh,*bh,*wo; float bo; };           // GRU; CLASSIC uses H,Wi(weights in),bi,wo,bo
struct Q{ int32_t mode; float floor_; float tauf; };
struct alignas(32) St{ double u,g; int32_t last,ls; int16_t rf; uint8_t hot,kd; int32_t pad; };   // one neuron's state in one cache-line half
struct Ev{ int32_t id; float a; };
extern "C" int32_t hybrid_run(int32_t N,const int64_t*ptr,const int32_t*post,const float*w,const P*p,const Q*q,
  int32_t ns,const int32_t*stim,const double*rate,const uint8_t*kind,const float*gain,const float*drop,const float*jit,const float*cst,
  const int32_t*nid,const Net*nets,int32_t nn,int32_t trials,uint64_t seed,int32_t nth,float*counts,int32_t nw,const int32_t*watch,float*wtr,int32_t np,const int32_t*pulse,int32_t pstep){
 const double k=p->tau/(p->tm-p->tau); const int T=p->steps,BIN=(int)lround(1.0/p->dt),NB=T/BIN;
 std::vector<double> EM(T+2),EG(T+2); double cmax=0;
 for(int i=0;i<T+2;i++){EM[i]=exp(-i*p->dt/p->tm);EG[i]=exp(-i*p->dt/p->tau);cmax=std::max(cmax,k*(EM[i]-EG[i]));} cmax*=1.0000001;
 // resting state and resting output of each GRU
 std::vector<std::vector<float>> h0(nn); std::vector<float> y0(nn,0.f);
 auto out=[&](const Net&n,const float*h){ float y=n.bo; for(int c=0;c<n.H;c++) y+=n.wo[c]*h[c]; return n.soft? (float)(log1p(exp((double)y*8))/8):std::max(y,0.f); };
 auto classic=[&](const Net&n,float x){ x/=10; if(n.H==0) return std::max(n.wo[0]*x+n.bo,0.f); float y=n.bo; for(int c=0;c<n.H;c++) y+=n.wo[c]*std::max(n.Wi[c]*x+n.bi[c],0.f); return std::max(y,0.f); };
 bool anyG=false; for(int i=0;i<N;i++) anyG|=kind[i]==GRU;
 for(int m=0;m<nn&&anyG;m++) if(nets[m].Wh){ h0[m].assign(nets[m].H,0.f); for(int t=0;t<400;t++) gru_step(nets[m].H,nets[m].Wi,nets[m].bi,nets[m].Wh,nets[m].bh,0,0,h0[m].data()); y0[m]=out(nets[m],h0[m].data()); if(y0[m]<q->floor_) y0[m]=0; }
 // steady continuous output (constants, leaky units at rest) is delivered as one precomputed drive per bin
 std::vector<float> base(N,0.f); std::vector<double> drive; std::vector<int32_t> dj; bool cont=q->mode==CONT;
 for(int i=0;i<N;i++){ if(kind[i]==CONST) base[i]=cst[i]; else if(kind[i]==GRU) base[i]=y0[nid[i]]; else if(kind[i]==CLASSIC){ float y=classic(nets[nid[i]],0); base[i]=y<q->floor_?0:y; } }
 if(cont){ drive.assign(N,0.); bool any=false; for(int i=0;i<N;i++) if(base[i]>0){any=true; for(int64_t e=ptr[i];e<ptr[i+1];e++) drive[post[e]]+=base[i]*(double)w[e];} if(any) for(int j=0;j<N;j++) if(drive[j]!=0) dj.push_back(j); }
 #pragma omp parallel for schedule(dynamic,1) num_threads(nth)
 for(int tr=0;tr<trials;tr++){
  std::vector<St> X(N); std::vector<uint8_t> awake(N,0); for(int i=0;i<N;i++) X[i]=St{0.,0.,0,-1000000,(int16_t)p->rfc,0,kind[i],0};
  std::vector<float> in(N,0.f),acc; std::vector<int32_t> slot(N,-1),H,A,S,freeS,steady; std::vector<std::vector<float>> hs;
  std::vector<float> filt(N,0.f),bc(N,0.f); std::vector<uint8_t> got(N,0);
  const int RL=1024; std::vector<std::vector<Ev>> ring(RL); std::vector<int32_t> copies;
  for(int i=0;i<ns;i++) X[stim[i]].rf=0;
  Rng r{seed*1000003ULL+(uint64_t)tr*7919ULL+17ULL}; r.next(); Rng r2{seed*7368787ULL+(uint64_t)tr*104729ULL+99ULL}; r2.next();
  if(q->mode==DETERM){ acc.resize(N); for(auto&x:acc) x=r2.u(); }                       // random phase
  for(int i=0;i<N;i++){ if(kind[i]==COPY) copies.push_back(i); if(!cont&&base[i]>0) steady.push_back(i); }
  std::vector<int32_t> nxt(ns,T+1); auto gap=[&](double hz)->int32_t{ double x=hz*p->dt*1e-3; if(x<=0) return T+1; if(x>=1) return 1; x=floor(log(r.u())/log1p(-x)); return x>T?T+1:(int32_t)x+1; };
  for(int i=0;i<ns;i++) nxt[i]=gap(rate[i])-1;
  float*C=counts+(int64_t)tr*N; std::vector<int32_t> wi; if(nw){wi.assign(N,-1); for(int i=0;i<nw;i++) wi[watch[i]]=i;}
  auto note=[&](int i,int b,float y){ C[i]+=y; if(nw&&wi[i]>=0&&b<NB) wtr[((int64_t)tr*nw+wi[i])*NB+b]+=y; };
  const double e1=exp(-p->dt/p->tm),g1=exp(-p->dt/p->tau);
  auto adv=[&](int j,int m){ int d=m-X[j].last; if(d>0){ if(X[j].u!=0||X[j].g!=0){X[j].u=X[j].u*EM[d]+X[j].g*k*(EM[d]-EG[d]);X[j].g*=EG[d];} X[j].last=m; } };
  auto chk=[&](int j){ if(!X[j].hot&&std::max(X[j].u,0.)+std::max(X[j].g,0.)*cmax>p->vth){X[j].hot=1;H.push_back(j);} };
  auto wake=[&](int j){ if(!awake[j]){awake[j]=1;A.push_back(j);} };
  auto send=[&](int m,int i,float a){ ring[m%RL].push_back({i,a}); };
  const int MID=BIN/2;
  // y = non-spiking output for bin b, handed over at the end of that bin
  auto emit=[&](int i,int b,float y,float rest){ if(y<q->floor_) y=0; int s0=b*BIN;
    if(cont){ note(i,b,y); if(y!=rest) send(s0+MID+p->delay,i,y-rest); return; }
    if(q->mode==RANDOM){ if(y>0&&r2.u()<y){ send(s0+(int)(r2.u()*BIN)+p->delay,i,1.f); note(i,b,1);} return; }
    acc[i]+=y; if(acc[i]>=1){ acc[i]-=1; send(s0+MID+p->delay,i,1.f); note(i,b,1);} };
  for(int m=0;m<T;m++){
   if(m&&m%BIN==0){ int b=m/BIN-1; size_t o=0;
     for(size_t a=0;a<A.size();a++){ int j=A[a]; bool stay=false;
       if(kind[j]==GRU){ const Net&n=nets[nid[j]]; const auto&z=h0[nid[j]]; if(slot[j]<0){ if(freeS.empty()){slot[j]=hs.size();hs.push_back(z);} else {slot[j]=freeS.back();freeS.pop_back();hs[slot[j]]=z;} }
         float*h=hs[slot[j]].data(),x=in[j]; gru_step(n.H,n.Wi,n.bi,n.Wh,n.bh,std::max(x,0.f)/10,std::max(-x,0.f)/10,h); emit(j,b,out(n,h),base[j]);
         if(got[j]) stay=true; else { float d=0; for(int c=0;c<n.H;c++) d=std::max(d,std::fabs(h[c]-z[c])); stay=d>1e-3f; if(!stay){freeS.push_back(slot[j]);slot[j]=-1;} } }
       else if(kind[j]==CLASSIC){ if(got[j]) emit(j,b,classic(nets[nid[j]],in[j]),base[j]); }
       else if(kind[j]==ADAPT){ float al=q->tauf>0?exp(-1.f/q->tauf):0.f; filt[j]=filt[j]*al+(1-al)*bc[j]; bc[j]=0; emit(j,b,filt[j],0); stay=filt[j]>1e-4f; }
       in[j]=0; got[j]=0; if(stay) A[o++]=j; else awake[j]=0; }
     A.resize(o);
     for(int i:steady) if(!awake[i]) emit(i,b,base[i],0);
   }
   S.clear(); size_t o=0;
   for(size_t a=0;a<H.size();a++){ int j=H[a]; adv(j,m);
     if(X[j].u>p->vth){S.push_back(j);X[j].ls=m;X[j].hot=0;} else if(std::max(X[j].u,0.)+std::max(X[j].g,0.)*cmax>p->vth) H[o++]=j; else X[j].hot=0; }
   H.resize(o);
   for(int j:copies){ if(m-X[j].ls<X[j].rf) continue; double un=X[j].u*e1+X[j].g*k*(e1-g1); X[j].g*=g1; X[j].u=un; if(un>p->vth){S.push_back(j);X[j].ls=m;} }   // A: separate step-by-step implementation
   std::sort(S.begin(),S.end());
   auto recv=[&](int j,double x){ int kd=X[j].kd; if(kd==CONST||kd==SILENT) return; if(kd==GRU||kd==CLASSIC){ in[j]+=x; got[j]=1; wake(j); return; }
       if(m==X[j].ls||m-X[j].ls<X[j].rf) return; if(kd==COPY){X[j].g+=x;return;} adv(j,m); X[j].g+=kd==PARAM?x*gain[j]:x; chk(j); };
   auto&D=ring[m%RL]; for(auto&e:D) for(int64_t z=ptr[e.id],zE=ptr[e.id+1];z<zE;z++){ __builtin_prefetch(&X[post[std::min(z+12,zE-1)]],1); recv(post[z],(double)e.a*w[z]); } D.clear();
   if(cont&&!dj.empty()&&m>=MID+p->delay&&(m-MID-p->delay)%BIN==0) for(int j:dj) recv(j,drive[j]);
   for(int i=0;i<ns;i++) if(nxt[i]==m){ int j=stim[i]; nxt[i]=m+gap(rate[i]); if(m!=X[j].ls){ if(kind[j]!=COPY){adv(j,m);X[j].u+=p->kick;chk(j);} else X[j].u+=p->kick; } }
   if(np&&m==pstep) for(int i=0;i<np;i++) if(kind[pulse[i]]!=SILENT) send(m+p->delay,pulse[i],1.f);   // pulse: one extra spike from each listed neuron
   for(int j:S){ X[j].u=X[j].g=0; X[j].last=m;
     if(kind[j]==ADAPT){ bc[j]+=1; wake(j); continue; }
     if(kind[j]==PARAM){ int d=p->delay+(jit[j]>0?(int)(r2.u()*jit[j]/p->dt):0); bool lost=drop[j]>0&&r2.u()<drop[j]; if(!lost){send(m+d,j,1.f);note(j,(m+d-p->delay)/BIN,1);}   // logged when it effectively leaves
        if(drop[j]>0&&r2.u()<drop[j]){ int x=(int)(r2.u()*20/p->dt); send(m+p->delay+x,j,1.f); note(j,(m+x)/BIN,1);} continue; }
     note(j,m/BIN,1); if(kind[j]!=SILENT) send(m+p->delay,j,1.f); }
  }
 }
 return 0; }
