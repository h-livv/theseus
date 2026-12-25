// One shared GRU step for a batch of units (PyTorch nn.GRU equations). Compiled with fast math; the spiking code is not.
#include <cmath>
#include <cstdint>
extern "C" void gru_step(int H,const float*Wi,const float*bi,const float*Wh,const float*bh,float xp,float xn,float*__restrict h){
  // Wi: 3H x 2, Wh: 3H x H stored column-major (gate order r,z,n)
  float a[96],r[32],z[32],n[32]; const int K=3*H;
  #pragma GCC ivdep
  for(int k=0;k<K;k++) a[k]=bi[k]+Wi[k]*xp+Wi[K+k]*xn;
  float s[96]; for(int k=0;k<K;k++) s[k]=bh[k];
  for(int c=0;c<H;c++){ const float v=h[c],*w=Wh+(int64_t)c*K; for(int k=0;k<K;k++) s[k]+=w[k]*v; }
  for(int k=0;k<H;k++) r[k]=1.f/(1.f+expf(-(a[k]+s[k])));
  for(int k=0;k<H;k++) z[k]=1.f/(1.f+expf(-(a[H+k]+s[H+k])));
  for(int k=0;k<H;k++) n[k]=tanhf(a[2*H+k]+r[k]*s[2*H+k]);
  for(int k=0;k<H;k++) h[k]=(1.f-z[k])*n[k]+z[k]*h[k];
}
