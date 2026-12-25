// Lempel-Ziv (1976) complexity: how many different patterns are needed to spell out a string (Kaspar & Schuster 1987).
#include <cstdint>
#include <algorithm>
extern "C" int64_t lz76(const uint8_t*s,int64_t n){ if(n<2) return n; int64_t i=0,k=1,l=1,c=1,kmax=1; while(true){ if(s[i+k-1]==s[l+k-1]){ k++; if(l+k>n){c++;break;} } else { kmax=std::max(k,kmax); i++; if(i==l){ c++; l+=kmax; if(l+1>n) break; i=0;k=1;kmax=1; } else k=1; } } return c; }
