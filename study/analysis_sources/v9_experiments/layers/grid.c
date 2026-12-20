/* Exact summation of binary64 probabilities, phase as u8 numerator / 256. */
#include "../../03_Deneyler/D25/phase.c"
API int grid_spikes(int N,int T,const double *p,const B *u,B *z){
 if(T>100||T<1)return 1;
 for(int n=0;n<N;n++){
    Fixed f[100]; B w[100]; int prev=0;
    if(generate(T,p+n*T,f,w))return 2;
    for(int t=0;t<T;t++){
        int c=w[t]+((f[t].a[16]>>42)+u[n]>=256);
        if(c<prev||c>prev+1)return 3;
        z[n*T+t]=c-prev;
        prev=c;
    }
 }
 return 0;
}
