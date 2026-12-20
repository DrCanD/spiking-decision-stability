/* Independent final-layer phases. Exact breakpoint order for every binary64 p in [0,1].
   Fraction bits, little endian, in units of 2^-1074. Last limb stores floor in upper 14 bits.
   Counts and selected breakpoints fit into bytes since T<=100. */
typedef unsigned long long U;
typedef unsigned char B;
typedef struct { U a[17]; } Fixed;
typedef union {double x; U u;} Bits;
#define MASK ((1ULL<<50)-1)
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
static inline int cmp(const Fixed *x,const Fixed *y){
 for(int k=16;k>=0;k--)if(x->a[k]!=y->a[k])return x->a[k]>y->a[k]?1:-1;
 return 0;
}
static inline void add(U *p,U x,int k){
  if(!x)return;
  U s=p[k]+x;p[k]=s;
  if(s<x)while(++p[++k]==0){}
}
static inline int generate(int T,const double *p,Fixed *f,B *whole){
 Fixed sum={{0}};
 for(int t=0;t<T;t++){
  if(!(p[t]>=0 && p[t]<=1))return 1;
  U b=((Bits){.x=p[t]}).u;
  int e=(b>>52)&2047, shift=e?e-1:0, k=shift>>6, offset=shift&63;
  U m=(b&((1ULL<<52)-1))|((U)(e!=0)<<52);
  add(sum.a,m<<offset,k);
  if(offset)add(sum.a,m>>(64-offset),k+1);
  whole[t]=sum.a[16]>>50;
  f[t]=sum; f[t].a[16]&=MASK;
 }
 return 0;
}
static inline double frac(Fixed *x){
 return (double)x->a[16]*0x1p-50+(double)x->a[15]*0x1p-114;
}
API int solve(int N,int H,int T,int C,const double *p,const double *G,const double *d,
              const double *bias,const int *w,double *result,B *code){
 if(T>100||C>64||C<2||T<=0)return 2;
 const Fixed zero={{0}};
 for(int n=0;n<N;n++){
  int c=w[n];if(c<0||c>=C)return 2;
  double *r=result+n*C;
  for(int j=0;j<C;j++) r[j]=bias[c]-bias[j];
  for(int i=0;i<H;i++){
   Fixed f[100]; B whole[100], ord[100];int L=0;
   if(generate(T,p+(n*H+i)*T,f,whole))return 1;
   B *a=code+(n*H+i)*C;
   double v[64]={0},m[64]={0};
   int prev=0;
   for(int t=0;t<T;t++){
    if(whole[t]!=prev){
     const double *g=G+(i*T+t)*C;
     for(int j=0;j<C;j++)r[j]+=g[c]-g[j];
     prev=whole[t];
    }
    if(cmp(f+t,&zero))ord[L++]=t;
   }
   for(int gap=57;gap;gap=gap==57?23:gap==23?10:gap==10?4:gap==4?1:0){
    for(int t=gap;t<L;t++){
     int k=t,x=ord[t];
     while(k>=gap && cmp(f+x,f+ord[k-gap])>0){ord[k]=ord[k-gap];k-=gap;}
     ord[k]=x;
    }
   }
   for(int j=0;j<C;j++)a[j]=0;
   for(int l=0;l<L;l++){
    int t=ord[l];
    const double *h=d+(i*T+t)*C;
    for(int j=0;j<C;j++)v[j]+=h[c]-h[j];
    if(l+1<L && !cmp(f+t,f+ord[l+1]))continue;
    for(int j=0;j<C;j++) if(v[j]<m[j]){m[j]=v[j];a[j]=t+1;}
   }
   for(int j=0;j<C;j++)r[j]+=m[j];
  }
 }
 return 0;
}
/* Exact independent replay. A code is zero or the 1-based prefix that defines
   the included left endpoint; u below is a floating midpoint for display only. */
API int replay(int N,int H,int T,const double *p,const B *code,B *z,B *center,double *u){
 if(T>100||T<=0)return 2;
 for(int n=0;n<N*H;n++){
  Fixed f[100];B whole[100];int cut=code[n]-1;
  if(cut>=T || generate(T,p+n*T,f,whole))return 1;
  double lo=cut<0?0:1-frac(&f[cut]),hi=1;
  int last=0,old=0;
  for(int t=0;t<T;t++){
   int plus=cut>=0 && cmp(f+t,f+cut)>=0;
   int count=whole[t]+plus,half=whole[t]+(f[t].a[16]>>49);
   if(count<last || count>last+1 || half<old || half>old+1)return 3;
   z[n*T+t]=count-last;center[n*T+t]=half-old;
   last=count;old=half;
   if(!plus){double next=1-frac(&f[t]);if(next<hi)hi=next;}
  }
  u[n]=cut<0?0:(lo+hi)*.5;
 }
 return 0;
}
