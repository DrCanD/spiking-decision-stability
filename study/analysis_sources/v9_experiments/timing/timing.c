/* Frozen binary64 point data. Reuse D25's dyadic prefix and replay routines. */
#include "../../03_Deneyler/D25/phase.c"
typedef long long I;
/* Each neuron retains its own count at phase 1/2. Prefix thresholds at
   1-frac(x[t]) belong to the post-jump cell. We start at its first legal
   phase and scan only jumps inside the legal interval, grouping ties.
   val, end, low are pairwise minima, endpoint bounds and relaxation bounds.
   code is the first minimizing breakpoint against each rival. */
API int fixed_count(int N,int H,int T,int C,const double *p,const I *G,const I *d,
                    const I *bias,const int *w,I *val,I *end,I *low,B *code){
 if(T>100||C>64||C<2||T<=0)return 2;
 const Fixed zero={{0}};
 for(int n=0;n<N;n++){
  int c=w[n];if(c<0||c>=C)return 2;
  I *r=val+n*C,*e=end+n*C,*b=low+n*C;
  I base[64]={0};
  for(int j=0;j<C;j++){base[j]=bias[j];r[j]=0;e[j]=0;b[j]=0;}
  for(int i=0;i<H;i++){
   Fixed f[100];B whole[100],ord[100];int L=0;
   if(generate(T,p+(n*H+i)*T,f,whole))return 1;
   int up=f[T-1].a[16]>>49; /* terminal count at 1/2 rounds up, including equality */
   B *a=code+(n*H+i)*C;
   for(int j=0;j<C;j++)a[j]=up?T:0;
   int prev=0;
   for(int t=0;t<T;t++){
    int rel=cmp(f+t,f+T-1);
    int start=whole[t]+(up && rel>=0);
    if(start==prev+1){
     const I *g=G+(i*T+t)*C;
     for(int j=0;j<C;j++)base[j]+=g[j];
    } else if(start!=prev)return 3;
    prev=start;
    if(up ? (rel<0 && cmp(f+t,&zero)>0) : rel>0)ord[L++]=t;
   }
   for(int gap=57;gap;gap=gap==57?23:gap==23?10:gap==10?4:gap==4?1:0){
    for(int t=gap;t<L;t++){
     int k=t,x=ord[t];
     while(k>=gap && cmp(f+x,f+ord[k-gap])>0){ord[k]=ord[k-gap];k-=gap;}
     ord[k]=x;
    }
   }
   I v[64]={0},m[64]={0};
   for(int l=0;l<L;l++){
    int t=ord[l];
    const I *h=d+(i*T+t)*C;
    for(int j=0;j<C;j++){
     I inc=h[c]-h[j];v[j]+=inc;b[j]+=(inc<0?inc:0);
    }
    if(l+1<L && !cmp(f+t,f+ord[l+1]))continue;
    for(int j=0;j<C;j++)if(v[j]<m[j]){m[j]=v[j];a[j]=t+1;}
   }
   for(int j=0;j<C;j++){r[j]+=m[j];e[j]+=v[j]<0?v[j]:0;}
  }
  for(int j=0;j<C;j++){
   I x=base[c]-base[j];r[j]+=x;e[j]+=x;b[j]+=x;
  }
 }
 return 0;
}
/* Replay from prefix codes via D25's independent reconstruction. Sum every
   active term with scaled integer coefficients and check terminal counts. */
API int verify(int N,int H,int T,int C,const B *z,const B *center,const I *G,
               const I *bias,I *rep,I *orig,int *changed){
 for(int n=0;n<N;n++){
  I *r=rep+n*C,*s=orig+n*C;
  for(int j=0;j<C;j++)r[j]=s[j]=bias[j];
  int diff=0,total=0,neurons=0;
  for(int i=0;i<H;i++){
   int count=0,old=0,moved=0;
   for(int t=0;t<T;t++){
    int q=(n*H+i)*T+t;
    const I *g=G+(i*T+t)*C;
    if(z[q]){count++;for(int j=0;j<C;j++)r[j]+=g[j];}
    if(center[q]){old++;for(int j=0;j<C;j++)s[j]+=g[j];}
    if(z[q]!=center[q])moved++;
   }
   if(count!=old || moved%2)return 4;
   diff+=moved/2;total+=count;neurons+=moved>0;
  }
  changed[3*n]=diff;changed[3*n+1]=total;changed[3*n+2]=neurons;
 }
 return 0;
}
