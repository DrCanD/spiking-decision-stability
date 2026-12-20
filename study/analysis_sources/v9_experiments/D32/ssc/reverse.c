/* A reverse sweep on integer coefficients. Same exact binary64 prefix arithmetic
   as phase.c, independent ordering (merge), start state (ceil), and update sign. */
#include "phase.c"
typedef long long I;
API int reverse(int N,int H,int T,int C,const double *p,const I *G,const I *D,const I *b,
                const int *w,I *r,const B *codes,I *witness,int grid){
 if(T>100||C>64||T<=0)return 2;
 for(int n=0;n<N;n++){
  int c=w[n]; I *a=r+n*C,*rep=witness+n*C;
  if(c<0 || c>=C)return 2;
  for(int j=0;j<C;j++){a[j]=b[c]-b[j];rep[j]=b[j];}
  for(int i=0;i<H;i++){
   Fixed f[100],zero={{0}}; B whole[100],ord[100],buf[100];int L=0;
   if(generate(T,p+(n*H+i)*T,f,whole))return 1;
   int prev=0,last=0; int cut=(int)codes[n*H+i]-1;
   if(cut>=T&&!grid)return 3;
   for(int t=0;t<T;t++){
    if(grid){
      U v=f[t].a[16]>>42;
      f[t]=zero;f[t].a[16]=v<<42;
    }
    int jump=cmp(f+t,&zero)>0;
    int upper=whole[t]+jump;
    int step=grid ? (int)((f[t].a[16]>>42)+cut+1>=256) : (cut>=0 && cmp(f+t,f+cut)>=0);
    int hit=whole[t]+step;
    const I *g=G+(i*T+t)*C;
    if(upper==prev+1)for(int j=0;j<C;j++)a[j]+=g[c]-g[j];
    else if(upper!=prev)return 4;
    if(hit==last+1)for(int j=0;j<C;j++)rep[j]+=g[j];
    else if(hit!=last)return 4;
    prev=upper;last=hit;
    if(jump)ord[L++]=t;
   }
   for(int stride=1;stride<L;stride*=2){
    for(int start=0;start<L;start+=2*stride){
     int mid=start+stride,end=mid+stride;
     if(mid>L)mid=L;if(end>L)end=L;
     int x=start,y=mid;
     for(int k=start;k<end;k++)
       buf[k]=(y>=end||(x<mid && cmp(f+ord[x],f+ord[y])<=0)) ? ord[x++] : ord[y++];
    }
    for(int k=0;k<L;k++)ord[k]=buf[k];
   }
   I v[64]={0},best[64]={0};
   for(int k=0;k<L;k++){
    int t=ord[k];const I *d=D+(i*T+t)*C;
    for(int j=0;j<C;j++)v[j]+=d[j]-d[c];
    if(k+1<L && cmp(f+t,f+ord[k+1])==0)continue;
    for(int j=0;j<C;j++)if(v[j]<best[j])best[j]=v[j];
   }
   for(int j=0;j<C;j++)a[j]+=best[j];
  }
 }
 return 0;
}
