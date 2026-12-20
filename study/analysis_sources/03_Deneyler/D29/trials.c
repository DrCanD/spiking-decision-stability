/* Straight binary64 evaluation. Inputs have shapes N,H,T and H,T,C.
   Trial settings have shape N,S,H. Output has shape N,S,C. */
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
API int trials(int N,int H,int T,int C,int S,const double *p,const double *G,
               const double *b,const double *u,double *out) {
    if(N<=0||H<=0||T<=0||T>100||C<=1||S<=0)return 1;
    for(int n=0;n<N;++n) {
        double *dest=out+n*S*C;
        for(int r=0;r<S;++r)
            for(int j=0;j<C;++j)dest[r*C+j]=b[j];
        for(int i=0;i<H;++i) {
            const double *x=p+(n*H+i)*T;
            const double *g=G+i*T*C;
            double P[100],sum=0.;
            for(int t=0;t<T;++t){sum+=x[t];P[t]=sum;}
            for(int r=0;r<S;++r) {
                double v=u[(n*S+r)*H+i];
                double *score=dest+r*C;
                int prev=0;
                for(int t=0;t<T;++t) {
                    int count=(int)(P[t]+v);
                    if(count!=prev) {
                        const double *w=g+t*C;
                        for(int j=0;j<C;++j)score[j]+=w[j];
                        prev=count;
                    }
                }
            }
        }
    }
    return 0;
}
