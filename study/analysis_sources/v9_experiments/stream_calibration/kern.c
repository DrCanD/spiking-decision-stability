#include <immintrin.h>
#include <stdint.h>
#ifdef _WIN32
#define EX __declspec(dllexport)
#else
#define EX
#endif
/* Float64 reference. Data shape [B,T,H], phases [B,M,H], output [B,M,T,H]. */
EX double events(int b, int m, int t, int h, const double *P, const double *u, double *z, double *cnt){
    if(h%4)return -1;
    __m256d gmin=_mm256_set1_pd(1.),emin=_mm256_set1_pd(1.),emax=_mm256_setzero_pd();
    for(int i=0;i<b;i++)for(int k=0;k<m;k++){
        int run=i*m+k;
        __m256d total=_mm256_setzero_pd();
        for(int j=0;j<h;j+=4){
            __m256d off=_mm256_loadu_pd(u+run*h+j), prev=_mm256_setzero_pd();
            for(int r=0;r<t;r++){
                __m256d v=_mm256_add_pd(off,_mm256_loadu_pd(P+(i*t+r)*h+j));
                __m256d cur=_mm256_floor_pd(v);
                __m256d bit=_mm256_sub_pd(cur,prev);
                __m256d gap=_mm256_sub_pd(v,_mm256_round_pd(v,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));
                gap=_mm256_andnot_pd(_mm256_set1_pd(-0.),gap);
                gmin=_mm256_min_pd(gmin,gap);
                emin=_mm256_min_pd(emin,bit);emax=_mm256_max_pd(emax,bit);
                _mm256_storeu_pd(z+(run*t+r)*h+j,bit);
                prev=cur;
            }
            total=_mm256_add_pd(total,prev);
        }
        double totals[4];_mm256_storeu_pd(totals,total);cnt[run]=totals[0]+totals[1]+totals[2]+totals[3];
    }
    if(_mm256_movemask_pd(_mm256_cmp_pd(emin,_mm256_setzero_pd(),_CMP_LT_OQ)) ||
       _mm256_movemask_pd(_mm256_cmp_pd(emax,_mm256_set1_pd(1.),_CMP_GT_OQ)))return -2.;
    double gaps[4];_mm256_storeu_pd(gaps,gmin);double ans=1.;
    for(int i=0;i<4;i++)if(gaps[i]<ans)ans=gaps[i];
    return ans;
}

