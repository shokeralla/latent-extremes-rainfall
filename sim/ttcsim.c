/* ttcsim.c -- Monte Carlo study of tail triple collocation (K = 4 products).
 *
 * Per replicate: simulate n_sites x n_seasons x m days, estimate chi_kl(u) by within-site
 * empirical exceedances, transform d = {2 Phi^{-1}(1 - chi/2)}^2, fit v >= 0 by GLS with a
 * season-block bootstrap covariance, compute J, a recentred bootstrap p-value for J
 * (Hall & Horowitz 1996), and percentile intervals for sigma = sqrt(v).
 *
 * Usage: ttcsim scen R B seasons days sites u seed rerank phi rho_space hetero > out.csv
 *   scen: 1 indep Gaussian, 2 pair(1,2) corr 0.5, 3 equal-loading common factor,
 *         4 additive with v1<0, 5 near-zero sigma1, 6 sigma1 = 0 exactly, 8 Laplace errors, 9 Gumbel signal
 *   rerank: 1 recompute marginal thresholds in each bootstrap sample, 0 fixed ranks
 *   phi: AR(1) coefficient of the signal's Gaussian copula within a season
 *   rho_space: correlation of the signal across sites on the same day
 *   hetero: 1 multiplies the error scales by site factors 0.6..1.6
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define K 4
#define P 6
static const int PK[P] = {0,0,0,1,1,2}, PL[P] = {1,2,3,2,3,3};

/* ---------- RNG: xoshiro256+ ---------- */
static unsigned long long s[4];
static inline unsigned long long rotl(unsigned long long x, int k){return (x<<k)|(x>>(64-k));}
static unsigned long long nxt(void){unsigned long long r=s[0]+s[3],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;}
static double unif(void){return ((nxt()>>11)+0.5)*(1.0/9007199254740992.0);}
static double gauss(void){static int h=0;static double g2;if(h){h=0;return g2;}double u1=unif(),u2=unif(),r=sqrt(-2*log(u1));g2=r*sin(2*M_PI*u2);h=1;return r*cos(2*M_PI*u2);}
static double laplace(double b){double u=unif()-0.5;return -b*(u<0?-1:1)*log(1-2*fabs(u));}
static void seed(unsigned long long x){for(int i=0;i<4;i++){x+=0x9E3779B97F4A7C15ULL;unsigned long long z=x;z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;s[i]=z^(z>>31);}}

/* ---------- normal quantile (Acklam) ---------- */
static double qnorm(double p){
  static const double a[6]={-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00};
  static const double b[5]={-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,6.680131188771972e+01,-1.328068155288572e+01};
  static const double c[6]={-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,-2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00};
  static const double d[4]={7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,3.754408661907416e+00};
  double q,r,x;
  if(p<0.02425){q=sqrt(-2*log(p));x=(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);}
  else if(p>1-0.02425){q=sqrt(-2*log(1-p));x=-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);}
  else{q=p-0.5;r=q*q;x=(((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);}
  /* one Newton step */
  double e=0.5*erfc(-x/M_SQRT2)-p; double uu=e*sqrt(2*M_PI)*exp(x*x/2); return x-uu/(1+x*uu/2);
}

/* ---------- quickselect ---------- */
static double kth(double *a,int n,int k){int l=0,r=n-1;while(l<r){double x=a[(l+r)/2];int i=l,j=r;while(i<=j){while(a[i]<x)i++;while(a[j]>x)j--;if(i<=j){double t=a[i];a[i]=a[j];a[j]=t;i++;j--;}}if(k<=j)r=j;else if(k>=i)l=i;else break;}return a[k];}

/* ---------- small linear algebra ---------- */
static int chol(double *A,int n){for(int j=0;j<n;j++){double s0=A[j*n+j];for(int k=0;k<j;k++)s0-=A[j*n+k]*A[j*n+k];if(s0<=0)return 0;A[j*n+j]=sqrt(s0);for(int i=j+1;i<n;i++){double t=A[i*n+j];for(int k=0;k<j;k++)t-=A[i*n+k]*A[j*n+k];A[i*n+j]=t/A[j*n+j];}for(int i=0;i<j;i++)A[i*n+j]=0;}return 1;}
static void inv_spd(const double *A,double *Ai,int n){double L[36];memcpy(L,A,sizeof(double)*n*n);if(!chol(L,n)){for(int i=0;i<n*n;i++)Ai[i]=0;for(int i=0;i<n;i++)Ai[i*n+i]=1/A[i*n+i];return;}
  double Li[36]={0};for(int i=0;i<n;i++){Li[i*n+i]=1/L[i*n+i];for(int j=0;j<i;j++){double t=0;for(int k=j;k<i;k++)t-=L[i*n+k]*Li[k*n+j];Li[i*n+j]=t/L[i*n+i];}}
  for(int i=0;i<n;i++)for(int j=0;j<n;j++){double t=0;for(int k=0;k<n;k++)t+=Li[k*n+i]*Li[k*n+j];Ai[i*n+j]=t;}}
static int solve(double *M,double *b,int n){ /* Gaussian elimination, M n x n */
  for(int c=0;c<n;c++){int p=c;for(int r=c+1;r<n;r++)if(fabs(M[r*n+c])>fabs(M[p*n+c]))p=r;if(fabs(M[p*n+c])<1e-14)return 0;
    if(p!=c){for(int k=0;k<n;k++){double t=M[c*n+k];M[c*n+k]=M[p*n+k];M[p*n+k]=t;}double t=b[c];b[c]=b[p];b[p]=t;}
    for(int r=c+1;r<n;r++){double f=M[r*n+c]/M[c*n+c];for(int k=c;k<n;k++)M[r*n+k]-=f*M[c*n+k];b[r]-=f*b[c];}}
  for(int c=n-1;c>=0;c--){double t=b[c];for(int k=c+1;k<n;k++)t-=M[c*n+k]*b[k];b[c]=t/M[c*n+c];}return 1;}
static double A_[P][K];
/* non-negative GLS by active-set enumeration; returns objective, v in out */
static double nngls(const double *d,const double *Wi,double *v){
  double best=1e300;double vb[K]={0};
  for(int mask=0;mask<(1<<K);mask++){int idx[K],m=0;for(int k=0;k<K;k++)if(mask>>k&1)idx[m++]=k;
    double vv[K]={0};
    if(m>0){double M[16],b[4];for(int a=0;a<m;a++){b[a]=0;for(int i=0;i<P;i++)for(int j=0;j<P;j++)b[a]+=A_[i][idx[a]]*Wi[i*P+j]*d[j];
        for(int c=0;c<m;c++){double t=0;for(int i=0;i<P;i++)for(int j=0;j<P;j++)t+=A_[i][idx[a]]*Wi[i*P+j]*A_[j][idx[c]];M[a*m+c]=t;}}
      if(!solve(M,b,m))continue;int ok=1;for(int a=0;a<m;a++){if(b[a]<0){ok=0;break;}vv[idx[a]]=b[a];}if(!ok)continue;}
    double r[P],obj=0;for(int i=0;i<P;i++){r[i]=d[i];for(int k=0;k<K;k++)r[i]-=A_[i][k]*vv[k];}
    for(int i=0;i<P;i++)for(int j=0;j<P;j++)obj+=r[i]*Wi[i*P+j]*r[j];
    if(obj<best){best=obj;memcpy(vb,vv,sizeof vb);}}
  memcpy(v,vb,sizeof vb);return best;}

/* ---------- globals for data ---------- */
static int NS,NSEA,M,NSITE,RERANK; static double U;
static double *X;      /* [site][obs][K], obs = season*M + day */
static double *Ufix;   /* fixed within-site ranks / (n+1) */
static double *buf;

static void dvec(const int *seas,double *d){ /* seas: list of NSEA season indices (bootstrap), or NULL */
  long nobs=(long)NSEA*M; long cnt_k[P]={0},cnt_j[P]={0};
  for(int st=0;st<NSITE;st++){
    double thr[K];
    if(RERANK){for(int k=0;k<K;k++){long c=0;for(int a=0;a<NSEA;a++){int ss=seas?seas[a]:a;for(int t=0;t<M;t++)buf[c++]=X[((long)st*NSEA*M+(long)ss*M+t)*K+k];}
        long kk=(long)ceil(U*nobs)-1;if(kk<0)kk=0;thr[k]=kth(buf,nobs,kk);}}
    for(int a=0;a<NSEA;a++){int ss=seas?seas[a]:a;for(int t=0;t<M;t++){long o=(long)st*NSEA*M+(long)ss*M+t;int e[K];
        for(int k=0;k<K;k++)e[k]=RERANK? (X[o*K+k]>thr[k]) : (Ufix[o*K+k]>U);
        for(int p=0;p<P;p++){if(e[PK[p]]){cnt_k[p]++;if(e[PL[p]])cnt_j[p]++;}}}}}
  for(int p=0;p<P;p++){double chi=cnt_k[p]? (double)cnt_j[p]/cnt_k[p] : 0; double fl=0.5/(cnt_k[p]+1.0); if(chi<fl)chi=fl; if(chi>1-fl)chi=1-fl;double q=qnorm(1-chi/2);d[p]=4*q*q;}
}

static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
static void rank_fixed(void){long n=(long)NSEA*M;double *tmp=malloc(sizeof(double)*n*2);
  for(int st=0;st<NSITE;st++)for(int k=0;k<K;k++){for(long o=0;o<n;o++){tmp[2*o]=X[((long)st*n+o)*K+k];tmp[2*o+1]=o;}
    qsort(tmp,n,2*sizeof(double),cmpd);for(long r=0;r<n;r++){long o=(long)tmp[2*r+1];Ufix[((long)st*n+o)*K+k]=(r+1.0)/(n+1.0);}}free(tmp);}

int main(int argc,char**argv){
  if(argc<13){fprintf(stderr,"usage\n");return 1;}
  int scen=atoi(argv[1]),R=atoi(argv[2]),B=atoi(argv[3]);NSEA=atoi(argv[4]);M=atoi(argv[5]);NSITE=atoi(argv[6]);U=atof(argv[7]);
  seed(strtoull(argv[8],0,10));RERANK=atoi(argv[9]);double phi=atof(argv[10]),rhos=atof(argv[11]);int het=atoi(argv[12]);
  for(int p=0;p<P;p++){for(int k=0;k<K;k++)A_[p][k]=0;A_[p][PK[p]]=1;A_[p][PL[p]]=1;}
  const double alpha=3.0; double sig[K]={0.8,1.2,1.6,2.0};
  if(scen==5){sig[0]=0.1;}
  if(scen==6){sig[0]=0.0;}
  if(scen==8){sig[0]=0.5;sig[1]=0.7;sig[2]=0.9;sig[3]=1.1;}
  /* error covariance on the tail scale X_k = alpha*log W_k (b_k = 1) */
  double Sg[16]={0};for(int k=0;k<K;k++)Sg[k*4+k]=sig[k]*sig[k];
  if(scen==2){Sg[1]=Sg[4]=0.5*sig[0]*sig[1];}
  if(scen==3){for(int i=0;i<K;i++)for(int j=0;j<K;j++)Sg[i*4+j]+=1.0;}       /* common factor, unit variance, equal loadings */
  if(scen==4){double v[K]={-0.2,1,1,1};for(int i=0;i<K;i++)for(int j=0;j<K;j++)Sg[i*4+j]=(i==j?v[i]:0)+1.0;} /* diag(v)+11' */
  double Lc[16];memcpy(Lc,Sg,sizeof Lc);if(scen==6){memset(Lc,0,sizeof Lc);for(int k=0;k<K;k++)Lc[k*4+k]=sig[k];}
  else if(scen!=8&&scen!=9&&!chol(Lc,4)){fprintf(stderr,"Sigma not PD\n");return 1;}
  double hf[6]={0.6,0.8,1.0,1.2,1.4,1.6};
  long n=(long)NSEA*M;
  X=malloc(sizeof(double)*NSITE*n*K);Ufix=malloc(sizeof(double)*NSITE*n*K);buf=malloc(sizeof(double)*n);
  double *g=malloc(sizeof(double)*NSITE);
  double *DB=malloc(sizeof(double)*B*P);int *seas=malloc(sizeof(int)*NSEA);
  printf("rep,s1,s2,s3,s4,lo1,lo2,lo3,lo4,hi1,hi2,hi3,hi4,J,pboot,d1,d2,d3,d4,d5,d6\n");
  for(int rep=0;rep<R;rep++){
    for(int a=0;a<NSEA;a++){double c=gauss();for(int st=0;st<NSITE;st++)g[st]=gauss();
      for(int t=0;t<M;t++){
        double cn=gauss(); if(t>0)c=phi*c+sqrt(1-phi*phi)*cn; else c=c;  /* common AR(1) driver */
        for(int st=0;st<NSITE;st++){
          double e=gauss(); double gs=(NSITE>1)? sqrt(rhos)*c+sqrt(1-rhos)*e : c;
          double lz;
          if(scen==9) lz=gs; else {double uu=0.5*erfc(-gs/M_SQRT2); if(uu<1e-300)uu=1e-300; if(uu>1-1e-16)uu=1-1e-16; lz=-(1.0/alpha)*log(-log(uu));}
          double f=het? hf[st%6]:1.0; double xk[K],z[K];
          if(scen==9){double sd[K]={0.4,0.6,0.8,1.0};for(int k=0;k<K;k++)xk[k]=sd[k]*gauss()*f;}
          else if(scen==8){for(int k=0;k<K;k++)xk[k]=laplace(sig[k]*f/sqrt(2.0))/alpha;}
          else{for(int k=0;k<K;k++)z[k]=gauss();for(int k=0;k<K;k++){double t2=0;for(int j=0;j<=k;j++)t2+=Lc[k*4+j]*z[j];xk[k]=t2*f/alpha;}}
          long o=(long)st*n+(long)a*M+t;for(int k=0;k<K;k++)X[o*K+k]=lz+xk[k];
        }}}
    /* note: with NSITE==1 the signal copula is the AR(1) driver itself */
    if(!RERANK)rank_fixed();
    double d[P];dvec(NULL,d);
    for(int b=0;b<B;b++){for(int a=0;a<NSEA;a++)seas[a]=(int)(unif()*NSEA);dvec(seas,DB+b*P);}
    double mu[P]={0},Om[36]={0},Wi[36];for(int b=0;b<B;b++)for(int i=0;i<P;i++)mu[i]+=DB[b*P+i]/B;
    for(int b=0;b<B;b++)for(int i=0;i<P;i++)for(int j=0;j<P;j++)Om[i*P+j]+=(DB[b*P+i]-mu[i])*(DB[b*P+j]-mu[j])/(B-1);
    for(int i=0;i<P;i++)Om[i*P+i]+=1e-9;inv_spd(Om,Wi,P);
    double v[K];double J=nngls(d,Wi,v);double Av[P];for(int i=0;i<P;i++){Av[i]=0;for(int k=0;k<K;k++)Av[i]+=A_[i][k]*v[k];}
    int ge=0;double *SB=malloc(sizeof(double)*B*K);
    for(int b=0;b<B;b++){double vs[K],dc[P];nngls(DB+b*P,Wi,vs);for(int k=0;k<K;k++)SB[b*K+k]=sqrt(vs[k]);
      for(int i=0;i<P;i++)dc[i]=DB[b*P+i]-d[i]+Av[i];double vc[K];double Jc=nngls(dc,Wi,vc);if(Jc>=J)ge++;}
    double lo[K],hi[K];double *col=malloc(sizeof(double)*B);
    for(int k=0;k<K;k++){for(int b=0;b<B;b++)col[b]=SB[b*K+k];qsort(col,B,sizeof(double),cmpd);lo[k]=col[(int)floor(0.025*(B+1))-1];hi[k]=col[(int)ceil(0.975*(B+1))-1];}
    free(col);free(SB);
    printf("%d",rep);for(int k=0;k<K;k++)printf(",%.5f",sqrt(v[k]));for(int k=0;k<K;k++)printf(",%.5f",lo[k]);for(int k=0;k<K;k++)printf(",%.5f",hi[k]);
    printf(",%.5f,%.5f",J,(1.0+ge)/(B+1.0));for(int i=0;i<P;i++)printf(",%.5f",d[i]);printf("\n");fflush(stdout);
  }
  return 0;}
