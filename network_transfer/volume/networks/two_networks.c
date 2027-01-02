/* Two networks of simplified neurons (leaky integrate-and-fire, 4 excitatory : 1 inhibitory), A inside the field and B outside.
   The field does what it does in the detailed neurons: it moves every spike of A, at the ends of its axon, by
   shift * cos(2 pi t / 50 ms). Nothing else in A and nothing in B feels it.
   A gets random background input. B has no input of its own: only the spikes of A (and its own) drive it.
   cc -O3 -march=native -ffast-math two_networks.c -o two_networks -lm                                             */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define NE 4000
#define NI 1000
#define N (NE+NI)
#define DT 0.1
#define RING 1024
static uint64_t s[4];
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(void){uint64_t r=rl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return r;}
static inline double U(void){return (nx()>>11)*0x1.0p-53;}
static double G(void){return sqrt(-2*log(1-U()))*cos(2*M_PI*U());}
static int P(double m){ if(m>30){int k=(int)floor(m+sqrt(m)*G()+.5);return k<0?0:k;} double l=exp(-m),p=U();int k=0;while(p>l){p*=U();k++;}return k;}
typedef struct{int n;int*to;float*d;}Out;                    /* targets and delays (ms) of one neuron */
static float ringE[2][RING][N],ringI[2][RING][N];
static float v[2][N],ge[2][N],gi[2][N];static int ref[2][N];
static Out within[2][N],across[2][NE];
/* every target neuron gets k inputs from the sources [lo,hi) */
static void wire(Out*o,int lo,int hi,int k,double d0,double d1,int axon){
  int n=hi-lo;int*src=malloc(sizeof(int)*(size_t)k*N),*c=calloc(n,sizeof(int));
  for(long i=0;i<(long)k*N;i++){src[i]=nx()%n;c[src[i]]++;}
  float*ax=malloc(sizeof(float)*n);for(int j=0;j<n;j++){ax[j]=axon?d0*(1+d1*G()):0;if(ax[j]<0)ax[j]=0;
    o[lo+j].to=malloc(sizeof(int)*(c[j]+1));o[lo+j].d=malloc(sizeof(float)*(c[j]+1));o[lo+j].n=0;}
  for(int t=0;t<N;t++)for(int q=0;q<k;q++){int j=src[(long)t*k+q];Out*x=&o[lo+j];x->to[x->n]=t;x->d[x->n++]=axon?ax[j]+U():d0+(d1-d0)*U();}
  free(src);free(c);free(ax);}
int main(int a,char**g){
  if(a<15){fprintf(stderr,"seed seconds shift_ms back_kHz wAB wBA f_rec wI delay spread J kI shiftI raster_file [phaseI]\n");return 1;}
  uint64_t z=strtoull(g[1],0,10)*0x9E3779B97F4A7C15ull+1;for(int i=0;i<4;i++){z^=z>>30;z*=0xBF58476D1CE4E5B9ull;z^=z>>27;s[i]=z+i*77;}
  double sec=atof(g[2]),sh=atof(g[3]),nu=atof(g[4]),wAB=atof(g[5]),wBA=atof(g[6]),f=atof(g[7]),wI=atof(g[8]),delay=atof(g[9]),spread=atof(g[10]),J=atof(g[11]);
  int kI=atoi(g[12]);double shI=atof(g[13]),phI=a>15?atof(g[15])*M_PI/180:0;FILE*rf=strcmp(g[14],"-")?fopen(g[14],"w"):0;
  const int K=800;int kr=(int)(f*K+.5);const double TM=20,TE=3,TI=8,TH=20,VR=5;       /* ms, mV above rest */
  /* a synaptic jump of size 1 in the current gives a peak of 1 mV: normalise the current */
  double pe=TM*TE/(TM-TE)*log(TM/TE),pi=TM*TI/(TM-TI)*log(TM/TI);
  double ne=1/(TE/(TM-TE)*(exp(-pe/TM)-exp(-pe/TE))),ni=1/(TI/(TM-TI)*(exp(-pi/TM)-exp(-pi/TI)));
  for(int n=0;n<2;n++){if(kr)wire(within[n],0,NE,kr,0.5,3,0);else for(int j=0;j<NE;j++)within[n][j].n=0;
    wire(within[n],NE,N,kI,0.5,2,0);wire(across[n],0,NE,K,delay,spread,1);}
  for(int n=0;n<2;n++)for(int i=0;i<N;i++)v[n][i]=U()*TH*.7;
  double de=exp(-DT/TE),di=exp(-DT/TI),dm=DT/TM;long T=(long)(sec*1000/DT),skip=(long)(1000/DT);
  double C[2][2]={{0}},S[2][2]={{0}};long cnt[2][2]={{0}};double w=2*M_PI/50;double cin=0,sin_=0;long nin=0;
  /* first and second half of the run apart, to see the noise */
  double H[2][2][2]={{{0}}};long hc[2][2]={{0}};
  for(long t=0;t<T;t++){int b=t&(RING-1);double now=t*DT;
    int k=P(nu*DT*N);for(int i=0;i<k;i++)ringE[0][b][nx()%N]+=J;
    for(int n=0;n<2;n++){float*re=ringE[n][b],*ri=ringI[n][b];int sp[N],ns=0;
      float*V=v[n],*E=ge[n],*I=gi[n];int*R=ref[n];
      for(int i=0;i<N;i++){E[i]=E[i]*(float)de+re[i]*(float)ne;I[i]=I[i]*(float)di+ri[i]*(float)ni;
        float y=V[i]+(float)dm*(-V[i]+E[i]-I[i]);V[i]=R[i]>0?(float)VR:y;R[i]-=R[i]>0;}
      memset(re,0,sizeof(float)*N);memset(ri,0,sizeof(float)*N);
      for(int i=0;i<N;i++)if(V[i]>=TH){V[i]=VR;R[i]=i<NE?20:10;sp[ns++]=i;}
      for(int q=0;q<ns;q++){int i=sp[q],e=i<NE;double at=now+(n==0?(e?sh*cos(w*now):shI*cos(w*now+phI)):0);
        if(t>=skip){int y=!e;C[n][y]+=cos(w*at);S[n][y]+=sin(w*at);cnt[n][y]++;
          if(e){int hh=t>=(T+skip)/2;H[n][hh][0]+=cos(w*at);H[n][hh][1]+=sin(w*at);hc[n][hh]++;}
          if(rf)fprintf(rf,"%d %d %.1f\n",n,i,at);}
        double extra=at-now;Out*o=&within[n][i];
        for(int m=0;m<o->n;m++){double x=(o->d[m]+extra)/DT;if(x<1)x=1;int l=(int)x;l+=U()<x-l;
          if(e)ringE[n][(t+l)&(RING-1)][o->to[m]]+=J;else ringI[n][(t+l)&(RING-1)][o->to[m]]+=J*wI;}
        if(e){double ww=n==0?wAB:wBA;if(ww>0){o=&across[n][i];
          for(int m=0;m<o->n;m++){double x=(o->d[m]+extra)/DT;if(x<1)x=1;int l=(int)x;l+=U()<x-l;ringE[1-n][(t+l)&(RING-1)][o->to[m]]+=J*ww;}}}
      }}}
  double d=(T-skip)*DT/1000;if(rf)fclose(rf);
  for(int n=0;n<2;n++)printf("%.4f %.4f %ld %.6f %.6f %.6f %.6f %.6f %.6f ",cnt[n][0]/d/NE,cnt[n][1]/d/NI,cnt[n][0],2*C[n][0]/(cnt[n][0]+1e-9),2*S[n][0]/(cnt[n][0]+1e-9),
    2*H[n][0][0]/(hc[n][0]+1e-9),2*H[n][0][1]/(hc[n][0]+1e-9),2*H[n][1][0]/(hc[n][1]+1e-9),2*H[n][1][1]/(hc[n][1]+1e-9));
  puts("");return 0;}
