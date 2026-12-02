// Same small-strain energy operator, in double precision. No fracture law here.
// --fmad=false preserves the original scalar arithmetic. The gradient gathers
// contributions in original bond order and emulates the CPU thread partitions.
extern "C" __global__ void extensions(long long nb,const unsigned char* alive,
 const int* own,const long long* ptr,const int* sid,const double* w,
 const double* normal,const double* v,double* xb){
 long long b=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(b>=nb)return;
 double x=0.;if(alive[b])for(int a=0;a<3;a++){
  double z=v[3LL*own[b]+a];for(long long k=ptr[b];k<ptr[b+1];k++)z-=w[k]*v[3LL*sid[k]+a];
  x+=normal[3*b+a]*z;
 }xb[b]=x;
}
extern "C" __global__ void stars(long long N,const int* optr,const int* list,
 const int* shell,const unsigned char* alive,const double* xb,double* D){
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
 double a=0.,b=0.;for(int k=optr[i];k<optr[i+1];k++){int q=list[k];if(alive[q]){if(shell[q])b+=xb[q];else a+=xb[q];}}
 D[2*i]=a;D[2*i+1]=b;
}
extern "C" __global__ void pairforces(long long nb,const unsigned char* alive,
 const int* own,const int* shell,const double* kn,const double* T,
 const double* xb,const double* D,double* q){
 long long b=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(b>=nb)return;
 q[b]=alive[b]?kn[b]*xb[b]+T[own[b]]*D[2LL*own[b]+shell[b]]:0.;
}
extern "C" __global__ void gradient(long long N,long long nb,int nt,
 const long long* rp,const int* rb,const long long* rs,const double* w,
 const double* normal,const double* q,double* g){
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
 long long size=nb/nt,remainder=nb%nt;
 for(int a=0;a<3;a++){
  double part=0.,total=0.;int t=0;long long end=size+(remainder>0);
  for(long long k=rp[i];k<rp[i+1];k++){
   int b=rb[k];while(b>=end){total+=part;part=0.;t++;end=(t+1)*size+((t+1)<remainder?(t+1):remainder);}
   if(rs[k]<0)part+=q[b]*normal[3LL*b+a];else part-=w[rs[k]]*q[b]*normal[3LL*b+a];
  }total+=part;g[3*i+a]=total;
 }
}
extern "C" __global__ void energy(long long N,long long nb,
 const double* kn,const double* T,const double* xb,const double* D,double* sum){
 __shared__ double s[256];int t=threadIdx.x;long long k=(long long)blockIdx.x*blockDim.x+t;
 long long stride=(long long)blockDim.x*gridDim.x;double e=0.;
 for(long long b=k;b<nb;b+=stride){double x=xb[b];e+=.5*kn[b]*x*x;}
 for(long long i=k;i<N;i+=stride){double a=D[2*i],b=D[2*i+1];e+=.5*T[i]*(a*a+b*b);}
 s[t]=e;__syncthreads();for(int n=128;n>0;n/=2){if(t<n)s[t]+=s[t+n];__syncthreads();}
 if(!t)sum[blockIdx.x]=s[0];
}
