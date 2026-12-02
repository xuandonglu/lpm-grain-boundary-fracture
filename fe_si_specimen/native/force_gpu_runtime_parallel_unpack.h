/* Private CUDA driver bridge. No CUDA SDK or global installation required.
 * All material, force, energy, fracture and loading arithmetic is unchanged.
 * GPU support/owner contributions use the original CPU bond-order partitions.
 */
typedef unsigned long long GPUPtr;
__declspec(dllimport) void* __stdcall LoadLibraryA(const char*);
__declspec(dllimport) void* __stdcall GetProcAddress(void*,const char*);
#define GPU_API(name,args) static int (__stdcall *name) args
GPU_API(gInit,(unsigned));GPU_API(gDevice,(int*,int));GPU_API(gContext,(void**,unsigned,int));
GPU_API(gModule,(void**,const void*));GPU_API(gFunction,(void**,void*,const char*));
GPU_API(gAlloc,(GPUPtr*,size_t));GPU_API(gH2D,(GPUPtr,const void*,size_t));GPU_API(gD2H,(void*,GPUPtr,size_t));
GPU_API(gLaunch,(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**));
GPU_API(gSync,(void));GPU_API(gPriority,(int*,int*));GPU_API(gStream,(void**,unsigned,int));
static void gpu_ok(int code,const char*where){if(code){fprintf(stderr,"CUDA failure %d at %s\n",code,where);exit(97);}}
#define GOK(call) gpu_ok((call),#call)
static void gpu_symbol(void*lib,void**target,const char*name){*target=GetProcAddress(lib,name);if(!*target){fprintf(stderr,"Missing CUDA symbol %s\n",name);exit(97);}}
#define GS(var,name) gpu_symbol(lib,(void**)&var,name)
static GPUPtr gv,gg,gxb,gD,gq,gpart,galive,gown,gptr,gsid,gw,gnormal,gkn,gT,goptr,glist,gshell,grp,grb,grs;
static void *gctx,*gmod,*gstream,*kext,*kstar,*gpu_kpair,*kgrad,*kenergy;
static int gpu_ready=0;static long gpu_calls=0;static double gpu_seconds=0.;
static unsigned long long gpu_uploaded_epoch=0;
static GPUPtr gpu_array(const void*data,size_t size){GPUPtr p;GOK(gAlloc(&p,size));if(data)GOK(gH2D(p,data,size));return p;}
static void gpu_init(void){
 void*lib=LoadLibraryA("nvcuda.dll");if(!lib){fprintf(stderr,"NVIDIA driver unavailable\n");exit(97);}
 GS(gInit,"cuInit");GS(gDevice,"cuDeviceGet");GS(gContext,"cuCtxCreate_v2");GS(gModule,"cuModuleLoadData");GS(gFunction,"cuModuleGetFunction");
 GS(gAlloc,"cuMemAlloc_v2");GS(gH2D,"cuMemcpyHtoD_v2");GS(gD2H,"cuMemcpyDtoH_v2");GS(gLaunch,"cuLaunchKernel");GS(gSync,"cuCtxSynchronize");
 GS(gPriority,"cuCtxGetStreamPriorityRange");GS(gStream,"cuStreamCreateWithPriority");
 int device,least,greatest;GOK(gInit(0));GOK(gDevice(&device,0));GOK(gContext(&gctx,0,device));GOK(gPriority(&least,&greatest));GOK(gStream(&gstream,1,least));
 const char*path=getenv("FULL_GPU_PTX");if(!path){fprintf(stderr,"FULL_GPU_PTX required\n");exit(97);}
 FILE*f=fopen(path,"rb");if(!f)exit(97);fseek(f,0,SEEK_END);long bytes=ftell(f);rewind(f);char*ptx=calloc(bytes+1,1);if(fread(ptx,1,bytes,f)!=(size_t)bytes)exit(97);fclose(f);
 GOK(gModule(&gmod,ptx));free(ptx);
 GOK(gFunction(&kext,gmod,"extensions"));GOK(gFunction(&kstar,gmod,"stars"));GOK(gFunction(&gpu_kpair,gmod,"pairforces"));GOK(gFunction(&kgrad,gmod,"gradient"));GOK(gFunction(&kenergy,gmod,"energy"));
 gown=gpu_array(own,4*nb);gptr=gpu_array(sptr,8*(nb+1));gsid=gpu_array(sidx,4*nsup);gw=gpu_array(NULL,8*nsup);
 gnormal=gpu_array(bn,24*nb);gkn=gpu_array(bkn,8*nb);gT=gpu_array(ftnode,8*N);galive=gpu_array(NULL,nb);
 goptr=gpu_array(optr,4*(N+1));glist=gpu_array(olist,4*nb);gshell=gpu_array(shl,4*nb);
 gv=gpu_array(NULL,24*N);gg=gpu_array(NULL,24*N);gxb=gpu_array(NULL,8*nb);gD=gpu_array(NULL,16*N);gq=gpu_array(NULL,8*nb);gpart=gpu_array(NULL,1024*8);
 long long entries=nb+nsup,*rp=calloc(N+1,8),*cursor=calloc(N,8),*rs=malloc(entries*8);int*rb=malloc(entries*4);
 if(!rp||!cursor||!rs||!rb)exit(97);
 for(long long b=0;b<nb;b++){rp[own[b]+1]++;for(long long k=sptr[b];k<sptr[b+1];k++)rp[sidx[k]+1]++;}
 for(long long i=0;i<N;i++)rp[i+1]+=rp[i],cursor[i]=rp[i];
 for(long long b=0;b<nb;b++){
  long long at=cursor[own[b]]++;rb[at]=(int)b;rs[at]=-1;
  for(long long k=sptr[b];k<sptr[b+1];k++){at=cursor[sidx[k]]++;rb[at]=(int)b;rs[at]=k;}
 }
 if(rp[N]!=entries)exit(97);grp=gpu_array(rp,8*(N+1));grb=gpu_array(rb,4*entries);grs=gpu_array(rs,8*entries);
 free(rp);free(cursor);free(rs);free(rb);gpu_ready=1;
 printf("GPU_OPERATOR_INITIALIZED double_precision=1 original_bond_order=1 cpu_partitions=%d lowest_stream_priority=%d entries=%lld\n",nthr,least,entries);fflush(stdout);
}
static void full_force(const double*v,double*g,double*energy,int store){
 if(!getenv("FULL_GPU")){full_force_cpu(v,g,energy,store);return;}
 double start=omp_get_wtime();if(!gpu_ready)gpu_init();
 GOK(gH2D(gv,v,24*N));
 if(gpu_uploaded_epoch!=gpu_state_epoch){GOK(gH2D(galive,alive,nb));GOK(gH2D(gw,sw,8*nsup));gpu_uploaded_epoch=gpu_state_epoch;}
 /* cuMemcpyHtoD from pageable host memory may return after staging but
  * before DMA is complete. Our non-blocking compute stream must explicitly
  * wait for those default-stream uploads. Synchronize this private context;
  * it does not synchronize other projects' CUDA contexts. NVIDIA Driver API,
  * api-sync-behavior.html, Synchronous memcpy item1. */
 GOK(gSync());
 long long nnode=N,nbond=nb;unsigned block=256,bgrid=(unsigned)((nb+255)/256),ngrid=(unsigned)((N+255)/256);
 void*ae[]={&nbond,&galive,&gown,&gptr,&gsid,&gw,&gnormal,&gv,&gxb};
 GOK(gLaunch(kext,bgrid,1,1,block,1,1,0,gstream,ae,NULL));
 void*as[]={&nnode,&goptr,&glist,&gshell,&galive,&gxb,&gD};
 GOK(gLaunch(kstar,ngrid,1,1,block,1,1,0,gstream,as,NULL));
 void*aq[]={&nbond,&galive,&gown,&gshell,&gkn,&gT,&gxb,&gD,&gq};
 GOK(gLaunch(gpu_kpair,bgrid,1,1,block,1,1,0,gstream,aq,NULL));
 void*ag[]={&nnode,&nbond,&nthr,&grp,&grb,&grs,&gw,&gnormal,&gq,&gg};
 GOK(gLaunch(kgrad,ngrid,1,1,block,1,1,0,gstream,ag,NULL));
 void*az[]={&nnode,&nbond,&gkn,&gT,&gxb,&gD,&gpart};
 GOK(gLaunch(kenergy,1024,1,1,block,1,1,0,gstream,az,NULL));GOK(gSync());
 double partial[1024];GOK(gD2H(g,gg,24*N));GOK(gD2H(partial,gpart,sizeof partial));
 double en=0.;for(int k=0;k<1024;k++)en+=partial[k];*energy=en;
 if(store){
  GOK(gD2H(fxb,gxb,8*nb));
  /* Independent per-bond host unpack only. Arithmetic and ordered CUDA
   * kernels/context synchronization are unchanged. The implicit barrier
   * completes all stored strains before the serial damage update. */
  #pragma omp parallel for num_threads(nthr)
  for(long long b=0;b<nb;b++){xb[b]=fxb[b];pc7_eb[b]=fxb[b]/bd0[b];}
 }
 gpu_calls++;gpu_seconds+=omp_get_wtime()-start;
 if(getenv("FULL_GPU_VERIFY")){
  double*reference=malloc(24*N),*savedxb=store?malloc(8*nb):NULL,eref;
  if(store)memcpy(savedxb,fxb,8*nb);
  full_force_cpu(v,reference,&eref,store);double err=0.,den=0.;long exact=0;
  for(long long k=0;k<3*N;k++){err=fmax(err,fabs(reference[k]-g[k]));den=fmax(den,fabs(reference[k]));exact+=reference[k]!=g[k];}
  double relative=err/fmax(den,1e-20),erel=fabs(en-eref)/fmax(fabs(eref),1e-20),xerr=0.,xden=0.;free(reference);
  if(store){for(long long b=0;b<nb;b++){xerr=fmax(xerr,fabs(savedxb[b]-fxb[b]));xden=fmax(xden,fabs(fxb[b]));}free(savedxb);}
  xerr/=fmax(xden,1e-20);
  printf("GPU_CPU_OPERATOR_CHECK gradient_relative=%.15g energy_relative=%.15g stretch_relative=%.15g different_components=%ld\n",relative,erel,xerr,exact);fflush(stdout);
  if(relative>1e-11||erel>1e-11||xerr>1e-11){fprintf(stderr,"GPU operator qualification failed\n");exit(97);}
 }
}
