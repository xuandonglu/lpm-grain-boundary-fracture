/* Private full-volume, small-strain LPM dynamics. Core particle cleavage,
 * geometric crack patches and crack-aware ghost support updates are reused
 * verbatim from the pinned native implementation. No prescribed crack length.
 * Energy = sum_b Kn_b x_b^2/2 + sum_i,s T_i D_i,s^2/2.
 * The steel carrier and FeSi have different elastic constants. A/B are identical.
 */
#define main pinned_legacy_main
#include "native_gpu.c"
#undef main

static double *fgtls;
static double *screen_gain=NULL;
static long long screen_calls=0,screen_skipped=0;
static double *ftnode,*fmass,*fdiag,*fvel,*fgrad,*fwork,*fxb,*fD;
static double *strain_inverse;
static unsigned int *strain_mask;
static double fh=.001,ftimeunit=1.,fEunit=1.,fFunit=1.,fdamping=2000.;
static double ftime=0.,fdelta=0.,ffracture=0.,fmapwork=0.,fdiss=0.;
static int *active_nodes,fnactive=0;
static long totalsteps=0;
static FILE *full_events_stream=NULL;
static int resume_phase=0,resume_cuts=0;
static long resume_step=0,resume_lastcut=0;
static double resume_hold=0.,resume_dt=0.,resume_damping=0.;
__declspec(dllimport) int __stdcall MoveFileExA(const char*,const char*,unsigned long);

static void full_force_cpu(const double *v,double *g,double *energy,int store)
{
    double en=0.;
    #pragma omp parallel for num_threads(nthr) reduction(+:en)
    for(int64_t b=0;b<nb;b++) {
        double x=0.;
        if(alive[b])for(int a=0;a<3;a++) {
            double q=v[3*own[b]+a];
            for(int64_t s=sptr[b];s<sptr[b+1];s++)q-=sw[s]*v[3*sidx[s]+a];
            x+=bn[3*b+a]*q;
        }
        fxb[b]=x;en+=.5*bkn[b]*x*x;
        if(store){xb[b]=x;pc7_eb[b]=x/bd0[b];}
    }
    #pragma omp parallel for num_threads(nthr) reduction(+:en)
    for(int64_t i=0;i<N;i++) {
        double ds[2]={0,0};
        for(int k=optr[i];k<optr[i+1];k++){int b=olist[k];if(alive[b])ds[shl[b]]+=fxb[b];}
        fD[2*i]=ds[0];fD[2*i+1]=ds[1];
        en+=.5*ftnode[i]*(ds[0]*ds[0]+ds[1]*ds[1]);
    }
    #pragma omp parallel num_threads(nthr)
    {
        double *gt=fgtls+(int64_t)omp_get_thread_num()*3*N;
        memset(gt,0,3*N*sizeof(double));
        #pragma omp for schedule(static)
        for(int64_t b=0;b<nb;b++)if(alive[b]) {
            int i=own[b];double q=bkn[b]*fxb[b]+ftnode[i]*fD[2*i+shl[b]];
            for(int a=0;a<3;a++)gt[3*i+a]+=q*bn[3*b+a];
            for(int64_t k=sptr[b];k<sptr[b+1];k++)
                for(int a=0;a<3;a++)gt[3*sidx[k]+a]-=sw[k]*q*bn[3*b+a];
        }
    }
    #pragma omp parallel for num_threads(nthr)
    for(int64_t k=0;k<3*N;k++){double sum=0.;for(int t=0;t<nthr;t++)sum+=fgtls[(int64_t)t*3*N+k];g[k]=sum;}
    *energy=en;
}

#include "force_gpu_runtime_ordered.h"

static double full_dot(const double *a,const double *b) {
    double s=0.;
    #pragma omp parallel for num_threads(nthr) reduction(+:s)
    for(int64_t k=0;k<3*N;k++)if(!fixd[k])s+=a[k]*b[k];
    return s;
}
static void full_diag(void) {
    memset(fdiag,0,3*N*sizeof(double));
    for(int64_t b=0;b<nb;b++)if(alive[b]) {
        double c=bkn[b]+16.*fabs(ftnode[own[b]]);
        for(int a=0;a<3;a++)fdiag[3*own[b]+a]+=c*bn[3*b+a]*bn[3*b+a];
        for(int64_t k=sptr[b];k<sptr[b+1];k++)for(int a=0;a<3;a++)
            fdiag[3*sidx[k]+a]+=sw[k]*sw[k]*c*bn[3*b+a]*bn[3*b+a];
    }
    for(int64_t k=0;k<3*N;k++)if(fdiag[k]<1e-12)fdiag[k]=1.;
}

static int fc_nc=0;static int64_t *fc_ptr=NULL;static int *fc_col=NULL;
static double *fc_val=NULL,*fc_L=NULL,*fc_rhs=NULL,*fc_sol=NULL,fc_shift=0.;
static void coarse_init(void){
    const char *name=getenv("FULL_COARSE_FILE");if(!name)return;
    FILE *f=fopen(name,"rb");if(!f){fprintf(stderr,"Missing coarse correction file\n");exit(96);}
    int64_t h[8];double sc[16];
    if(fread(h,8,8,f)!=8||fread(sc,8,16,f)!=16||h[0]!=0x534634434f415253LL||h[1]!=N||h[2]!=nb||h[3]!=nsup||h[4]<1||h[4]>15000||h[5]<1||h[5]>3*N*6){fprintf(stderr,"Coarse correction/model mismatch\n");exit(96);}
    fc_nc=(int)h[4];fc_shift=sc[0];fc_ptr=xread(f,8,3*N+1);fc_col=xread(f,4,h[5]);fc_val=xread(f,8,h[5]);fc_L=xread(f,8,(int64_t)fc_nc*fc_nc);
    if(fc_ptr[0]!=0||fc_ptr[3*N]!=h[5]||fgetc(f)!=EOF){fprintf(stderr,"Malformed coarse correction file\n");exit(96);}fclose(f);
    for(int64_t k=0;k<3*N;k++){
        if(fixd[k]&&fc_ptr[k+1]!=fc_ptr[k]){fprintf(stderr,"Coarse correction changes constrained row\n");exit(96);}
        for(int64_t j=fc_ptr[k];j<fc_ptr[k+1];j++)if(fc_col[j]<0||fc_col[j]>=fc_nc||!isfinite(fc_val[j]))exit(96);
    }
    fc_rhs=calloc(fc_nc,8);fc_sol=calloc(fc_nc,8);
    printf("FULL_COARSE_INIT unknowns=%d preconditioner_only_shift=%.12g physical_operator_unchanged=1\n",fc_nc,fc_shift);fflush(stdout);
}
static void coarse_restrict(const double *r,double *v){
    memset(v,0,fc_nc*8);
    for(int64_t k=0;k<3*N;k++)for(int64_t j=fc_ptr[k];j<fc_ptr[k+1];j++)v[fc_col[j]]+=fc_val[j]*r[k];
}
static void coarse_prolong(const double *v,double *r,int add){
    #pragma omp parallel for num_threads(nthr)
    for(int64_t k=0;k<3*N;k++){
        double val=0.;for(int64_t j=fc_ptr[k];j<fc_ptr[k+1];j++)val+=fc_val[j]*v[fc_col[j]];
        if(add)r[k]+=val;else r[k]=val;
    }
}
static void apply_preconditioner(const double *r,double *z){
    for(int64_t k=0;k<3*N;k++)z[k]=fixd[k]?0.:r[k]/fdiag[k];
    if(!fc_nc)return;
    coarse_restrict(r,fc_rhs);memcpy(fc_sol,fc_rhs,fc_nc*8);
    cblas_dtrsv(CblasRowMajor,CblasLower,CblasNoTrans,CblasNonUnit,fc_nc,fc_L,fc_nc,fc_sol,1);
    cblas_dtrsv(CblasRowMajor,CblasLower,CblasTrans,CblasNonUnit,fc_nc,fc_L,fc_nc,fc_sol,1);
    coarse_prolong(fc_sol,z,1);
}
static int check_coarse_galerkin(void){
    if(!fc_nc)return 96;
    double *c=calloc(fc_nc,8),*v=calloc(3*N,8),*g=calloc(3*N,8),*actual=calloc(fc_nc,8),*expected=calloc(fc_nc,8),en;
    for(int k=0;k<fc_nc;k++)c[k]=sin(.137*k)+cos(.031*k);
    coarse_prolong(c,v,0);full_force(v,g,&en,0);coarse_restrict(g,actual);
    memcpy(expected,c,fc_nc*8);
    cblas_dtrmv(CblasRowMajor,CblasLower,CblasTrans,CblasNonUnit,fc_nc,fc_L,fc_nc,expected,1);
    cblas_dtrmv(CblasRowMajor,CblasLower,CblasNoTrans,CblasNonUnit,fc_nc,fc_L,fc_nc,expected,1);
    double err=0.,den=0.;for(int k=0;k<fc_nc;k++){double d=expected[k]-fc_shift*c[k]-actual[k];err+=d*d;den+=actual[k]*actual[k];}
    err=sqrt(err/fmax(den,1e-30));printf("COARSE_GALERKIN_CHECK relative=%.15g physical_operator_unchanged=1\n",err);fflush(stdout);
    free(c);free(v);free(g);free(actual);free(expected);return err<3e-10?0:97;
}

static int full_equilibrium_once(double delta,double *en,double *res) {
    int64_t nd=3*N;
    double *r=calloc(nd,8),*z=calloc(nd,8),*p=calloc(nd,8),*ap=calloc(nd,8);
    for(int64_t k=0;k<nd;k++)if(fixd[k])u[k]=delta*ubc[k];
    full_force(u,fgrad,en,1);full_diag();
    for(int64_t k=0;k<nd;k++)if(!fixd[k])r[k]=-fgrad[k];
    apply_preconditioner(r,z);memcpy(p,z,nd*8);
    double rz=full_dot(r,z),first=sqrt(full_dot(r,r));int it;
    for(it=0;it<12000;it++) {
        double unused;full_force(p,ap,&unused,0);
        double den=full_dot(p,ap);
        if(!(den>0.)||!isfinite(den))break;
        double alpha=rz/den;
        #pragma omp parallel for num_threads(nthr)
        for(int64_t k=0;k<nd;k++)if(!fixd[k])u[k]+=alpha*p[k],r[k]-=alpha*ap[k];
        double rr=sqrt(full_dot(r,r));
        if((it+1)%2000==0){printf("FULL_CG iteration=%d relative_l2=%.8g\n",it+1,rr/fmax(first,1e-30));fflush(stdout);}
        if(rr<1e-10+first*1e-10){it++;break;}
        apply_preconditioner(r,z);
        double next=full_dot(r,z),beta=next/rz;rz=next;
        for(int64_t k=0;k<nd;k++)p[k]=fixd[k]?0.:z[k]+beta*p[k];
    }
    full_force(u,fgrad,en,1);*res=0.;
    for(int64_t k=0;k<nd;k++)if(!fixd[k]&&fabs(fgrad[k])>*res)*res=fabs(fgrad[k]);
    free(r);free(z);free(p);free(ap);
    printf("EQUILIBRIUM its=%d max_force_nd=%.12g\n",it,*res);fflush(stdout);
    return it;
}
/* A recursive PCG residual can lose accuracy in a highly damaged lattice.
 * Restart from the recomputed true gradient; no stiffness, constraint, material,
 * damping or convergence tolerance is added or relaxed. */
static int full_equilibrium(double delta,double *en,double *res) {
    int total=0;
    for(int attempt=0;attempt<4;attempt++){
        total+=full_equilibrium_once(delta,en,res);
        if(*res<1e-7)return total;
        printf("EQUILIBRIUM_TRUE_RESIDUAL_RESTART attempt=%d max_force_nd=%.15g physical_operator_unchanged=1\n",attempt+1,*res);fflush(stdout);
    }
    return total;
}
static void strain_update_impl(int screen) {
    pc7_rmax=0.;pc7_arg=-1;long skipped=0;
    #pragma omp parallel for num_threads(nthr) reduction(+:skipped)
    for(int q=0;q<fnactive;q++) {
        int i=active_nodes[q];
        if(screen&&screen_gain&&screen_gain[i]>0.&&optr[i+1]-optr[i]==14){
            int intact=1;double mx=0.;
            for(int o=optr[i];o<optr[i+1];o++){
                int b=olist[o];if(!alive[b]||!isfinite(pc7_eb[b])){intact=0;break;}
                mx=fmax(mx,fabs(pc7_eb[b]));
            }
            if(intact&&mx*screen_gain[i]<(1.-1e-10)*pc7_ts[i]){
                pc7_ratio[i]=0.;pc7_plane[i]=-1;skipped++;continue;
            }
        }
        unsigned int mask=0;int count=0,bit=0;
        double rh[6]={0},A[6][6]={{0}};
        for(int k=optr[i];k<optr[i+1];k++,bit++) {
            int b=olist[k];if(!alive[b])continue;mask|=1u<<bit;count++;
            double *n=bn+3*b,pp6[6]={n[0]*n[0],n[1]*n[1],n[2]*n[2],2*n[1]*n[2],2*n[0]*n[2],2*n[0]*n[1]};
            for(int a=0;a<6;a++)rh[a]+=pp6[a]*pc7_eb[b];
        }
        double *inv=strain_inverse+36*i;
        if(mask!=strain_mask[i]) {
            for(int k=optr[i];k<optr[i+1];k++) {
                int b=olist[k];if(!alive[b])continue;double *n=bn+3*b;
                double pp6[6]={n[0]*n[0],n[1]*n[1],n[2]*n[2],2*n[1]*n[2],2*n[0]*n[2],2*n[0]*n[1]};
                for(int a=0;a<6;a++)for(int c=0;c<6;c++)A[a][c]+=pp6[a]*pp6[c];
            }
            double val[6],V[6][6],mx=0.;pc7_jacobi6(A,val,V);memset(inv,0,36*8);
            for(int a=0;a<6;a++)mx=fmax(mx,fabs(val[a]));
            for(int k=0;k<6;k++)if(val[k]>1e-8*mx)for(int a=0;a<6;a++)for(int c=0;c<6;c++)inv[6*a+c]+=V[a][k]*V[c][k]/val[k];
            strain_mask[i]=mask;
        }
        double *es=pc7_strn+6*i;memset(es,0,6*8);
        for(int a=0;a<6;a++)for(int c=0;c<6;c++)es[a]+=inv[6*a+c]*rh[c];
        double best=0.;int bk=-1,g=pc7_gid[i];
        if(count)for(int k=0;k<13;k++)if(!(pc7_used[i]&(1<<k))) {
            double *n=pc7_nsp[g][k];
            double e=n[0]*n[0]*es[0]+n[1]*n[1]*es[1]+n[2]*n[2]*es[2]+2*n[1]*n[2]*es[3]+2*n[0]*n[2]*es[4]+2*n[0]*n[1]*es[5];
            double r=e/(pc7_thr[k]*pc7_ts[i]);if(r>best)best=r,bk=k;
        }
        pc7_ratio[i]=best;pc7_plane[i]=bk;
    }
    for(int q=0;q<fnactive;q++){int i=active_nodes[q];if(pc7_ratio[i]>pc7_rmax)pc7_rmax=pc7_ratio[i],pc7_arg=i;}
    screen_calls++;screen_skipped+=skipped;
}

static void strain_update(void){strain_update_impl(0);}
static void strain_update_screen(void){strain_update_impl(getenv("FULL_DISABLE_SCREEN")?0:1);}
static void init_screen_gains(void){
    if(!screen_gain)screen_gain=calloc(N,sizeof(double));else memset(screen_gain,0,N*sizeof(double));
    long count=0;double maxgain=0.;
    #pragma omp parallel for num_threads(nthr) reduction(+:count) reduction(max:maxgain)
    for(int qi=0;qi<fnactive;qi++){
        int i=active_nodes[qi];if(optr[i+1]-optr[i]!=14)continue;
        int intact=1;for(int o=optr[i];o<optr[i+1];o++)if(!alive[olist[o]]){intact=0;break;}
        if(!intact)continue;
        double *inv=strain_inverse+36*i,gain=0.;int g=pc7_gid[i];
        for(int k=0;k<13;k++){
            double *nn=pc7_nsp[g][k],p[6]={nn[0]*nn[0],nn[1]*nn[1],nn[2]*nn[2],2*nn[1]*nn[2],2*nn[0]*nn[2],2*nn[0]*nn[1]},v[6]={0},sum=0.;
            for(int a=0;a<6;a++)for(int c=0;c<6;c++)v[c]+=p[a]*inv[6*a+c];
            for(int o=optr[i];o<optr[i+1];o++){
                double *n=bn+3*olist[o],pp[6]={n[0]*n[0],n[1]*n[1],n[2]*n[2],2*n[1]*n[2],2*n[0]*n[2],2*n[0]*n[1]},w=0.;
                for(int c=0;c<6;c++)w+=v[c]*pp[c];sum+=fabs(w);
            }
            gain=fmax(gain,sum/pc7_thr[k]);
        }
        screen_gain[i]=gain*(1.+1e-12);count++;maxgain=fmax(maxgain,gain);
    }
    printf("FULL_SCREEN_GAINS complete_stars=%ld max_gain=%.12g\n",count,maxgain);fflush(stdout);
}
static int check_screen(void){
    double *ref=malloc(N*sizeof(double));int *pl=malloc(N*sizeof(int));long checked=0,mismatch=0;
    for(int phase=0;phase<2;phase++){
        if(phase){gpu_mark_dirty();for(int64_t b=0;b<nb;b++)if(b%113==0)alive[b]=0;}
        for(int trial=0;trial<3;trial++){
            double scale=trial==0?1e-6:(trial==1?1e-4:1e-2),en;
            for(int64_t k=0;k<3*N;k++)u[k]=scale*(sin(.137*k)+cos(.031*k));
            full_force(u,fgrad,&en,1);strain_update();
            if(!trial)init_screen_gains();
            memcpy(ref,pc7_ratio,N*sizeof(double));memcpy(pl,pc7_plane,N*sizeof(int));
            strain_update_impl(1);
            for(int q=0;q<fnactive;q++){
                int i=active_nodes[q];checked++;
                if((ref[i]>=1.)!=(pc7_ratio[i]>=1.))mismatch++;
                if((ref[i]>=1.||pc7_ratio[i]!=0.)&&(fabs(ref[i]-pc7_ratio[i])>1e-12*fmax(1.,fabs(ref[i]))||pl[i]!=pc7_plane[i]))mismatch++;
            }
        }
    }
    printf("SCREEN_CHECK particles_checked=%ld mismatches=%ld skipped=%lld\n",checked,mismatch,screen_skipped);fflush(stdout);
    free(ref);free(pl);return mismatch?93:0;
}

static double reaction(void) {double p=0.;for(int64_t k=0;k<3*N;k++)if(fixd[k])p+=fgrad[k]*ubc[k];return p;}
static double kinetic(void){double e=0.;for(int64_t k=0;k<3*N;k++)e+=.5*fmass[k/3]*fvel[k]*fvel[k];return e;}
static void sidecar(const char *base,const char *ext,double **data){char fn[1024];snprintf(fn,sizeof fn,"%s",base);size_t len=strlen(fn);if(len>4&&!strcmp(fn+len-4,".bin"))fn[len-4]=0;strncat(fn,ext,sizeof(fn)-strlen(fn)-1);FILE *f=fopen(fn,"rb");if(!f){fprintf(stderr,"missing %s\n",fn);exit(31);}*data=xread(f,8,N);fclose(f);}
static void record(FILE *f,int phase,int stage,double en,double res) {
    double front[8];int count[3]={0};for(int i=0;i<8;i++)front[i]=a0c;
    for(int64_t i=0;i<N;i++)if(pc7_used[i]){int k=(int)(X[3*i+2]/(0.004/fh)*8);if(k<0)k=0;if(k>7)k=7;if(X[3*i]>front[k])front[k]=X[3*i];count[pc7_gid[i]]++;}
    double mean=0.;for(int k=0;k<8;k++)mean+=front[k]/8;
    fprintf(f,"%d %d %ld %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %d %d %.12g\n",phase,stage,totalsteps,ftime*ftimeunit,fdelta*fh*500,reaction()*fFunit,en*fEunit,kinetic()*fEunit,ffracture*fEunit,fmapwork*fEunit,fdiss*fEunit,mean*fh*1000,count[1],count[2],res);
    fflush(f);
}
static int damage(double *en,FILE *events) {
    strain_update_screen();if(pc7_rmax<1.)return 0;
    double before=*en,oldtie=pc7_tie;pc7_tie=fmax(pc7_rmax-1.,1e-9);
    int nc=pc7_event(pc7_rmax,fdelta,events);pc7_tie=oldtie;pc7_nev++;
    full_force(u,fgrad,en,1);ffracture+=before-*en;
    if(ca_on) {double old=*en;count_sep();int changed=ca_update();if(changed){full_force(u,fgrad,en,1);fmapwork+=*en-old;}}
    return nc;
}
static int check_math(void) {
    double *v=calloc(3*N,8),*g=calloc(3*N,8),*a=calloc(3*N,8),*b=calloc(3*N,8);
    for(int64_t k=0;k<3*N;k++)u[k]=1e-5*sin(.137*k),v[k]=cos(.291*k);
    double en,enp,enm;full_force(u,g,&en,1);double gd=0.;for(int64_t k=0;k<3*N;k++)gd+=g[k]*v[k];
    for(int64_t k=0;k<3*N;k++)a[k]=u[k]+1e-7*v[k],b[k]=u[k]-1e-7*v[k];
    full_force(a,fgrad,&enp,0);full_force(b,fgrad,&enm,0);double fd=(enp-enm)/2e-7;
    double sum[3]={0},moment[3]={0};
    for(int64_t i=0;i<N;i++)for(int k=0;k<3;k++){sum[k]+=g[3*i+k];moment[k]+=X[3*i+(k+1)%3]*g[3*i+(k+2)%3]-X[3*i+(k+2)%3]*g[3*i+(k+1)%3];}
    full_force(u,fgrad,&en,1);strain_update();double maxerr=0.;int tested=0;
    for(int q=0;q<fnactive;q+=fmax(1,fnactive/50)){int i=active_nodes[q],k;double ref=pc7_particle(i,&k);maxerr=fmax(maxerr,fabs(ref-pc7_ratio[i]));tested++;}
    printf("FULL_CHECK directional_relative=%.15g resultant=%.15g,%.15g,%.15g torque=%.15g,%.15g,%.15g strain_ratio_max_abs=%.15g tested=%d\n",fabs(fd-gd)/fmax(fabs(gd),1e-20),sum[0],sum[1],sum[2],moment[0],moment[1],moment[2],maxerr,tested);
    return fabs(fd-gd)/fmax(fabs(gd),1e-20)<1e-7&&maxerr<1e-8?0:33;
}

static int check_time(void) {
    double *v=calloc(3*N,8),*w=calloc(3*N,8);double energy=0.,norm=0.,lambda=0.;
    for(int64_t k=0;k<3*N;k++)if(!fixd[k])v[k]=sin(.417*k);
    for(int iter=0;iter<120;iter++) {
        full_force(v,w,&energy,0);norm=0.;lambda=0.;double den=0.;
        for(int64_t k=0;k<3*N;k++)if(!fixd[k])lambda+=v[k]*w[k],den+=fmass[k/3]*v[k]*v[k];
        lambda/=den;
        for(int64_t k=0;k<3*N;k++){v[k]=fixd[k]?0.:w[k]/fmass[k/3];norm+=fmass[k/3]*v[k]*v[k];}
        norm=sqrt(norm);for(int64_t k=0;k<3*N;k++)v[k]/=norm;
    }
    printf("FULL_SPECTRAL lambda_max_est=%.12g critical_dt_est=%.12g\n",lambda,2/sqrt(lambda));
    double errors[2];
    for(int trial=0;trial<2;trial++) {
        double dt=trial?.0015:.003;int count=trial?2000:1000;
        memset(fvel,0,3*N*8);
        for(int64_t k=0;k<3*N;k++)u[k]=fixd[k]?0.:1e-6*sin(.417*k);
        full_force(u,fgrad,&energy,1);double initial=energy;
        double maxerr=0.;
        for(int it=0;it<count;it++) {
            for(int64_t k=0;k<3*N;k++)if(!fixd[k])fvel[k]-=.5*dt*fgrad[k]/fmass[k/3],u[k]+=dt*fvel[k];
            full_force(u,fgrad,&energy,1);
            for(int64_t k=0;k<3*N;k++)if(!fixd[k])fvel[k]-=.5*dt*fgrad[k]/fmass[k/3];
            maxerr=fmax(maxerr,fabs(energy+kinetic()-initial)/initial);
        }
        errors[trial]=maxerr;
        printf("FULL_TIMESTEP dt=%.12g maximum_energy_relative=%.12g\n",dt,maxerr);fflush(stdout);
    }
    return errors[0]<.02&&errors[1]<.4*errors[0]?0:35;
}

static void save_phase_checkpoint(const char *prefix,int stage,double energy,double residual,
    int phase,long next_step,int cuts,long lastcut,double hold,double dt,double damp) {
    if(full_events_stream)fflush(full_events_stream);
    char name[1024];snprintf(name,sizeof name,"%s_stage%04d.ckpt",prefix,stage);
    char temporary[1100];snprintf(temporary,sizeof temporary,"%s.tmp",name);
    FILE *f=fopen(temporary,"wb");if(!f){fprintf(stderr,"checkpoint open failed\n");exit(81);}
    int64_t hd[16]={0x5346344c504d3031LL,N,nb,nsup,stage,totalsteps,pc7_npatch,pc7_nev,pc7_ncut,pc7_npart,pc7_nfcut,npid,n_ca_updates,n_ca_changed,0,0};
    double sc[16]={fh,pc7_e1,pc7_e2,fdelta,ftime,ffracture,fmapwork,fdiss,energy,residual,0,0,0,0,0,0};
    hd[14]=phase;hd[15]=next_step;
    sc[10]=kinetic();sc[11]=cuts;sc[12]=lastcut;sc[13]=hold;sc[14]=dt;sc[15]=damp;
    size_t ok=0;ok+=fwrite(hd,8,16,f)==16;ok+=fwrite(sc,8,16,f)==16;
    ok+=fwrite(u,8,3*N,f)==(size_t)(3*N);ok+=fwrite(fvel,8,3*N,f)==(size_t)(3*N);
    ok+=fwrite(alive,1,nb,f)==(size_t)nb;ok+=fwrite(sw,8,nsup,f)==(size_t)nsup;
    ok+=fwrite(pc7_used,4,N,f)==(size_t)N;ok+=fwrite(pc7_fpl,4,N,f)==(size_t)N;
    ok+=fwrite(cutf,1,npid,f)==(size_t)npid;ok+=fwrite(sepf,1,npid,f)==(size_t)npid;
    ok+=fwrite(pc7_patch,8,8*pc7_npatch,f)==(size_t)(8*pc7_npatch);
    int rc=fclose(f);if(ok!=11||rc){fprintf(stderr,"checkpoint short write\n");exit(82);}
    if(!MoveFileExA(temporary,name,1UL|8UL)){fprintf(stderr,"Atomic checkpoint replacement failed\n");exit(82);}
    printf("FULL_PHASE_CHECKPOINT phase=%d stage=%d next_step=%ld file=%s\n",phase,stage,next_step,name);fflush(stdout);
}

static void save_settled_checkpoint(const char *prefix,int stage,double energy,double residual){
    save_phase_checkpoint(prefix,stage,energy,residual,0,0,0,0,0.,0.,0.);
}

static int check_index(void){
    const char *path=getenv("FULL_PATCH_EVENTS");FILE *f=path?fopen(path,"r"):NULL;
    if(!f){fprintf(stderr,"Missing FULL_PATCH_EVENTS\n");return 88;}
    char line[1024],fam[64];long batch;int i,g,k,nc,side,nf;double delta,ratio,x,y,z;
    while(fgets(line,sizeof line,f)){
        if(line[0]=='#')continue;
        if(sscanf(line,"%ld %lf %d %d %d %63s %d %lf %lf %lf %lf %d %d",&batch,&delta,&i,&g,&k,fam,&nc,&ratio,&x,&y,&z,&side,&nf)==13){
            if(i<0||i>=N||g!=pc7_gid[i]){fclose(f);return 89;}pc7_add_patch(i,k,side);
        }
    }fclose(f);
    long queries=0,mismatch=0;
    for(int64_t b=0;b<nb;b++)if(flag[b]&1){
        double st[3];for(int a=0;a<3;a++)st[a]=X[3*own[b]+a]-bd0[b]*bn[3*b+a];
        for(int64_t k=sptr[b];k<sptr[b+1];k++){
            double Y[3];for(int a=0;a<3;a++)Y[a]=X[3*sidx[k]+a]-st[a];Y[2]-=Lz*round(Y[2]/Lz);
            int a=pc7_visible(st,Y),c=pc7_visible_bruteforce(st,Y);queries++;mismatch+=a!=c;
        }
    }
    printf("INDEX_CHECK queries=%ld patches=%d mismatches=%ld\n",queries,pc7_npatch,mismatch);fflush(stdout);
    return mismatch?90:0;
}


static int report_initial_planes(void){
    double mx[3][13]={{0}};int loc[3][13];memset(loc,255,sizeof loc);
    strain_update();
    for(int q=0;q<fnactive;q++){
        int i=active_nodes[q],g=pc7_gid[i];double *es=pc7_strn+6*i;
        for(int k=0;k<13;k++){
            double *n=pc7_nsp[g][k];
            double e=n[0]*n[0]*es[0]+n[1]*n[1]*es[1]+n[2]*n[2]*es[2]+2*n[1]*n[2]*es[3]+2*n[0]*n[2]*es[4]+2*n[0]*n[1]*es[5];
            double r=e/(pc7_thr[k]*pc7_ts[i]);if(r>mx[g][k])mx[g][k]=r,loc[g][k]=i;
        }
    }
    int unsafe=0;
    for(int g=1;g<3;g++)for(int k=0;k<13;k++)if(k<3||mx[g][k]>.5){
        int i=loc[g][k];
        printf("FULL_INITIAL_PLANE grain=%d plane=%d ratio=%.12g xyz_h=%.9g,%.9g,%.9g\n",g,k,mx[g][k],i>=0?X[3*i]:0.,i>=0?X[3*i+1]:0.,i>=0?X[3*i+2]:0.);
        if((g==2||k!=0)&&mx[g][k]>=1.)unsafe++;
    }
    printf("FULL_INITIAL_NONINCIDENT_ELIGIBLE count=%d\n",unsafe);fflush(stdout);
    return unsafe;
}

static int load_settled_checkpoint(const char *name,double *saved_energy){
    FILE *f=fopen(name,"rb");if(!f){fprintf(stderr,"Missing settled checkpoint\n");exit(83);}
    int64_t hd[16];double sc[16];
    if(fread(hd,8,16,f)!=16||fread(sc,8,16,f)!=16||hd[0]!=0x5346344c504d3031LL||hd[1]!=N||hd[2]!=nb||hd[3]!=nsup||hd[11]!=npid){fprintf(stderr,"Checkpoint/model mismatch\n");exit(84);}
    if(fabs(sc[0]-fh)>1e-15||((fabs(sc[1]-pc7_e1)>1e-12*fabs(pc7_e1)||fabs(sc[2]-pc7_e2)>1e-12*fabs(pc7_e2))&&!(hd[4]==0&&hd[6]==0&&getenv("FULL_INITIAL_CALIBRATION_RESUME")))){fprintf(stderr,"Checkpoint/material mismatch\n");exit(84);}
    size_t ok=0;
    ok+=fread(u,8,3*N,f)==(size_t)(3*N);ok+=fread(fvel,8,3*N,f)==(size_t)(3*N);
    ok+=fread(alive,1,nb,f)==(size_t)nb;ok+=fread(sw,8,nsup,f)==(size_t)nsup;
    ok+=fread(pc7_used,4,N,f)==(size_t)N;ok+=fread(pc7_fpl,4,N,f)==(size_t)N;
    ok+=fread(cutf,1,npid,f)==(size_t)npid;ok+=fread(sepf,1,npid,f)==(size_t)npid;
    pc7_npatch=(int)hd[6];pc7_cpatch=pc7_npatch?pc7_npatch:1;
    pc7_patch=realloc(pc7_patch,8*pc7_cpatch*sizeof(double));if(!pc7_patch)exit(86);
    ok+=fread(pc7_patch,8,8*pc7_npatch,f)==(size_t)(8*pc7_npatch);
    int extra=fgetc(f);fclose(f);if(ok!=9||extra!=EOF){fprintf(stderr,"Truncated/extra checkpoint data\n");exit(85);}
    for(int q=0;q<pc7_npatch;q++)ixadd(q);
    totalsteps=(long)hd[5];pc7_nev=(long)hd[7];pc7_ncut=(long)hd[8];pc7_npart=(long)hd[9];pc7_nfcut=(long)hd[10];
    n_ca_updates=(long)hd[12];n_ca_changed=(long)hd[13];
    fdelta=sc[3];ftime=sc[4];ffracture=sc[5];fmapwork=sc[6];fdiss=sc[7];*saved_energy=sc[8];
    resume_phase=(int)hd[14];resume_step=(long)hd[15];resume_cuts=(int)sc[11];resume_lastcut=(long)sc[12];
    resume_hold=sc[13];resume_dt=sc[14];resume_damping=sc[15];
    if(resume_phase!=0&&resume_phase!=1){fprintf(stderr,"Unknown checkpoint phase\n");exit(85);}
    if(!resume_phase&&(kinetic()>1e-25||sc[9]>1e-7)){fprintf(stderr,"Checkpoint is not an accepted settled state\n");exit(85);}
    if(resume_phase&&(resume_step<1||fabs(kinetic()-sc[10])>1e-12*fmax(sc[10],1e-20))){fprintf(stderr,"Dynamic checkpoint kinetic mismatch\n");exit(85);}
    gpu_mark_dirty();
    return (int)hd[4];
}

int main(int argc,char **argv) {
    if(argc<5){fprintf(stderr,"usage full bin prefix check|calibrate|run h_m\n");return 2;}
    nthr=getenv("FULL_THREADS")?atoi(getenv("FULL_THREADS")):2;if(nthr<2||nthr>8||nthr%2)return 98;mkl_set_num_threads(1);fh=atof(argv[4]);ftimeunit=fh*sqrt(7850./1e9);fEunit=1e9*fh*fh*fh;fFunit=1e9*fh*fh;
    pc7_on=1;emode=1;ca_on=2;ca_enr=1;ca_thr=.25;pc7_precrack_vis=1;pc7_gcut=2;pc7_mechk=0.;pc7_rp=.3;
    pc7_e1=getenv("FULL_E1")?atof(getenv("FULL_E1")):.009597560711846321*sqrt(25e-6/fh);
    pc7_e2=pc7_e1*(.018989762320470917/.009597560711846321);pc7_e3=1e30;
    load(argv[1]);sidecar(argv[1],".nodeT",&ftnode);sidecar(argv[1],".mass",&fmass);
    full_A_arrest_profile=getenv("FULL_A_ARREST_FRONT")?atoi(getenv("FULL_A_ARREST_FRONT")):0;
    full_prefront_slope=tan(25.*3.14159265358979323846/180.);full_prefront_mid=.004/fh/2.;
    printf("A_ARREST_AUXILIARY_GEOMETRY=%d\n",full_A_arrest_profile);
    pc7_init(getenv("GH_FRAMES"));sepf=calloc(npid,1);ca_init();
    fgtls=calloc(nthr*3*N,8);
    fdiag=calloc(3*N,8);fvel=calloc(3*N,8);fgrad=calloc(3*N,8);fwork=calloc(3*N,8);fxb=calloc(nb,8);fD=calloc(2*N,8);
    strain_inverse=calloc(36*N,8);strain_mask=malloc(N*sizeof(unsigned int));memset(strain_mask,255,N*sizeof(unsigned int));
    active_nodes=malloc(N*sizeof(int));for(int64_t i=0;i<N;i++)if(!pc7_prot[i])active_nodes[fnactive++]=i;
    /* Match the pinned solver's initial pre-crack support update before any
     * equilibrium or material calibration. Otherwise weld-interface MLS clouds
     * can bridge the already cut mouth of the crack. */
    double initial_energy=0.;full_force(u,fgrad,&initial_energy,1);count_sep();
    int initial_changed=ca_update();full_force(u,fgrad,&initial_energy,1);
    printf("FULL_INITIAL_PRECRACK_SUPPORTS changed=%d hidden=%ld\n",initial_changed,pc7_precrack_hidden);fflush(stdout);
    printf("FULL_SETUP N=%lld bonds=%lld active=%d h=%.12g timeunit=%.12g direct_reaction=1 same_AB=1\n",(long long)N,(long long)nb,fnactive,fh,ftimeunit);fflush(stdout);
    if(!strcmp(argv[3],"dumpinitial")){
        save_settled_checkpoint(argv[2],0,initial_energy,0.);
        printf("ZERO_LOAD_PRECONDITIONER_STATE_ONLY=1\n");return 0;
    }
    coarse_init();
    if(!strcmp(argv[3],"coarsecheck"))return check_coarse_galerkin();
    if(!strcmp(argv[3],"screencheck"))return check_screen();
    if(!strcmp(argv[3],"indexcheck"))return check_index();
    if(!strcmp(argv[3],"check"))return check_math();
    if(!strcmp(argv[3],"timecheck"))return check_time();
    double en=0.,res=0.;int saved_stage=0;
    const char *restart=getenv("FULL_RESUME");
    if(restart){
        if(strcmp(argv[3],"run")&&strcmp(argv[3],"frozenstatic")){fprintf(stderr,"Restart only applies to run/frozenstatic mode\n");return 83;}
        double expected=0.;saved_stage=load_settled_checkpoint(restart,&expected);
        full_force(u,fgrad,&en,1);strain_update();
        for(int64_t k=0;k<3*N;k++)if(!fixd[k])res=fmax(res,fabs(fgrad[k]));
        double error=fabs(en-expected)/fmax(fabs(expected),1e-20);
        printf("FULL_RESTART_VERIFIED stage=%d energy_relative=%.15g residual=%.15g P_N=%.15g\n",saved_stage,error,res,reaction()*fFunit);fflush(stdout);
        if(error>1e-10||(!resume_phase&&res>1e-7))return 85;
    }else{
    fdelta=.0001/fh;
    full_equilibrium(fdelta,&en,&res);strain_update();
    printf("FULL_CAL P_N=%.15g halfopening_mm=%.15g rmax=%.15g grain=%d e1=%.15g residual=%.15g\n",reaction()*fFunit,fdelta*fh*500,pc7_rmax,pc7_arg>=0?pc7_gid[pc7_arg]:-1,pc7_e1,res);fflush(stdout);
    if(pc7_arg>=0)printf("FULL_CAL_LOCATION particle=%d plane=%d normal=%.9g,%.9g,%.9g xyz_h=%.9g,%.9g,%.9g\n",pc7_arg,pc7_plane[pc7_arg],pc7_nsp[pc7_gid[pc7_arg]][pc7_plane[pc7_arg]][0],pc7_nsp[pc7_gid[pc7_arg]][pc7_plane[pc7_arg]][1],pc7_nsp[pc7_gid[pc7_arg]][pc7_plane[pc7_arg]][2],X[3*pc7_arg],X[3*pc7_arg+1],X[3*pc7_arg+2]);
    if(!strcmp(argv[3],"calibrate")){save_settled_checkpoint(argv[2],0,en,res);return res<1e-7?0:34;}
    }
    if(!strcmp(argv[3],"frozenstatic")){
        if(!restart){fprintf(stderr,"Frozen static diagnostic requires a real saved state\n");return 98;}
        double original_time=ftime*ftimeunit*1e6,removed=kinetic();memset(fvel,0,3*N*8);
        full_equilibrium(fdelta,&en,&res);strain_update();
        printf("FROZEN_STATIC_DIAGNOSTIC source_time_us=%.15g P_N=%.15g halfopening_mm=%.15g U_J=%.15g removed_K_J=%.15g rmax=%.15g grain=%d plane=%d residual=%.15g NOT_A_DYNAMIC_ARREST=1\n",original_time,reaction()*fFunit,fdelta*fh*500,en*fEunit,removed*fEunit,pc7_rmax,pc7_arg>=0?pc7_gid[pc7_arg]:-1,pc7_arg>=0?pc7_plane[pc7_arg]:-1,res);
        report_initial_planes();
        return res<1e-7?0:98;
    }
    strain_update();init_screen_gains();
    char fn[1024];snprintf(fn,sizeof fn,"%s_history.txt",argv[2]);FILE *hist=fopen(fn,"w");
    fprintf(hist,"# phase stage step time_s half_opening_mm P_N U_J kinetic_J fracture_J mapwork_J damp_J mean_front_mm failed_A failed_B equilibrium_residual_nd\n");
    snprintf(fn,sizeof fn,"%s_events.txt",argv[2]);FILE *ev=fopen(fn,"w");full_events_stream=ev;fprintf(ev,"# batch delta_h particle grain plane family cuts ratio x_h y_h z_h side foreign_cuts\n");
    double delta_max=(getenv("FULL_DELTA_MAX")?atof(getenv("FULL_DELTA_MAX")):.0009)/fh;
    double dt=getenv("FULL_DT")?atof(getenv("FULL_DT")):.003;
    fdamping=getenv("FULL_DAMPING")?atof(getenv("FULL_DAMPING")):2000.;
    double hold_us=getenv("FULL_HOLD_US")?atof(getenv("FULL_HOLD_US")):200.;
    int maxstage=getenv("FULL_MAXSTAGE")?atoi(getenv("FULL_MAXSTAGE")):120;
    double wallmax=getenv("GH_TMAX")?atof(getenv("GH_TMAX")):7200.;
    double wall=omp_get_wtime();int status=0;
    printf("FULL_INITIAL_NOTCH overstress=%.15g same_AB_running_E100=%.15g no_B_stage_fit=1\n",getenv("FULL_NOTCH_OVERSTRESS")?atof(getenv("FULL_NOTCH_OVERSTRESS")):1.,pc7_e1);fflush(stdout);
    if(!restart){
        fprintf(hist,"0 0 0 0 0 0 0 0 0 0 0 %.12g 0 0 0\n",a0c*fh*1000);
        record(hist,0,0,en,res);
    }else record(hist,resume_phase?2:3,saved_stage,en,res);
    if(resume_phase&&((fabs(hold_us-resume_hold)>1e-12&&!(getenv("FULL_EXTEND_HOLD")&&hold_us>resume_hold))||fabs(dt-resume_dt)>1e-15||fabs(fdamping-resume_damping)>1e-12)){
        fprintf(stderr,"Refusing a mid-burst restart with changed integration or hold parameters\n");return 85;
    }
    for(int stage=saved_stage+(resume_phase?0:1);stage<=maxstage;stage++) {
        int continuing=resume_phase;int stage_cuts=resume_cuts;long lastcut=resume_lastcut;
        long start_step=continuing?resume_step:0;
        int micro_enabled=getenv("FULL_ADAPTIVE_MICRO")&&atoi(getenv("FULL_ADAPTIVE_MICRO"))&&!continuing;
        int micro_accepted=0;long actual_stop_step=0;
        int stationary_hold=0;
        double micro_fract0=ffracture,micro_preU=en,micro_eq_res=0.;
        double *micro_udyn=NULL,*micro_ueq=NULL;
        long micro_next=(long)ceil(80.e-6/(dt*ftimeunit));
        long micro_stride=(long)ceil(20.e-6/(dt*ftimeunit));
        long micro_quiet=(long)ceil(40.e-6/(dt*ftimeunit));
        if(!continuing){
        strain_update();double factor=pc7_rmax>0.?1.000001/pc7_rmax:1e30;
        /* The initial manufactured notch has a calibrated initiation condition.
         * A moving/atomically sharpened crack thereafter uses the common A/B law.
         * This parameter is identified using A-stage information only. */
        if(stage==1)factor*=getenv("FULL_NOTCH_OVERSTRESS")?atof(getenv("FULL_NOTCH_OVERSTRESS")):1.;
        if(fdelta*factor>delta_max)factor=delta_max/fdelta,status=1;
        if(factor<1.)factor=1.;
        fdelta*=factor;for(int64_t k=0;k<3*N;k++)u[k]*=factor;memset(fvel,0,3*N*8);
        full_force(u,fgrad,&en,1);record(hist,1,stage,en,res);
        if(status==1)break;
        if(stage==1&&report_initial_planes()&&getenv("FULL_ABORT_OFFPLANE")){
            fprintf(stderr,"INITIAL_MODEL_REJECTED: nonincident plane eligible before the observed A-cleavage jump. No direction was suppressed.\n");status=8;break;
        }
        micro_fract0=ffracture;micro_preU=en;
        /* A zero-effect event can mark a cleavage plane without cutting any
         * interaction. The small-strain force operator depends on alive/sw,
         * not the plane-bookkeeping bits. If BOTH operator arrays stay the
         * same, v=0 and the true force residual is tiny, the constant state is
         * the stationary solution throughout the hold. This is NOT the
         * previously rejected shortcut after an actual stiffness change.
         * Every nonzero cut or weight change follows the original dynamics.
         */
        double *stationary_weights=NULL;
        int stationary_enabled=getenv("FULL_STATIONARY_HOLD")&&atoi(getenv("FULL_STATIONARY_HOLD"))&&stage>1;
        if(stationary_enabled){stationary_weights=malloc(8*nsup);if(!stationary_weights)exit(99);memcpy(stationary_weights,sw,8*nsup);}
        int nc=damage(&en,ev);stage_cuts=nc;lastcut=0;
        if(stationary_enabled&&nc==0&&!memcmp(stationary_weights,sw,8*nsup)&&kinetic()==0.){
            double true_residual=0.;
            for(int64_t k=0;k<3*N;k++)if(!fixd[k])true_residual=fmax(true_residual,fabs(fgrad[k]));
            strain_update();
            stationary_hold=true_residual<1e-10&&pc7_rmax<1.-1e-8;
            printf("STATIONARY_HOLD_ELIGIBILITY stage=%d same_alive=1 same_weights=1 zero_velocity=1 true_residual=%.15g fracture_ratio=%.15g eligible=%d\n",stage,true_residual,pc7_rmax,stationary_hold);fflush(stdout);
        }
        free(stationary_weights);
        printf("FULL_BURST_START stage=%d halfopening_mm=%.9g P=%.9g cuts=%d\n",stage,fdelta*fh*500,reaction()*fFunit,nc);fflush(stdout);
        }else{printf("FULL_DYNAMIC_CONTINUE stage=%d next_step=%ld cuts=%d\n",stage,start_step,stage_cuts);fflush(stdout);}
        resume_phase=0;resume_step=0;resume_cuts=0;resume_lastcut=0;
        long nsteps=(long)ceil(hold_us*1e-6/(dt*ftimeunit));
        actual_stop_step=nsteps;
        long ckpt_interval=getenv("FULL_CKPT_STEPS")?atol(getenv("FULL_CKPT_STEPS")):5000;
        long test_stop=getenv("FULL_TEST_STOP_STEP")?atol(getenv("FULL_TEST_STOP_STEP")):-1;
        if(getenv("FULL_REQUIRE_STATIONARY_HOLD")&&atoi(getenv("FULL_REQUIRE_STATIONARY_HOLD"))&&!stationary_hold){
            fprintf(stderr,"REQUIRED_STATIONARY_HOLD_NOT_ELIGIBLE=1\n");status=10;break;
        }
        if(stationary_hold){
            /* Keep the exact logical-time accumulation and checkpoint step
             * index. Reactions/energy are the actual LPM equilibrium values;
             * no crack extension, force, loading increment or beam tail is
             * supplied by this analytical stationary-ODE hold. */
            for(long s=start_step;s<nsteps;s++){totalsteps++;ftime+=dt;}
            printf("STATIONARY_HOLD_ANALYTIC stage=%d hold_us=%.15g equivalent_steps=%ld actual_force_time_steps=0 same_operator_and_equilibrium=1\n",stage,hold_us,nsteps-start_step);fflush(stdout);
        }else for(long s=start_step;s<nsteps;s++) {
            double ke0=kinetic(),zeta=exp(-.5*fdamping*dt*ftimeunit);
            #pragma omp parallel for num_threads(nthr)
            for(int64_t k=0;k<3*N;k++)if(!fixd[k]){
                fvel[k]*=zeta;fvel[k]-=.5*dt*fgrad[k]/fmass[k/3];u[k]+=dt*fvel[k];
            }
            full_force(u,fgrad,&en,1);
            int cuts=damage(&en,ev);stage_cuts+=cuts;if(cuts)lastcut=s;
            #pragma omp parallel for num_threads(nthr)
            for(int64_t k=0;k<3*N;k++)if(!fixd[k])fvel[k]-=.5*dt*fgrad[k]/fmass[k/3];
            double before_second_damping=kinetic();
            for(int64_t k=0;k<3*N;k++)if(!fixd[k])fvel[k]*=zeta;
            double ke=kinetic();fdiss+=(ke0+before_second_damping)*(1.-zeta*zeta);
            totalsteps++;ftime+=dt;
            if(s%100==0)record(hist,2,stage,en,0.);
            if(s%500==0){printf("FULL_DYNAMIC stage=%d step=%ld time_us=%.8g P=%.9g U=%.6g kinetic=%.6g cuts=%d lastcut=%ld wall=%.1f\n",stage,s,ftime*ftimeunit*1e6,reaction()*fFunit,en*fEunit,ke*fEunit,stage_cuts,lastcut,omp_get_wtime()-wall);fflush(stdout);}
            if((ckpt_interval>0&&(s+1)%ckpt_interval==0)||s+1==test_stop||omp_get_wtime()-wall>wallmax){
                save_phase_checkpoint(argv[2],stage,en,0.,1,s+1,stage_cuts,lastcut,hold_us,dt,fdamping);
            }
            if(ckpt_interval>0&&(s+1)%ckpt_interval==0&&getenv("FULL_STOP_FILE")){
                FILE *stop=fopen(getenv("FULL_STOP_FILE"),"r");
                if(stop){fclose(stop);printf("GRACEFUL_STOP_REQUEST_RECEIVED=1\n");status=9;break;}
            }
            if(s+1==test_stop){status=9;break;}

            if(micro_enabled&&s+1>=micro_next&&s+1<nsteps){
                micro_next=s+1+micro_stride;
                double frac=fabs(ffracture-micro_fract0)/fmax(micro_preU,1e-20);
                if(s-lastcut>=micro_quiet&&ke/fmax(en,1e-20)<=.001&&frac<=.01){
                    if(!micro_udyn){micro_udyn=malloc(24*N);micro_ueq=malloc(24*N);if(!micro_udyn||!micro_ueq)exit(99);}
                    memcpy(micro_udyn,u,24*N);double dynamic_energy=en,eq_energy,eq_res;
                    full_equilibrium(fdelta,&eq_energy,&eq_res);strain_update();
                    double excess=(ke+dynamic_energy-eq_energy)/fmax(eq_energy,1e-20);
                    int accept=eq_res<1e-7&&pc7_rmax<.99&&excess>=-1e-10&&excess<=.005;
                    printf("MICRO_RELAX_TRIAL stage=%d elapsed_us=%.12g fracture_fraction=%.12g KE_over_U=%.12g excess_over_Ueq=%.12g static_rmax=%.12g accepted=%d\n",stage,(s+1)*dt*ftimeunit*1e6,frac,ke/fmax(dynamic_energy,1e-20),excess,pc7_rmax,accept);fflush(stdout);
                    if(accept){memcpy(micro_ueq,u,24*N);micro_eq_res=eq_res;micro_accepted=1;actual_stop_step=s+1;}
                    /* Restore the exact physical transient. The end-of-stage
                     * checkpoint must contain its real velocity and energy,
                     * never the tentative equilibrium with a dynamic velocity. */
                    memcpy(u,micro_udyn,24*N);full_force(u,fgrad,&en,1);
                    if(accept)break;
                }
            }
            if(!isfinite(en)||en*fEunit>100.){status=5;break;}
            if(omp_get_wtime()-wall>wallmax){status=6;break;}
        }
        if(status>=5)break;
        /* End-of-hold equilibrium is an explicit quasi-static load-stage limit.
         * Kinetic energy removed here is recorded, never hidden in fracture work.
         * Hold-duration sensitivity is required before treating an arrest as final.
         */
        char dynamic_prefix[1024];snprintf(dynamic_prefix,sizeof dynamic_prefix,"%s_burst",argv[2]);
        save_phase_checkpoint(dynamic_prefix,stage,en,0.,1,actual_stop_step,stage_cuts,lastcut,hold_us,dt,fdamping);
        double removed=kinetic(),before_relax=en;memset(fvel,0,3*N*8);
        if(micro_accepted){
            memcpy(u,micro_ueq,24*N);full_force(u,fgrad,&en,1);res=micro_eq_res;
            printf("ADAPTIVE_MICRO_ACCEPTED stage=%d actual_dynamic_us=%.12g maximum_hold_us=%.12g no_material_or_loading_change=1\n",stage,actual_stop_step*dt*ftimeunit*1e6,hold_us);fflush(stdout);
        }else full_equilibrium(fdelta,&en,&res);
        fdiss+=removed+before_relax-en;
        free(micro_udyn);free(micro_ueq);
        strain_update();record(hist,3,stage,en,res);
        save_settled_checkpoint(argv[2],stage,en,res);
        printf("FULL_BURST_END stage=%d P=%.9g rmax=%.9g cuts=%d removed_kinetic_J=%.9g\n",stage,reaction()*fFunit,pc7_rmax,stage_cuts,removed*fEunit);fflush(stdout);
        if(res>1e-7){status=7;break;}
        if(fdelta>=delta_max*(1-1e-12)){status=1;break;}
        if(omp_get_wtime()-wall>wallmax){status=6;break;}
    }
    fclose(hist);fclose(ev);
    snprintf(fn,sizeof fn,"%s_state.bin",argv[2]);FILE *state=fopen(fn,"wb");
    fwrite(&N,8,1,state);fwrite(&nb,8,1,state);fwrite(&nsup,8,1,state);fwrite(u,8,3*N,state);fwrite(alive,1,nb,state);fwrite(pc7_used,4,N,state);fwrite(sw,8,nsup,state);fclose(state);
    printf("GPU_FORCE_TOTAL calls=%ld seconds=%.9g\n",gpu_calls,gpu_seconds);
    printf("FULL_SCREEN_TOTAL calls=%lld skipped=%lld\n",screen_calls,screen_skipped);
    printf("LOCAL_CA_TOTAL checked=%lld skipped=%lld exact_reference_visibility=1\n",localca_checked,localca_skipped);
    printf("FULL_DONE status=%d stages_limit=%d steps=%ld halfopening_mm=%.9g wall=%.3f\n",status,maxstage,totalsteps,fdelta*fh*500,omp_get_wtime()-wall);fflush(stdout);
    return status==1?0:status+40;
}
