// Microbenchmark for exact 128-token stripes and full 256-token windows.
// The two dots share SRAM. Read a full half-window before rescaling the
// running numerator, and skip all tail masks at these exact sequence sizes.
#define K extern "C" __global__
#define FULL 0xffffffffu
template<int N,int W,int TILE>
__device__ __forceinline__ void halfblock(const float *__restrict__ in,float *__restrict__ out,int length){
    static_assert((N==128||N==256) && (W==8||W==16) && (TILE==64||TILE==128),"shape");
    const int T=threadIdx.x, col=T%16, row=T/16;
    const int base=(blockIdx.x/(N/64))*N;
    const int start=blockIdx.x*64;
    const int H=256/W, R=64/H, V=(24+W-1)/W, C=TILE/16;
    __shared__ float tile[TILE*65],value[TILE*24];
    float numer[R][V]={};
    float maxrow[4],denom[4]={};
    // Tile first holds 24x64 query coefficients + 24xTILE key coefficients.
    // Then stores 64xTILE stable softmax weights. Only scale must be exchanged.
    __shared__ float adjust[64];
    #pragma unroll
    for(int u=0;u<4;u++)maxrow[u]=-1.e30f;
    #pragma unroll 1
    for(int k0=0;k0<N;k0+=TILE){
        #pragma unroll
        for(int i=T;i<64*24;i+=256){
            int d=i%24,t=i/24;
            tile[d*65+t]=in[24*start+i];
        }
        #pragma unroll
        for(int i=T;i<TILE*24;i+=256){
            int d=i%24,t=i/24;
            tile[24*65+d*(TILE+1)+t]=in[24*(base+k0+length)+i];
            value[i]=in[24*(base+k0+2*length)+i];
        }
        __syncthreads();
        float z[4][C]={};
        #pragma unroll 4
        for(int d=0;d<24;d++){
            float q[4];
            #pragma unroll
            for(int u=0;u<4;u++)q[u]=tile[d*65+row+16*u];
            #pragma unroll
            for(int v=0;v<C;v++){
                float k=tile[24*65+d*(TILE+1)+col+16*v];
                #pragma unroll
                for(int u=0;u<4;u++)z[u][v]=fmaf(q[u],k,z[u][v]);
            }
        }
        __syncthreads();
        #pragma unroll
        for(int u=0;u<4;u++){
            float m=maxrow[u];
            #pragma unroll
            for(int v=0;v<C;v++){
                z[u][v]*=0.18257418583505536f;
                m=fmaxf(m,z[u][v]);
            }
            #pragma unroll
            for(int delta=8;delta>0;delta/=2)m=fmaxf(m,__shfl_xor_sync(FULL,m,delta,16));
            float sum=0.f;
            #pragma unroll
            for(int v=0;v<C;v++){
                float p=expf(z[u][v]-m);
                tile[(col+16*v)*65+row+16*u]=p;
                sum+=p;
            }
            #pragma unroll
            for(int delta=8;delta>0;delta/=2)sum+=__shfl_xor_sync(FULL,sum,delta,16);
            float scale=k0==0?0.f:expf(maxrow[u]-m);
            if(col==0 && N>TILE)adjust[row+16*u]=scale;
            denom[u]=fmaf(denom[u],scale,sum);
            maxrow[u]=m;
        }
        __syncthreads();
        if(N>TILE && k0){
            #pragma unroll
            for(int u=0;u<R;u++){
                float w=adjust[T/W+u*H];
                #pragma unroll
                for(int v=0;v<V;v++)numer[u][v]*=w;
            }
        }
        #pragma unroll 8
        for(int j=0;j<TILE;j++){
            float elem[V];
            #pragma unroll
            for(int v=0;v<V;v++){
                int d=T%W+v*W;
                elem[v]=d<24?value[j*24+d]:0.f;
            }
            #pragma unroll
            for(int u=0;u<R;u++){
                float w=tile[65*j+T/W+u*H];
                #pragma unroll
                for(int v=0;v<V;v++)numer[u][v]=fmaf(w,elem[v],numer[u][v]);
            }
        }
        if(N>TILE)__syncthreads();
    }
    if(W==8){
        #pragma unroll
        for(int u=0;u<4;u++)if(!col)adjust[row+16*u]=denom[u];
        __syncthreads();
    }
    #pragma unroll
    for(int u=0;u<R;u++){
        int pos=T/W+u*H;
        float inv=1.f/(W==8?adjust[pos]:denom[u]);
        #pragma unroll
        for(int v=0;v<V;v++){
            int d=T%W+v*W;
            if(d<24)out[(start+pos)*24+d]=numer[u][v]*inv;
        }
    }
}
#define LAUNCH(N,W,T) K void special_##N##_##W##_##T(const float *x,float *out,int length){halfblock<N,W,T>(x,out,length);}
LAUNCH(128,8,64)
LAUNCH(128,8,128)
LAUNCH(128,16,64)
LAUNCH(128,16,128)
LAUNCH(256,8,64)
LAUNCH(256,8,128)
LAUNCH(256,16,64)
LAUNCH(256,16,128)
