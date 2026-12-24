// Fused projections for the original CUST halo and shared zero-halo routes.
// One 64-token group per CTA. The 29 key channels are already layer-normalized.
// Only integer gather/scatter indices are shared between layers.
#define F __device__ __forceinline__
#define K extern "C" __global__
#define FULL 0xffffffffu
F float sum32(float x){
    #pragma unroll
    for(int s=16;s>0;s>>=1)x+=__shfl_xor_sync(FULL,x,s);
    return x;
}
F float normalize(float v,int c){
    float mean=sum32(c<30?v:0.f)*(1.f/30.f);
    float z=c<30?v-mean:0;
    float var=sum32(z*z)*(1.f/30.f);
    return z*rsqrtf(var+1.e-6f);
}
F float sigmoid(float x){return 1.0f/(1.0f+expf(-x));}

template<int FLANK>
F void gemm_attention(const float *__restrict__ norm,const int *__restrict__ rows,const int *__restrict__ ids,
    const float *__restrict__ weight,const float *__restrict__ bias,float *out,
    const float *__restrict__ proj,const float *__restrict__ bias2,
    const float *__restrict__ residual,const int *__restrict__ where,float *features){
    const int T=threadIdx.x,col=T&15,row=T>>4;
    const int start=blockIdx.x*64;
    const int L=64+2*FLANK,C=L/16;
    const int left=start-FLANK,origin=start&~4095;
    static_assert(FLANK==0||FLANK==16,"Supported neighborhood");
    // During the input projection arena holds [29x89 weights] + [29x(L+1) keys].
    // Once projected, those weights can be overwritten with the 29x65 queries.
    __shared__ float arena[64*L+512],val[32*L];
    __shared__ int lab[L];
    float *queries=arena,*keys=arena+2720;
    if(T<L)lab[T]=(unsigned)(left+T-origin)<4096u?ids[left+T]:-1;
    #pragma unroll
    for(int j=T;j<29*89;j+=256)arena[(j%29)*89+j/29]=weight[j];
    #pragma unroll
    for(int i=T;i<L*32;i+=256){
        int j=i>>5,c=i&31;
        if(c<29)keys[c*(L+1)+j]=(unsigned)(left+j-origin)<4096u?norm[rows[left+j]*30+c]:0.f;
    }
    __syncthreads();
    float qvg[4][6]={},halo[2][2]={};
    #pragma unroll 4
    for(int d=0;d<29;d++){
        float b[4];
        #pragma unroll
        for(int r=0;r<4;r++)b[r]=keys[d*(L+1)+row+16*r+FLANK];
        #pragma unroll
        for(int j=0;j<6;j++){
            const int c=col+(j%2)*16;
            const int k=(j<2?0:j<4?29:59)+c;
            float w=arena[d*89+min(k,88)];
            #pragma unroll
            for(int r=0;r<4;r++)qvg[r][j]=fmaf(b[r],w,qvg[r][j]);
            if(FLANK==16 && (j==2||j==3)){
                halo[0][j-2]=fmaf(keys[d*(L+1)+row],w,halo[0][j-2]);
                halo[1][j-2]=fmaf(keys[d*(L+1)+row+80],w,halo[1][j-2]);
            }
        }
    }
    __syncthreads();
    float gate[4][2];
    #pragma unroll
    for(int j=0;j<2;j++){
        int c=col+j*16;
        float qb=c<29?bias[c]:0.f;
        float vb=c<30?bias[29+c]:0.f;
        float gb=c<30?bias[59+c]:0.f;
        if(FLANK==16){
            val[row*32+c]=(c<30&&lab[row]>=0)?halo[0][j]+vb:0.f;
            val[(row+80)*32+c]=(c<30&&lab[row+80]>=0)?halo[1][j]+vb:0.f;
        }
        #pragma unroll
        for(int r=0;r<4;r++){
            int k=row+16*r;
            if(c<29)queries[c*65+k]=qvg[r][j]+qb;
            val[(k+FLANK)*32+c]=c<30?qvg[r][2+j]+vb:0.f;
            gate[r][j]=sigmoid(qvg[r][4+j]+gb);
        }
    }
    __syncthreads();
    float a[4][C]={};
    #pragma unroll 4
    for(int k=0;k<29;k++){
        float v[C];
        #pragma unroll
        for(int j=0;j<C;j++)v[j]=keys[k*(L+1)+col+16*j];
        #pragma unroll
        for(int r=0;r<4;r++){
            float q=queries[k*65+row+16*r];
            #pragma unroll
            for(int j=0;j<C;j++)a[r][j]=fmaf(q,v[j],a[r][j]);
        }
    }
    __syncthreads();
    #pragma unroll
    for(int r=0;r<4;r++){
        float top=-1.e4f;
        const int q=row+16*r;
        int id=lab[q+FLANK];
        #pragma unroll
        for(int j=0;j<C;j++){
            a[r][j]=id==lab[col+16*j]?a[r][j]*0.18257418583505536f:-1.e4f;
            top=fmaxf(a[r][j],top);
        }
        #pragma unroll
        for(int k=8;k>0;k>>=1)top=fmaxf(top,__shfl_xor_sync(FULL,top,k,16));
        float den=0.f;
        #pragma unroll
        for(int j=0;j<C;j++){
            a[r][j]=expf(a[r][j]-top);
            den+=a[r][j];
        }
        #pragma unroll
        for(int k=8;k>0;k>>=1)den+=__shfl_xor_sync(FULL,den,k,16);
        float inv=1.f/den;
        #pragma unroll
        for(int j=0;j<C;j++)arena[(col+16*j)*65+q]=a[r][j]*inv;
    }
    __syncthreads();
    float accum[4][2]={};
    #pragma unroll 8
    for(int j=0;j<L;j++){
        float v1=val[j*32+col],v2=val[j*32+col+16];
        #pragma unroll
        for(int r=0;r<4;r++){
            float w=arena[j*65+row+16*r];
            accum[r][0]=fmaf(w,v1,accum[r][0]);
            accum[r][1]=fmaf(w,v2,accum[r][1]);
        }
    }
    __syncthreads();
    #pragma unroll
    for(int r=0;r<4;r++){
        int i=row+16*r;
        #pragma unroll
        for(int j=0;j<2;j++){
            int c=col+j*16;
            if(c<30){
                float z=accum[r][j]*gate[r][j];
                val[i*32+c]=z;
            }
        }
    }
    // Fuse the output projection and inverse permutation. Reflected keys
    // were valid for attention, but have no destination in the image.
    #pragma unroll
    for(int i=T;i<900;i+=256)arena[(i%30)*32+i/30]=proj[i];
    __syncthreads();
    const int lane=T%32;
    float y[8]={};
    #pragma unroll 5
    for(int d=0;d<30;d++){
        float w=lane<30?arena[d*32+lane]:0.f;
        #pragma unroll
        for(int r=0;r<8;r++){
            int j=T/32+r*8;
            y[r]=fmaf(w,val[j*32+d],y[r]);
        }
    }
    float bias_out=lane<30?bias2[lane]:0.f;
    #pragma unroll 2
    for(int j=0;j<8;j++){
        int k=T/32+j*8;
        int p=where[start+k];
        if(p>=0){
            float v=lane<30?residual[p*30+lane]+(y[j]+bias_out):0.f;
            float u=normalize(v,lane);
            if(lane<30)out[p*30+lane]=v;
            if(lane<29)features[p*29+lane]=u;
        }
    }
}
#define JOIN(NAME,HALO) K void NAME(const float *norm,const int *rows,const int *ids,const float *weight,const float *bias,float *out, \
    const float *proj,const float *bias2,const float *residual,const int *where,float *features){ \
    gemm_attention<HALO>(norm,rows,ids,weight,bias,out,proj,bias2,residual,where,features); }
JOIN(cluster0,0)
JOIN(cluster16,16)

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
LAUNCH(128,16,128)
LAUNCH(256,8,128)
