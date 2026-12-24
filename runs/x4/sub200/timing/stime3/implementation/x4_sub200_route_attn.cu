// Fused projections for shared, sorted CUST groups without a halo.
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

template<int POST>
F void gemm_attention(const float *__restrict__ norm,const int *__restrict__ rows,const int *__restrict__ ids,
    const float *__restrict__ weight,const float *__restrict__ bias,float *out,
    const float *__restrict__ proj,const float *__restrict__ bias2,
    const float *__restrict__ residual,const int *__restrict__ where,float *features){
    const int T=threadIdx.x,col=T&15,row=T>>4;
    const int start=blockIdx.x*64;
    const int L=64,C=4,FLANK=0;
    // During the input projection arena holds [29x89 weights] + [29x65 keys].
    // Once projected, those weights can be overwritten with the 29x65 queries.
    __shared__ float arena[4608],val[2048];
    __shared__ int lab[64];
    float *queries=arena,*keys=arena+2720;
    if(T<64)lab[T]=ids[start+T];
    #pragma unroll
    for(int j=T;j<29*89;j+=256)arena[(j%29)*89+j/29]=weight[j];
    #pragma unroll
    for(int i=T;i<64*32;i+=256){
        int j=i>>5,c=i&31;
        if(c<29)keys[c*65+j]=norm[rows[start+j]*30+c];
    }
    __syncthreads();
    float qvg[4][6]={};
    #pragma unroll 4
    for(int d=0;d<29;d++){
        float b[4];
        #pragma unroll
        for(int r=0;r<4;r++)b[r]=keys[d*65+row+16*r];
        #pragma unroll
        for(int j=0;j<6;j++){
            const int c=col+(j%2)*16;
            const int k=(j<2?0:j<4?29:59)+c;
            float w=arena[d*89+min(k,88)];
            #pragma unroll
            for(int r=0;r<4;r++)qvg[r][j]=fmaf(b[r],w,qvg[r][j]);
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
        #pragma unroll
        for(int r=0;r<4;r++){
            int k=row+16*r;
            if(c<29)queries[c*65+k]=qvg[r][j]+qb;
            val[k*32+c]=c<30?qvg[r][2+j]+vb:0.f;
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
    if(POST)__syncthreads();
    #pragma unroll
    for(int r=0;r<4;r++){
        int i=row+16*r;
        #pragma unroll
        for(int j=0;j<2;j++){
            int c=col+j*16;
            if(c<30){
                float z=accum[r][j]*gate[r][j];
                if(POST)val[i*32+c]=z;
                else out[(start+i)*30+c]=z;
            }
        }
    }
    if(!POST)return;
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
K void route_attn(const float *norm,const int *rows,const int *ids,const float *weight,const float *bias,float *out){
    gemm_attention<0>(norm,rows,ids,weight,bias,out,nullptr,nullptr,nullptr,nullptr,nullptr);
}
K void route_all(const float *norm,const int *rows,const int *ids,const float *weight,const float *bias,float *out,
    const float *proj,const float *bias2,const float *residual,const int *where,float *features){
    gemm_attention<1>(norm,rows,ids,weight,bias,out,proj,bias2,residual,where,features);
}
