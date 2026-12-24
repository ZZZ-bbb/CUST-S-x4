// Check matched FFN acceleration on both channel widths in FP32.
// Input is row-major per pixel. CUDA tiles preserve the channel order.
#define K extern "C" __global__
#define F __device__ __forceinline__
F float gelu(float x){return 0.5f*x*(1.0f+erff(0.7071067811865475f*x));}

template<int C,int H>
F void lift(const float *__restrict__ src,const float *__restrict__ w,const float *__restrict__ b,
    float *__restrict__ out,int n){
    const int T=threadIdx.x,col=T%16,row=T/16,first=blockIdx.x*H;
    const int V=(C+15)/16,R=H/16;
    __shared__ float a[29*(H+1)],weight[29*(C+1)];
    #pragma unroll
    for(int j=T;j<H*29;j+=256){
        int p=j/29,k=j%29;
        a[k*(H+1)+p]=first+p<n?src[first*29+j]:0.f;
    }
    #pragma unroll
    for(int j=T;j<C*29;j+=256)weight[(j%29)*(C+1)+j/29]=w[j];
    __syncthreads();
    float z[R][V]={};
    #pragma unroll 4
    for(int k=0;k<29;k++){
        float q[V];
        #pragma unroll
        for(int v=0;v<V;v++){
            int c=col+16*v;
            q[v]=c<C?weight[k*(C+1)+c]:0.f;
        }
        #pragma unroll
        for(int r=0;r<R;r++){
            float value=a[k*(H+1)+row+16*r];
            #pragma unroll
            for(int v=0;v<V;v++)z[r][v]=fmaf(value,q[v],z[r][v]);
        }
    }
    #pragma unroll
    for(int v=0;v<V;v++){
        int c=col+v*16;
        if(c<C){
            float add=b[c];
            #pragma unroll
            for(int r=0;r<R;r++){
                int p=first+row+16*r;
                if(p<n)out[p*C+c]=gelu(z[r][v]+add);
            }
        }
    }
}

template<int C,int H>
F void reduce(const float *__restrict__ src,const float *__restrict__ w,const float *__restrict__ b,
    const float *__restrict__ base,float *__restrict__ out,int n){
    const int T=threadIdx.x,c=T%32,row=T/32,first=blockIdx.x*H;
    const int R=H/8;
    __shared__ float a[C*(H+1)],weight[C*33];
    #pragma unroll 4
    for(int j=T;j<H*C;j+=256){
        int p=j/C,k=j%C;
        a[k*(H+1)+p]=first+p<n?src[first*C+j]:0.f;
    }
    #pragma unroll
    for(int j=T;j<C*30;j+=256)weight[(j%C)*33+j/C]=w[j];
    __syncthreads();
    if(c>=30)return;
    float z[R]={};
    #pragma unroll 4
    for(int k=0;k<C;k++){
        float q=weight[k*33+c];
        #pragma unroll
        for(int r=0;r<R;r++){
            float v=a[k*(H+1)+row+8*r];
            z[r]=fmaf(v,q,z[r]);
        }
    }
    float add=b[c];
    #pragma unroll
    for(int r=0;r<R;r++){
        int p=first+row+r*8;
        if(p<n)out[p*30+c]=base[p*30+c]+(z[r]+add);
    }
}
#define START(C,H) K void lift_##C##_##H(const float *x,const float *w,const float *b,float *y,int n){lift<C,H>(x,w,b,y,n);}
#define END(C,H) K void reduce_##C##_##H(const float *x,const float *w,const float *b,const float *s,float *y,int n){reduce<C,H>(x,w,b,s,y,n);}
START(48,64)
START(48,128)
START(48,192)
START(60,64)
START(60,128)
START(60,192)
END(48,32)
END(48,64)
END(48,96)
END(60,32)
END(60,64)
END(60,96)
