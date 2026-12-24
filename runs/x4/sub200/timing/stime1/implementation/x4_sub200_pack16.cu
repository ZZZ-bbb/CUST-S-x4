// Trial specializations for a 16 x 16 position kernel. The input src maps
// each window element to its feature pixel, including transposed partitions.
#define K extern "C" __global__
#define D __device__ __forceinline__
template <int ROWS>
D void pack_tile(const float *__restrict__ x,const int *__restrict__ src,
                 const float *__restrict__ extra,const float *__restrict__ pe,
                 const float *__restrict__ bias,float *__restrict__ qkv,float *__restrict__ pos,int length){
    const int c=threadIdx.x%32;
    const int warp=threadIdx.x/32;
    const int start=blockIdx.x*16*ROWS;
    const int row0=(start/16)%16;
    __shared__ float tile[(ROWS+2)*16*32];
    #pragma unroll
    for(int j=0;j<(ROWS+2)*2;j++){
        int local=warp+j*8;
        int row=row0+local/16-1;
        if(c<30){
            float val=0.f;
            if((unsigned)row<16u)val=x[src[start+local-16]*108+c];
            tile[local*32+c]=val;
        }
    }
    __syncthreads();
    #pragma unroll 2
    for(int j=0;j<ROWS*2;j++){
        int local=warp+j*8;
        int i=start+local;
        int offset=(local+16)*32;
        int col=local%16;
        int row=row0+local/16;
        if(c<24){
            int t=src[i]*108;
            float q=tile[offset+c];
            #pragma unroll
            for(int k=0;k<6;k++)q=fmaf(extra[c*6+k],tile[offset+24+k],q);
            qkv[i*24+c]=q;
            qkv[(length+i)*24+c]=x[t+30+c];
            qkv[(2*length+i)*24+c]=x[t+54+c];
        }
        if(c<30){
            float v=0.f;
            #pragma unroll
            for(int dy=-1;dy<=1;dy++){
                #pragma unroll
                for(int dx=-1;dx<=1;dx++){
                    if((unsigned)(col+dx)<16u && (unsigned)(row+dy)<16u)
                        v=fmaf(tile[offset+(dy*16+dx)*32+c],pe[c*9+3*(dy+1)+dx+1],v);
                }
            }
            pos[i*30+c]=v+bias[c];
        }
    }
}
#define PACK(N) K void pack##N(const float *x,const int *src,const float *extra,const float *pe,const float *bias,float *qkv,float *pos,int length){pack_tile<N>(x,src,extra,pe,bias,qkv,pos,length);}
PACK(2)
PACK(4)
PACK(8)
PACK(16)

// One warp per 2x2 pixel group, using 16 samples to evaluate 36 products.
// No inter-warp synchronization or shared-memory backing is needed.
K void packreg(const float *__restrict__ x,const int *__restrict__ src,const float *__restrict__ extra,
               const float *__restrict__ pe,const float *__restrict__ bias,
               float *__restrict__ qkv,float *__restrict__ pos,int length){
    const int c=threadIdx.x%32;
    const int quad=blockIdx.x*8+threadIdx.x/32;
    const int origin=(quad/64)*256;
    const int y=2*((quad/8)%8);
    const int z=2*(quad%8);
    if(c>=30)return;
    float patch[4][4];
    #pragma unroll
    for(int r=0;r<4;r++){
        #pragma unroll
        for(int k=0;k<4;k++){
            const int i=y+r-1,j=z+k-1;
            patch[r][k]=(unsigned)i<16u && (unsigned)j<16u?x[src[origin+i*16+j]*108+c]:0.f;
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        #pragma unroll
        for(int k=0;k<2;k++){
            int i=origin+(y+r)*16+z+k;
            if(c<24){
                int t=src[i]*108;
                float q=patch[r+1][k+1];
                #pragma unroll
                for(int a=0;a<6;a++)q=fmaf(extra[c*6+a],x[t+24+a],q);
                qkv[i*24+c]=q;
                qkv[(length+i)*24+c]=x[t+30+c];
                qkv[(2*length+i)*24+c]=x[t+54+c];
            }
            float v=0.f;
            #pragma unroll
            for(int a=0;a<3;a++){
                #pragma unroll
                for(int b=0;b<3;b++)
                    v=fmaf(patch[r+a][k+b],pe[c*9+3*a+b],v);
            }
            pos[i*30+c]=v+bias[c];
        }
    }
}
