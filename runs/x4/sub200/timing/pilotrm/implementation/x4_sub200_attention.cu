// Forward-only spatial self-attention with 24 channels. Statistics are accumulated
// in FP32 using a running row maximum. No attention matrix is written to DRAM.
#define K extern "C" __global__
#define FULL 0xffffffffu
template<int ROWS,int COLS>
__device__ __forceinline__ void attention(const float *qkv,float *out,int length,int side2){
    const int R=ROWS/16,C=COLS/16;
    const int device_row=blockIdx.x/((side2+ROWS-1)/ROWS);
    const int i=(blockIdx.x%((side2+ROWS-1)/ROWS))*ROWS;
    const int base=device_row*side2;
    const int T=threadIdx.x,col=T%16,row=T/16;
    __shared__ float sq[24*(ROWS+1)];
    __shared__ float shared[COLS*(ROWS+1)];
    __shared__ float sv[COLS*24];
    static_assert(COLS*(ROWS+1)>=24*(COLS+1),"capacity");
    float maximum[R],total[R]={},acc[R][2]={};
    #pragma unroll
    for(int r=0;r<R;r++)maximum[r]=-1.e30f;
    for(int k=T;k<ROWS*24;k+=256){
        int c=k%24,j=k/24;
        sq[c*(ROWS+1)+j]=i+j<side2?qkv[(base+i+j)*24+c]:0.f;
    }
    for(int j0=0;j0<side2;j0+=COLS){
        for(int k=T;k<COLS*24;k+=256){
            int c=k%24,j=k/24;
            int offset=(base+j0+j+length)*24+c;
            bool inside=j0+j<side2;
            shared[c*(COLS+1)+j]=inside?qkv[offset]:0.f;
            sv[k]=inside?qkv[offset+length*24]:0.f;
        }
        __syncthreads();
        float score[R][C]={};
        #pragma unroll 4
        for(int d=0;d<24;d++){
            float keys[C];
            #pragma unroll
            for(int k=0;k<C;k++)keys[k]=shared[d*(COLS+1)+col+16*k];
            #pragma unroll
            for(int r=0;r<R;r++){
                float q=sq[d*(ROWS+1)+row+16*r];
                #pragma unroll
                for(int k=0;k<C;k++)score[r][k]=fmaf(q,keys[k],score[r][k]);
            }
        }
        __syncthreads();
        #pragma unroll
        for(int r=0;r<R;r++){
            float m=maximum[r];
            #pragma unroll
            for(int k=0;k<C;k++){
                score[r][k]=j0+col+16*k<side2?score[r][k]*0.18257418583505536f:-1.e30f;
                m=fmaxf(m,score[r][k]);
            }
            #pragma unroll
            for(int s=8;s>0;s>>=1)m=fmaxf(m,__shfl_xor_sync(FULL,m,s,16));
            float scale=j0?expf(maximum[r]-m):0.f;
            float sum=0.f;
            #pragma unroll
            for(int k=0;k<C;k++){
                float a=expf(score[r][k]-m);
                shared[(col+16*k)*(ROWS+1)+row+16*r]=a;
                sum+=a;
            }
            #pragma unroll
            for(int s=8;s>0;s>>=1)sum+=__shfl_xor_sync(FULL,sum,s,16);
            maximum[r]=m;
            total[r]=fmaf(total[r],scale,sum);
            acc[r][0]*=scale;
            acc[r][1]*=scale;
        }
        __syncthreads();
        #pragma unroll 8
        for(int k=0;k<COLS;k++){
            float a=sv[k*24+col],b=col<8?sv[k*24+16+col]:0.f;
            #pragma unroll
            for(int r=0;r<R;r++){
                float w=shared[k*(ROWS+1)+row+16*r];
                acc[r][0]=fmaf(w,a,acc[r][0]);
                acc[r][1]=fmaf(w,b,acc[r][1]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int r=0;r<R;r++){
        int u=i+row+16*r;
        if(u<side2){
            int k=(base+u)*24+col;
            float inv=1.f/total[r];
            out[k]=acc[r][0]*inv;
            if(col<8)out[k+16]=acc[r][1]*inv;
        }
    }
}
K void win64(const float *qkv,float *out,int length,int side2){attention<64,64>(qkv,out,length,side2);}
K void win32(const float *qkv,float *out,int length,int side2){attention<32,128>(qkv,out,length,side2);}
K void win48(const float *qkv,float *out,int length,int side2){attention<48,128>(qkv,out,length,side2);}
