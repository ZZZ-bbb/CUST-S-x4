// FP32 CUST inference. Contiguous HWC feature maps, single image, no tensor cores.
// All shapes and dtypes are checked by x4_sub200_cuda.py before launch.
#define D __device__ __forceinline__
#define K extern "C" __global__
#define FULL 0xffffffffu
#define IDX int k=blockIdx.x*blockDim.x+threadIdx.x
D float sum32(float x){
    #pragma unroll
    for(int s=16;s>0;s>>=1)x+=__shfl_xor_sync(FULL,x,s);
    return x;
}
D float sigmoid(float x){return 1.0f/(1.0f+expf(-x));}
D float gelu(float x){return 0.5f*x*(1.0f+erff(0.7071067811865475f*x));}
D float normalize(float v,int c){
    float mean=sum32(c<30?v:0.f)*(1.f/30.f);
    float z=c<30?v-mean:0;
    float var=sum32(z*z)*(1.f/30.f);
    return z*rsqrtf(var+1.e-6f);
}
template<int SIZE,int STEP>
D float dw(const float *__restrict__ t,const float *__restrict__ w,int y,int x,int c,int h,int width,int dim){
    float u=0.f;
    #pragma unroll
    for(int i=0;i<SIZE;i++){
        int yy=y+(i-SIZE/2)*STEP;
        #pragma unroll
        for(int j=0;j<SIZE;j++){
            int xx=x+(j-SIZE/2)*STEP;
            if((unsigned)yy<(unsigned)h && (unsigned)xx<(unsigned)width)
                u=fmaf(t[(yy*width+xx)*dim+c],w[(c*SIZE+i)*SIZE+j],u);
        }
    }
    return u;
}

K void pos_norm(const float *x,const float *w,const float *b,const float *g,const float *a,
                float *skip,float *norm,int H,int W){
    IDX;
    int p=k>>5,c=k&31;
    if(p>=H*W)return;
    float y=0.f;
    if(c<30){
        y=x[p*30+c]+(b[c]+dw<3,1>(x,w,p/W,p%W,c,H,W,30));
        skip[p*30+c]=y;
    }
    float n=normalize(y,c);
    if(c<30)norm[p*30+c]=n*g[c]+a[c];
}

K void regroup(const float *x,const int *loc,float *group,float *means,int N){
    // Each warp sums one 8x8 cell. One CTA of eight warps processes a window.
    int p=blockIdx.x*64, c=threadIdx.x&31;
    int lane=threadIdx.x>>5;
    __shared__ float tmp[8][32];
    float v=0.f;
    if(c<30){
        #pragma unroll
        for(int j=0;j<8;j++){
            int z=p+lane+8*j;
            float a=x[loc[z]*30+c];
            group[z*30+c]=a;
            v+=a;
        }
        tmp[lane][c]=v;
    }
    __syncthreads();
    if(threadIdx.x<30){
        float r=0.f;
        #pragma unroll
        for(int i=0;i<8;i++)r+=tmp[i][c];
        means[blockIdx.x*30+c]=r*(1.f/64.f);
    }
}

K void argmax64(const float *s,int *labels,int N){
    IDX;
    int c=k&31,p=k>>5;
    if(p>=N)return;
    float a=s[p*64+c],b=s[p*64+c+32];
    int j=b>a?c+32:c;
    a=fmaxf(a,b);
    #pragma unroll
    for(int d=16;d>0;d>>=1){
        float r=__shfl_xor_sync(FULL,a,d);
        int i=__shfl_xor_sync(FULL,j,d);
        if(r>a || (r==a && i<j)){a=r;j=i;}
    }
    if(!c)labels[p]=j;
}

K void pack_sorted(const float *x,const long long *index,const int *inv,
                   float *sorted,int *where,int N){
    IDX;
    int q=k>>5,c=k&31;
    if(q>=N)return;
    int p=(q&~4095)+(int)index[q];
    if(c<29)sorted[q*29+c]=x[p*30+c];
    if(c==0)where[q]=inv[p];
}

template<int FLANK>
D void cana_impl(const float *x,const float *qvg,const int *ids,float *out,int N){
    // A CTA covers 64 query rows and up to 96 keys, masked by cluster ID.
    // 16x16 threads each hold four rows of the affinity matrix.
    const int L=64+2*FLANK, C=L/16;
    __shared__ float arena[64*L+512];
    __shared__ float val[L*32];
    __shared__ int lab[L];
    float *queries=arena, *keys=arena+65*29;
    const int T=threadIdx.x,col=T&15,row=T>>4;
    const int start=blockIdx.x*64;
    const int left=start-FLANK;
    const int parent=start&~4095;
    if(T<L){
        int k=left+T;
        lab[T]=(unsigned)(k-parent)<4096u ? ids[k]:-1;
    }
    for(int i=T;i<64*32;i+=256){
        int j=i>>5,c=i&31;
        if(c<29)queries[c*65+j]=qvg[(start+j)*89+c];
    }
    for(int i=T;i<L*32;i+=256){
        int j=i>>5,c=i&31,p=left+j;
        bool valid=(unsigned)(p-parent)<4096u;
        if(c<29)keys[c*(L+1)+j]=valid?x[p*29+c]:0.f;
        val[j*32+c]=(valid&&c<30)?qvg[p*89+29+c]:0.f;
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
    #pragma unroll
    for(int r=0;r<4;r++){
        int q=start+row+16*r;
        #pragma unroll
        for(int j=0;j<2;j++){
            int c=col+j*16;
            if(c<30)out[q*30+c]=accum[r][j]*sigmoid(qvg[q*89+59+c]);
        }
    }
}
#define CANA(F) K void cana##F(const float *x,const float *qvg,const int *ids,float *out,int N){cana_impl<F>(x,qvg,ids,out,N);}
CANA(16)
CANA(8)
CANA(0)

K void cluster_res(const float *x,const float *z,const int *where,float *res,float *norm,int N){
    IDX;
    int q=k>>5,c=k&31;
    if(q>=N)return;
    int p=where[q];if(p<0)return;
    float v=c<30?x[p*30+c]+z[q*30+c]:0.f;
    float y=normalize(v,c);
    if(c<30)res[p*30+c]=v;
    if(c<29)norm[p*29+c]=y;
}
K void ffn_dw(const float *t,const float *w,float *out,int H,int W,int C){
    IDX;
    if(k>=H*W*C)return;
    int p=k/C,c=k%C;
    out[k]=t[k]+dw<5,1>(t,w,p/W,p%W,c,H,W,C);
}
// One block handles 8x8 pixels x 16 channels. Each thread accumulates
// a 2x2 square in row-major weight order. The halo is zero outside the image.
template<int KSIZE,bool SKIP>
D void tiled_dw(const float *t,const float *w,float *out,int H,int W,int C){
    const int S=KSIZE+7;
    __shared__ float sh[S*S*16];
    int ct=(C+15)/16,tx=(W+7)/8;
    int g=blockIdx.x/ct;
    int y0=8*(g/tx), x0=8*(g%tx);
    int p=threadIdx.x/16, m=threadIdx.x%16,c=(blockIdx.x%ct)*16+m;
    for(int j=p;j<S*S;j+=16){
        int y=y0+j/S-KSIZE/2,x=x0+j%S-KSIZE/2;
        bool valid=c<C && (unsigned)y<(unsigned)H && (unsigned)x<(unsigned)W;
        sh[16*j+m]=valid?t[(y*W+x)*C+c]:0.f;
    }
    __syncthreads();
    if(c>=C)return;
    const int y=p/4*2, x=p%4*2;
    if(y0+y>=H || x0+x>=W)return;
    float acc[2][2]={};
    #pragma unroll
    for(int i=0;i<KSIZE;i++){
        #pragma unroll
        for(int j=0;j<KSIZE;j++){
            float a=w[(c*KSIZE+i)*KSIZE+j];
            #pragma unroll
            for(int u=0;u<2;u++){
                #pragma unroll
                for(int v=0;v<2;v++){
                    float z=sh[((y+u+i)*S+x+v+j)*16+m];
                    acc[u][v]=fmaf(z,a,acc[u][v]);
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int yy=y0+y+i,xx=x0+x+j;
            if(yy<H && xx<W){
                float z=SKIP?sh[((y+i+KSIZE/2)*S+x+j+KSIZE/2)*16+m]:0.f;
                out[(yy*W+xx)*C+c]=acc[i][j]+z;
            }
        }
    }
}
K void tiled5(const float *t,const float *w,float *out,int H,int W,int C){tiled_dw<5,true>(t,w,out,H,W,C);}
K void tiled3(const float *t,const float *w,float *out,int H,int W,int C){tiled_dw<3,false>(t,w,out,H,W,C);}
K void pool2(const float *x,float *pool,int H,int W){
    IDX;
    int p=k/30,c=k%30,h=H/2,w=W/2;
    if(p>=h*w)return;
    int i=p/w,j=p%w;
    int u=i*H/h,v=j*W/w;
    int a=((i+1)*H+h-1)/h,b=((j+1)*W+w-1)/w;
    float y=0;
    for(int yy=u;yy<a;yy++)
        for(int xx=v;xx<b;xx++)y+=x[(yy*W+xx)*30+c];
    pool[k]=y/(a-u)/(b-v);
}
D float up(const float *x,int c,int y,int w,int ih,int iw,int H,int W){
    float a=fmaxf(0.f,(float(ih)/float(H))*(y+.5f)-.5f);
    float b=fmaxf(0.f,(float(iw)/float(W))*(w+.5f)-.5f);
    int j=(int)a,i=(int)b;
    int j2=min(j+1,ih-1),i2=min(i+1,iw-1);
    float u=a-j,v=b-i;
    float p=x[(j*iw+i)*30+c]*(1.f-v)+x[(j*iw+i2)*30+c]*v;
    float q=x[(j2*iw+i)*30+c]*(1.f-v)+x[(j2*iw+i2)*30+c]*v;
    return p*(1.f-u)+q*u;
}
K void errors(const float *x,const float *d2,const float *d4,
              const float *w0,const float *b0,const float *w1,const float *b1,
              float *err,float *gate,int H,int W){
    IDX;
    int p=k>>5,c=k&31;
    if(p>=H*W)return;
    float a=0.f,b=0.f;
    if(c<30){
        int y=p/W,x0=p%W;
        float v=up(d2,c,y,x0,H/2,W/2,H,W);
        float q=up(d4,c,y,x0,H/4,W/4,H,W);
        a=x[p*30+c]-v;
        b=v-q;
        err[p*30+c]=a+b;
        a=fabsf(a);
        b=fabsf(b);
    }
    float s=0.f;
    #pragma unroll
    for(int j=0;j<7;j++){
        float t=c<30?a*w0[j*60+c]+b*w0[j*60+30+c]:0.f;
        t=sum32(t);
        if(c==0)s+=gelu(t+b0[j])*w1[j];
    }
    if(c==0)gate[p]=sigmoid(s+b1[0]);
}
K void refine(const float *x,const float *w,float *out,int H,int W){
    IDX;
    if(k>=H*W*30)return;
    int p=k/30,c=k%30;
    out[k]=gelu(dw<3,2>(x,w,p/W,p%W,c,H,W,30));
}
K void gate_norm(const float *x,const float *z,const float *gate,float *res,float *norm,int N){
    IDX;int p=k>>5,c=k&31;
    if(p>=N)return;
    float u=c<30?x[p*30+c]+gate[p]*z[p*30+c]:0.f;
    float y=normalize(u,c);
    if(c<30)res[p*30+c]=u;
    if(c<29)norm[p*29+c]=y;
}
K void patch_pack(const float *x,const int *src,const float *extra,const float *pe,const float *bias,
                  float *qkv,float *pos,int L,int side){
    IDX;int p=k>>5,c=k&31;
    if(p>=L)return;
    int t=src[p],i=(p/side)%side,j=p%side;
    if(c<24){
        float q=x[t*108+c];
        #pragma unroll
        for(int a=0;a<6;a++)q=fmaf(extra[c*6+a],x[t*108+24+a],q);
        qkv[p*24+c]=q;
        qkv[(L+p)*24+c]=x[t*108+30+c];
        qkv[(2*L+p)*24+c]=x[t*108+54+c];
    }
    if(c<30){
        float y=0;
        #pragma unroll
        for(int v=-1;v<=1;v++){
            #pragma unroll
            for(int u=-1;u<=1;u++){
                if((unsigned)(i+v)<(unsigned)side && (unsigned)(j+u)<(unsigned)side)
                    y=fmaf(x[src[p+v*side+u]*108+c],pe[c*9+3*(v+1)+u+1],y);
            }
        }
        pos[p*30+c]=y+bias[c];
    }
}

K void patch_merge(const float *z,const float *pos,const float *expand,const int *take,
                   const float *w,const float *gate,const float *res,float *out,float *skip,int N,int M){
    IDX;int p=k>>5,c=k&31;
    if(p>=N)return;
    float q=0.f,a=0.f,scale=w[p];
    int m=0;
    for(int j=0;j<M;j++){
        int t=take[p*M+j];if(t<0)break;
        if(c<24)q+=z[t*24+c];
        if(c<30)a+=pos[t*30+c];
        m++;
    }
    #pragma unroll
    for(int j=0;j<6;j++){
        float r=sum32(c<24?expand[j*24+c]*q:0.f);
        if(c==24+j)q=r;
    }
    if(c<30){
        out[p*30+c]=(q+a)*(gelu(gate[p*108+78+c])*scale);
        skip[p*30+c]=res[p*30+c]*(m*scale);
    }
}
K void norm_only(const float *x,float *norm,int N){
    IDX;int p=k>>5,c=k&31;
    if(p>=N)return;
    float u=c<30?x[p*30+c]:0.f;
    float y=normalize(u,c);
    if(c<29)norm[p*29+c]=y;
}
K void add_norm(const float *x,const float *z,float *res,float *norm,int N){
    IDX;int p=k>>5,c=k&31;
    if(p>=N)return;
    float u=c<30?x[p*30+c]+z[p*30+c]:0.f;
    float y=normalize(u,c);
    if(c<30)res[p*30+c]=u;
    if(c<29)norm[p*29+c]=y;
}

// Forward-only spatial self-attention with 24 channels. Statistics are accumulated
// in FP32 using a running row maximum. No attention matrix is written to DRAM.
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
