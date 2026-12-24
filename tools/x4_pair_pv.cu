// A finite, two-column circuit for P V, V has 24 columns.
// Derived from the two-column example in section 2 of P. Uznanski,
// Thin Matrix Multiplication in O(N^2) Time, 16 Dec 2026.
// This is not the general asymptotic construction.
// Tiles store both row and column contractions, avoiding atomics and
// an intermediate tensor with a separate N by N panel for every pair.

static __forceinline__ __device__ float2 warp_reduce(float2 v) {
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        v.x += __shfl_down_sync(0xffffffff, v.x, i);
        v.y += __shfl_down_sync(0xffffffff, v.y, i);
    }
    return v;
}

// Grid: [ceil(s/32),ceil(s/32),batch*2]. Block: [32,8].
extern "C" __global__ void pair_terms(
    const float* __restrict__ p, const float2* __restrict__ v,
    float2* __restrict__ partial, int s) {
    const int n = 2*s;
    const int task = blockIdx.z;
    const int batch = task/2;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int start_i = blockIdx.y * 32;
    const int start_j = blockIdx.x * 32;
    const int j = start_j + lane;
    const int tiles = gridDim.x;
    const float* pr = p + (batch*n + (task%2)*s)*n;
    const float2* vr = v + batch*n*12;
    __shared__ float b[32][33];
    __shared__ float2 top[32][13], bottom[32][13];
    __shared__ float2 row[32][13], col[32][13];
    __shared__ float2 columns[8][32];

    // For each block row [A B], M1=A, M2=B^T, M3=A+B^T.
    #pragma unroll
    for (int z=0; z<4; ++z) {
        int t=warp+8*z, a=start_j+t, c=start_i+lane;
        b[t][lane]=(a<s && c<s) ? pr[a*n+s+c] : 0.f;
    }
    for (int idx=tid; idx<32*12; idx+=256) {
        int a=idx/12, k=idx%12;
        top[a][k]=(start_j+a < s) ? vr[(start_j+a)*12+k] : make_float2(0,0);
        bottom[a][k]=(start_i+a < s) ? vr[(s+start_i+a)*12+k] : make_float2(0,0);
    }
    __syncthreads();
    float a[4], t[4], sum[4];
    #pragma unroll
    for (int z=0; z<4; ++z) {
        int u=warp+8*z, i=start_i+u;
        a[z]=(i<s && j<s) ? pr[i*n+j] : 0.f;
        t[z]=b[lane][u];
        sum[z]=a[z]+t[z];
    }
    // k=12 carries the row/column sums of A and B^T, shared by all pairs.
    #pragma unroll 1
    for (int k=0;k<=12;++k) {
        float2 xy = k<12 ? top[lane][k] : make_float2(0,0);
        float2 vert=make_float2(0,0);
        #pragma unroll
        for (int z=0;z<4;++z) {
            const int u=warp+8*z;
            float2 r,c;
            if (k==12) {
                r=c=make_float2(a[z],t[z]);
            } else {
                const float2 uv=bottom[u][k];
                float m1=__fmul_rn(a[z],xy.x+uv.y);
                float m2=__fmul_rn(t[z],xy.y+uv.x);
                float m3=__fmul_rn(sum[z],xy.y+uv.y);
                r=make_float2(m1,m3-m2);
                c=make_float2(m2,m3-m1);
            }
            vert.x+=c.x;
            vert.y+=c.y;
            r=warp_reduce(r);
            if (lane==0) row[u][k]=r;
        }
        columns[warp][lane]=vert;
        __syncthreads();
        if (warp==0) {
            float2 r=columns[0][lane];
            #pragma unroll
            for (int w=1;w<8;++w) {
                r.x+=columns[w][lane].x;
                r.y+=columns[w][lane].y;
            }
            col[lane][k]=r;
        }
        __syncthreads();
    }
    const int row_offset=(task*2*tiles+blockIdx.x)*s*13;
    const int col_offset=((task*2+1)*tiles+blockIdx.y)*s*13;
    for (int idx=tid;idx<32*13;idx+=256) {
        int target=idx/13, k=idx%13;
        if (start_i+target<s) partial[row_offset+start_i*13+idx]=row[target][k];
        if (start_j+target<s) partial[col_offset+start_j*13+idx]=col[target][k];
    }
}

// Block: [16*13]. One thread per output channel pair plus one for sums.
extern "C" __global__ void pair_finish(
    const float2* __restrict__ partial, const float2* __restrict__ v,
    float2* __restrict__ out, int s) {
    const int task=blockIdx.y, tid=threadIdx.x;
    const int i=blockIdx.x*16+tid/13, k=tid%13, tiles=(s+31)/32;
    const int start=(task*2*tiles*s+i)*13+k;
    float2 row=make_float2(0,0),col=row;
    __shared__ float2 row_sum[16],col_sum[16];
    if (i<s) {
        for (int z=0;z<tiles;++z) {
            float2 r=partial[start+z*s*13];
            float2 c=partial[start+(z+tiles)*s*13];
            row.x+=r.x;row.y+=r.y;
            col.x+=c.x;col.y+=c.y;
        }
    }
    if (k==12) {
        row_sum[tid/13]=row;
        col_sum[tid/13]=col;
    }
    __syncthreads();
    if (i<s && k<12) {
        const float2 rs=row_sum[tid/13],cs=col_sum[tid/13];
        const int pos=((task/2)*2*s+i)*12+k;
        const float2 xy=v[pos], uv=v[pos+s*12];
        // Correct the extra terms introduced by the simultaneous contraction.
        float left=(row.x-rs.x*uv.y)+(col.x-cs.y*xy.y);
        float right=((row.y-(rs.x+rs.y)*uv.y)+rs.y*uv.x)
                   +((col.y-(cs.x+cs.y)*xy.y)+cs.x*xy.x);
        out[(task*s+i)*12+k]=make_float2(left,right);
    }
}
