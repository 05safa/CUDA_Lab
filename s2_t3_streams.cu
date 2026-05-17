// ============================================================
// Session 2 — Task 3: CUDA Streams & Async Pipeline
// ============================================================
// WHAT ARE CUDA STREAMS?
// ─────────────────────────────────────────────────────────────
// A CUDA stream is a queue of GPU operations that execute in order.
// Operations in *different* streams may run concurrently if the GPU
// has available resources.
//
// KEY APIs used here:
//   cudaMallocHost()       — allocate pinned (page-locked) host memory.
//                            The GPU DMA engine can read pinned memory
//                            directly; pageable memory must first be
//                            copied to an internal pinned staging buffer.
//   cudaMemcpyAsync()      — enqueue a DMA transfer into a stream.
//                            Returns immediately; DMA runs in background.
//   cudaStreamSynchronize()— block the CPU until a stream is empty.
//
// PIPELINE IDEA:
//   Split the matrix row-range into NCHUNKS chunks.
//   For chunk k, using stream[k % NSTREAMS]:
//     1. Async copy row_ptr, col_idx, val for chunk k → device
//     2. Launch SpMV kernel for chunk k
//     3. Async copy result y_chunk → host
//
//   While chunk k is running on the GPU, the CPU can start
//   setting up chunk k+1 transfer → compute → copy overlap.
//
//                 Stream 0:  H2D-0 | Kernel-0 | D2H-0
//                 Stream 1:         H2D-1 | Kernel-1 | D2H-1
//                                           (overlap!)
//
// PINNED MEMORY IS REQUIRED for async overlap.  If h_val is in
// pageable memory cudaMemcpyAsync silently falls back to sync copy.
// ─────────────────────────────────────────────────────────────

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <sys/stat.h>

#define CUDA_CHECK(call) \
  do{cudaError_t _e=(call);if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA err %s:%d %s\n",__FILE__,__LINE__, \
    cudaGetErrorString(_e));exit(1);}}while(0)

#define NSTREAMS 4
#define NCHUNKS  16    // divide matrix rows into this many chunks

// ══════════════════════════════════════════════════════════════
// Reuse thread-per-row kernel from Task 1 (inline here)
// ══════════════════════════════════════════════════════════════
__global__ void spmv_tpr(
    int M,
    const int*   __restrict__ row_ptr,
    const int*   __restrict__ col_idx,
    const float* __restrict__ val,
    const float* __restrict__ x,
    float* __restrict__       y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    float acc = 0.0f;
    for (int j = row_ptr[row]; j < row_ptr[row+1]; ++j)
        acc += val[j] * x[col_idx[j]];
    y[row] = acc;
}

// ──────────────────────────────────────────────────────────────
// CSR reader (simplified — same as Task 1)
// ──────────────────────────────────────────────────────────────
typedef struct {
    int M, N, nnz;
    int*   row_ptr;
    int*   col_idx;
    float* val;
} CSR;

static CSR* read_mtx(const char* path)
{
    FILE* f = fopen(path,"r");
    if(!f){fprintf(stderr,"Cannot open %s\n",path);exit(1);}
    char line[256]; int symmetric=0;
    while(fgets(line,sizeof(line),f)){
        if(line[0]=='%'){if(strstr(line,"symmetric"))symmetric=1;continue;}
        break;
    }
    int M,N,nnz_file; sscanf(line,"%d %d %d",&M,&N,&nnz_file);
    int*   cr=(int*)  malloc(2*nnz_file*sizeof(int));
    int*   cc=(int*)  malloc(2*nnz_file*sizeof(int));
    float* cv=(float*)malloc(2*nnz_file*sizeof(float));
    int total=0;
    for(int i=0;i<nnz_file;++i){
        int r,c; float v=1.f;
        fscanf(f,"%d %d %f",&r,&c,&v); r--;c--;
        cr[total]=r;cc[total]=c;cv[total]=v;++total;
        if(symmetric&&r!=c){cr[total]=c;cc[total]=r;cv[total]=v;++total;}
    }
    fclose(f);
    int nnz=total;
    int* rc=(int*)calloc(M,sizeof(int));
    for(int i=0;i<nnz;++i)rc[cr[i]]++;
    int* rp=(int*)malloc((M+1)*sizeof(int)); rp[0]=0;
    for(int i=0;i<M;++i)rp[i+1]=rp[i]+rc[i];
    int* ci=(int*)  malloc(nnz*sizeof(int));
    float* vv=(float*)malloc(nnz*sizeof(float));
    int* pos=(int*)calloc(M,sizeof(int));
    for(int i=0;i<nnz;++i){
        int r=cr[i],p=rp[r]+pos[r]++;ci[p]=cc[i];vv[p]=cv[i];
    }
    free(cr);free(cc);free(cv);free(rc);free(pos);
    CSR* m=(CSR*)malloc(sizeof(CSR));
    m->M=M;m->N=N;m->nnz=nnz;m->row_ptr=rp;m->col_idx=ci;m->val=vv;
    printf("Loaded %s: %d×%d nnz=%d\n",path,M,N,nnz);
    return m;
}

int main(void)
{
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s\n", prop.name);
    printf("\n=== SESSION 2 TASK 3: 3-Stream Async SpMV Pipeline ===\n\n");

    // Use cant_1 for streaming demo (large but uniform)
    CSR* h = read_mtx("/work/matrices/cant_1.mtx");
    int M = h->M, N = h->N, nnz = h->nnz;

    // ── Allocate PINNED host memory ──
    // pinned = the OS will not swap these pages out.
    // The GPU DMA engine can then copy directly without an intermediate
    // staging buffer, enabling true async overlap.
    float *h_x, *h_y_seq, *h_y_async;
    int   *h_row_ptr, *h_col_idx;
    float *h_val;
    CUDA_CHECK(cudaMallocHost(&h_x,       N    * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_y_seq,   M    * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_y_async, M    * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_row_ptr, (M+1)* sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h_col_idx, nnz  * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h_val,     nnz  * sizeof(float)));

    memcpy(h_row_ptr, h->row_ptr, (M+1)*sizeof(int));
    memcpy(h_col_idx, h->col_idx, nnz  *sizeof(int));
    memcpy(h_val,     h->val,     nnz  *sizeof(float));
    for(int i=0;i<N;++i) h_x[i]=1.0f;

    // ── Allocate device buffers (full matrix + x + y) ──
    int   *d_row_ptr, *d_col_idx;
    float *d_val, *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_row_ptr, (M+1)*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_idx,  nnz  *sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_val,      nnz  *sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x,        N    *sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,        M    *sizeof(float)));

    // ── SEQUENTIAL baseline ──
    // Copy everything in one shot, run kernel, copy back
    CUDA_CHECK(cudaMemcpy(d_row_ptr, h_row_ptr, (M+1)*sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, h_col_idx,  nnz  *sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val,     h_val,       nnz  *sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,       h_x,         N    *sizeof(float), cudaMemcpyHostToDevice));

    // Warm-up
    {int blk=256,grd=(M+blk-1)/blk;
     spmv_tpr<<<grd,blk>>>(M,d_row_ptr,d_col_idx,d_val,d_x,d_y);
     CUDA_CHECK(cudaDeviceSynchronize());}

    cudaEvent_t s,e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));

    int REPS=10;
    CUDA_CHECK(cudaEventRecord(s));
    for(int r=0;r<REPS;++r){
        int blk=256,grd=(M+blk-1)/blk;
        spmv_tpr<<<grd,blk>>>(M,d_row_ptr,d_col_idx,d_val,d_x,d_y);
    }
    CUDA_CHECK(cudaEventRecord(e)); CUDA_CHECK(cudaEventSynchronize(e));
    float ms_seq; CUDA_CHECK(cudaEventElapsedTime(&ms_seq,s,e)); ms_seq/=REPS;
    CUDA_CHECK(cudaMemcpy(h_y_seq, d_y, M*sizeof(float), cudaMemcpyDeviceToHost));
    printf("Sequential SpMV (kernel only, data pre-loaded): %.4f ms\n", ms_seq);

    // ── Now measure full pipeline including H2D transfer ──
    // Sequential full (no streams):
    CUDA_CHECK(cudaEventRecord(s));
    for(int r=0;r<REPS;++r){
        CUDA_CHECK(cudaMemcpy(d_row_ptr,h_row_ptr,(M+1)*sizeof(int),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_col_idx,h_col_idx,nnz*sizeof(int),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_val,h_val,nnz*sizeof(float),cudaMemcpyHostToDevice));
        int blk=256,grd=(M+blk-1)/blk;
        spmv_tpr<<<grd,blk>>>(M,d_row_ptr,d_col_idx,d_val,d_x,d_y);
        CUDA_CHECK(cudaMemcpy(h_y_seq,d_y,M*sizeof(float),cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaEventRecord(e)); CUDA_CHECK(cudaEventSynchronize(e));
    float ms_seq_full; CUDA_CHECK(cudaEventElapsedTime(&ms_seq_full,s,e)); ms_seq_full/=REPS;
    printf("Sequential full (H2D + kernel + D2H):           %.4f ms\n", ms_seq_full);

    // ── PIPELINED with NSTREAMS streams ──
    //
    // We divide rows into NCHUNKS.  Chunk i uses stream[i % NSTREAMS].
    // For each chunk we need its own device buffers because the streams
    // run concurrently — they can't share the same device memory.
    //
    // For simplicity we pre-allocate per-stream device buffers
    // (enough for the largest chunk) and per-chunk device buffers for
    // col_idx/val (since chunks have variable nnz).

    cudaStream_t streams[NSTREAMS];
    for(int s2=0;s2<NSTREAMS;++s2)
        CUDA_CHECK(cudaStreamCreate(&streams[s2]));

    // Chunk boundaries (rows per chunk)
    int rows_per_chunk = (M + NCHUNKS - 1) / NCHUNKS;

    // Per-stream device buffers for y (output)
    float* d_y_s[NSTREAMS];
    for(int s2=0;s2<NSTREAMS;++s2)
        CUDA_CHECK(cudaMalloc(&d_y_s[s2], rows_per_chunk * sizeof(float)));

    // Per-chunk device buffers (row_ptr slice + col_idx slice + val slice)
    int**   d_rp_c  = (int**)  malloc(NCHUNKS*sizeof(int*));
    int**   d_ci_c  = (int**)  malloc(NCHUNKS*sizeof(int*));
    float** d_val_c = (float**)malloc(NCHUNKS*sizeof(float*));
    int*    chunk_rows   = (int*)malloc(NCHUNKS*sizeof(int));
    int*    chunk_nnz    = (int*)malloc(NCHUNKS*sizeof(int));
    int*    chunk_row0   = (int*)malloc(NCHUNKS*sizeof(int));

    for(int c=0;c<NCHUNKS;++c){
        int row0 = c * rows_per_chunk;
        int row1 = row0 + rows_per_chunk; if(row1>M)row1=M;
        int nrows = row1 - row0;
        int nnz_c = h_row_ptr[row1] - h_row_ptr[row0];
        chunk_rows[c] = nrows;
        chunk_nnz[c]  = nnz_c;
        chunk_row0[c] = row0;
        CUDA_CHECK(cudaMalloc(&d_rp_c[c],  (nrows+1)*sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ci_c[c],   nnz_c   *sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_val_c[c],  nnz_c   *sizeof(float)));
    }

    // Rebuild row_ptr relative to chunk start
    int** h_rp_chunk = (int**)malloc(NCHUNKS*sizeof(int*));
    for(int c=0;c<NCHUNKS;++c){
        int nrows = chunk_rows[c];
        int row0  = chunk_row0[c];
        int base  = h_row_ptr[row0];
        h_rp_chunk[c] = (int*)malloc((nrows+1)*sizeof(int));
        for(int i=0;i<=nrows;++i)
            h_rp_chunk[c][i] = h_row_ptr[row0+i] - base;
    }

    // Warm-up pipeline
    for(int c=0;c<NCHUNKS;++c){
        int si = c % NSTREAMS;
        int row0 = chunk_row0[c], nrows=chunk_rows[c], nnz_c=chunk_nnz[c];
        int base = h_row_ptr[row0];
        CUDA_CHECK(cudaMemcpyAsync(d_rp_c[c], h_rp_chunk[c], (nrows+1)*sizeof(int), cudaMemcpyHostToDevice, streams[si]));
        CUDA_CHECK(cudaMemcpyAsync(d_ci_c[c], h_col_idx+base, nnz_c*sizeof(int),   cudaMemcpyHostToDevice, streams[si]));
        CUDA_CHECK(cudaMemcpyAsync(d_val_c[c],h_val    +base, nnz_c*sizeof(float), cudaMemcpyHostToDevice, streams[si]));
        int blk=256,grd=(nrows+blk-1)/blk;
        spmv_tpr<<<grd,blk,0,streams[si]>>>(nrows,d_rp_c[c],d_ci_c[c],d_val_c[c],d_x,d_y_s[si]);
        CUDA_CHECK(cudaMemcpyAsync(h_y_async+row0, d_y_s[si], nrows*sizeof(float), cudaMemcpyDeviceToHost, streams[si]));
    }
    for(int s2=0;s2<NSTREAMS;++s2) CUDA_CHECK(cudaStreamSynchronize(streams[s2]));

    CUDA_CHECK(cudaEventRecord(s));
    for(int rep=0;rep<REPS;++rep){
        for(int c=0;c<NCHUNKS;++c){
            int si = c % NSTREAMS;
            int row0 = chunk_row0[c], nrows=chunk_rows[c], nnz_c=chunk_nnz[c];
            int base = h_row_ptr[row0];
            CUDA_CHECK(cudaMemcpyAsync(d_rp_c[c], h_rp_chunk[c], (nrows+1)*sizeof(int), cudaMemcpyHostToDevice, streams[si]));
            CUDA_CHECK(cudaMemcpyAsync(d_ci_c[c], h_col_idx+base, nnz_c*sizeof(int),   cudaMemcpyHostToDevice, streams[si]));
            CUDA_CHECK(cudaMemcpyAsync(d_val_c[c],h_val    +base, nnz_c*sizeof(float), cudaMemcpyHostToDevice, streams[si]));
            int blk=256,grd=(nrows+blk-1)/blk;
            spmv_tpr<<<grd,blk,0,streams[si]>>>(nrows,d_rp_c[c],d_ci_c[c],d_val_c[c],d_x,d_y_s[si]);
            CUDA_CHECK(cudaMemcpyAsync(h_y_async+row0, d_y_s[si], nrows*sizeof(float), cudaMemcpyDeviceToHost, streams[si]));
        }
        for(int s2=0;s2<NSTREAMS;++s2) CUDA_CHECK(cudaStreamSynchronize(streams[s2]));
    }
    CUDA_CHECK(cudaEventRecord(e)); CUDA_CHECK(cudaEventSynchronize(e));
    float ms_async; CUDA_CHECK(cudaEventElapsedTime(&ms_async,s,e)); ms_async/=REPS;
    printf("Pipelined (%d streams, %d chunks):               %.4f ms\n",
           NSTREAMS, NCHUNKS, ms_async);

    // Correctness
    double max_err=0;
    for(int i=0;i<M;++i){double d=fabs(h_y_async[i]-h_y_seq[i]);if(d>max_err)max_err=d;}
    printf("Correctness (async vs sequential): max_err=%e  %s\n",
           max_err, max_err<1e-3?"[PASS]":"[FAIL]");

    double overlap_ratio = ms_seq_full / ms_async;
    printf("\nOverlap ratio (seq_full / pipelined): %.2fx\n", overlap_ratio);
    printf("Ideal overlap = NSTREAMS = %d × (if transfer and compute balance)\n", NSTREAMS);

    mkdir("/work/output", 0755);
    FILE* jf = fopen("/work/output/streams_results.json","w");
    if(jf){
        fprintf(jf,
            "{\n"
            "  \"nstreams\":%d,\"nchunks\":%d,\n"
            "  \"seq_kernel_only_ms\":%.4f,\n"
            "  \"seq_full_ms\":%.4f,\n"
            "  \"pipelined_ms\":%.4f,\n"
            "  \"overlap_ratio\":%.2f,\n"
            "  \"max_err\":%e\n"
            "}\n",
            NSTREAMS, NCHUNKS,
            ms_seq, ms_seq_full, ms_async, overlap_ratio, max_err);
        fclose(jf);
        printf("Results written to /work/output/streams_results.json\n");
    }

    for(int s2=0;s2<NSTREAMS;++s2) CUDA_CHECK(cudaStreamDestroy(streams[s2]));
    for(int c=0;c<NCHUNKS;++c){
        CUDA_CHECK(cudaFree(d_rp_c[c]));
        CUDA_CHECK(cudaFree(d_ci_c[c]));
        CUDA_CHECK(cudaFree(d_val_c[c]));
        free(h_rp_chunk[c]);
    }
    for(int s2=0;s2<NSTREAMS;++s2) CUDA_CHECK(cudaFree(d_y_s[s2]));
    free(d_rp_c); free(d_ci_c); free(d_val_c);
    free(chunk_rows); free(chunk_nnz); free(chunk_row0);
    free(h_rp_chunk);
    CUDA_CHECK(cudaFree(d_row_ptr)); CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_val)); CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFreeHost(h_x)); CUDA_CHECK(cudaFreeHost(h_y_seq));
    CUDA_CHECK(cudaFreeHost(h_y_async)); CUDA_CHECK(cudaFreeHost(h_row_ptr));
    CUDA_CHECK(cudaFreeHost(h_col_idx)); CUDA_CHECK(cudaFreeHost(h_val));
    free(h->row_ptr); free(h->col_idx); free(h->val); free(h);
    CUDA_CHECK(cudaEventDestroy(s)); CUDA_CHECK(cudaEventDestroy(e));
    return 0;
}
