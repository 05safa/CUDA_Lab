// ============================================================
// Session 2 — Tasks 1 & 2: Sparse Matrix-Vector Multiply (SpMV)
// CSR format, thread-per-row and warp-per-row variants
// ============================================================
// WHAT IS CSR?
// ─────────────────────────────────────────────────────────────
// Compressed Sparse Row (CSR) stores a sparse matrix with 3 arrays:
//   val[]:    non-zero values in row-major order
//   col_idx[]:column index of each val[]
//   row_ptr[]:row_ptr[i]..row_ptr[i+1]-1 is the range in val/col_idx
//             for row i.  row_ptr has M+1 entries; nnz = row_ptr[M].
//
// SpMV: y = A * x
//   for each row i:
//     y[i] = sum_{j=row_ptr[i]}^{row_ptr[i+1]-1} val[j] * x[col_idx[j]]
//
// IRREGULARITY PROBLEM:
//   Different rows have different numbers of non-zeros (nnz_row).
//   With thread-per-row, one thread might do 1 multiply while another
//   does 10000 — the warp stalls on the slow thread (divergence + load
//   imbalance).  Warp-per-row distributes one row's work across all
//   32 threads in a warp, reducing the imbalance.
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

// ═══════════════════════════════════════════════════════════════
//  MATRIX MARKET READER
//  Reads .mtx files (coordinate format) and builds CSR arrays.
// ═══════════════════════════════════════════════════════════════
typedef struct {
    int   M, N, nnz;
    int*  row_ptr;   // size M+1
    int*  col_idx;   // size nnz
    float* val;      // size nnz
} CSRMatrix;

static CSRMatrix* read_mtx(const char* path)
{
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }

    char line[256];
    int symmetric = 0;
    // Skip comments / header
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '%') {
            if (strstr(line, "symmetric")) symmetric = 1;
            continue;
        }
        break;
    }

    int M, N, nnz_file;
    sscanf(line, "%d %d %d", &M, &N, &nnz_file);

    // Read COO entries
    int*   coo_r = (int*)  malloc(2 * nnz_file * sizeof(int));
    int*   coo_c = (int*)  malloc(2 * nnz_file * sizeof(int));
    float* coo_v = (float*)malloc(2 * nnz_file * sizeof(float));
    int total = 0;

    for (int i = 0; i < nnz_file; ++i) {
        int r, c; float v = 1.0f;
        // Pattern-only matrices may not have value column
        int ret = fscanf(f, "%d %d %f", &r, &c, &v);
        if (ret < 2) { fprintf(stderr,"Parse error row %d\n",i); exit(1); }
        r--; c--;  // 1-indexed → 0-indexed
        coo_r[total] = r; coo_c[total] = c; coo_v[total] = v; ++total;
        if (symmetric && r != c) {
            coo_r[total] = c; coo_c[total] = r; coo_v[total] = v; ++total;
        }
    }
    fclose(f);

    int nnz = total;

    // Sort COO by row (simple counting sort)
    int* row_count = (int*)calloc(M, sizeof(int));
    for (int i = 0; i < nnz; ++i) row_count[coo_r[i]]++;

    int* row_ptr = (int*)malloc((M+1)*sizeof(int));
    row_ptr[0] = 0;
    for (int i = 0; i < M; ++i) row_ptr[i+1] = row_ptr[i] + row_count[i];

    int* col_idx = (int*)  malloc(nnz * sizeof(int));
    float* val   = (float*)malloc(nnz * sizeof(float));
    int* row_pos = (int*)calloc(M, sizeof(int));

    for (int i = 0; i < nnz; ++i) {
        int r = coo_r[i];
        int pos = row_ptr[r] + row_pos[r]++;
        col_idx[pos] = coo_c[i];
        val[pos]     = coo_v[i];
    }

    free(coo_r); free(coo_c); free(coo_v);
    free(row_count); free(row_pos);

    CSRMatrix* mat = (CSRMatrix*)malloc(sizeof(CSRMatrix));
    mat->M = M; mat->N = N; mat->nnz = nnz;
    mat->row_ptr = row_ptr;
    mat->col_idx = col_idx;
    mat->val     = val;

    printf("  Loaded %s: %d×%d, nnz=%d (symmetric=%d)\n",
           path, M, N, nnz, symmetric);
    return mat;
}

static void free_csr(CSRMatrix* m)
{
    free(m->row_ptr); free(m->col_idx); free(m->val); free(m);
}

// ──────────────────────────────────────────────────────────────
//  Row statistics (stddev/mean = coefficient of variation)
// ──────────────────────────────────────────────────────────────
static void row_stats(const CSRMatrix* m, const char* name)
{
    double sum = 0.0, sum2 = 0.0;
    int min_r = m->nnz, max_r = 0;
    for (int i = 0; i < m->M; ++i) {
        int len = m->row_ptr[i+1] - m->row_ptr[i];
        sum  += len;
        sum2 += (double)len * len;
        if (len < min_r) min_r = len;
        if (len > max_r) max_r = len;
    }
    double mean   = sum  / m->M;
    double var    = sum2 / m->M - mean * mean;
    double stddev = sqrt(var > 0 ? var : 0);
    double cv     = stddev / (mean > 0 ? mean : 1);

    printf("  [%s] row-length: min=%d max=%d mean=%.1f stddev=%.1f CV=%.2f\n",
           name, min_r, max_r, mean, stddev, cv);
    printf("  CV (stddev/mean) is the irregularity metric — higher = more unbalanced\n");
}

// ══════════════════════════════════════════════════════════════
//  TASK 1 — Thread-per-row SpMV
//
//  One thread handles the entire dot-product for one row.
//  Simple but the warp is idle while the slowest thread finishes.
// ══════════════════════════════════════════════════════════════
__global__ void spmv_thread_per_row(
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
    int start = row_ptr[row];
    int end   = row_ptr[row + 1];
    for (int j = start; j < end; ++j)
        acc += val[j] * x[col_idx[j]];
    y[row] = acc;
}

// ══════════════════════════════════════════════════════════════
//  TASK 2 — Warp-per-row SpMV with butterfly reduction
//
//  Each warp (32 threads) collaborates on ONE row.
//  The row's non-zeros are split across the 32 threads.
//  After each thread accumulates its partial sum, we use
//  __shfl_down_sync to perform a tree reduction across the warp:
//
//    Step 1: thread i adds its value to thread i+16
//    Step 2: thread i adds its value to thread i+8
//    ...until thread 0 holds the full row sum.
//
//  No shared memory needed — shuffle reads another thread's
//  register directly (warp-level communication).
//
//  WHY THIS HELPS for irregular matrices:
//    With thread-per-row, a row with 10000 non-zeros stalls
//    its entire warp while the single thread iterates.
//    With warp-per-row, those 10000 iterations are split 32-ways
//    → ~312 iterations each → same latency regardless of row length.
// ══════════════════════════════════════════════════════════════
__global__ void spmv_warp_per_row(
    int M,
    const int*   __restrict__ row_ptr,
    const int*   __restrict__ col_idx,
    const float* __restrict__ val,
    const float* __restrict__ x,
    float* __restrict__       y)
{
    // Global warp ID = which row we process
    int warp_id  = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane     = threadIdx.x & 31;   // 0..31 within warp

    if (warp_id >= M) return;

    int start = row_ptr[warp_id];
    int end   = row_ptr[warp_id + 1];

    float acc = 0.0f;
    // Each lane handles elements at positions (start + lane, start + lane+32, ...)
    for (int j = start + lane; j < end; j += 32)
        acc += val[j] * x[col_idx[j]];

    // ── Butterfly (warp shuffle) reduction ──
    // Full mask: all 32 lanes participate
    unsigned int mask = 0xffffffff;
    acc += __shfl_down_sync(mask, acc, 16);
    acc += __shfl_down_sync(mask, acc,  8);
    acc += __shfl_down_sync(mask, acc,  4);
    acc += __shfl_down_sync(mask, acc,  2);
    acc += __shfl_down_sync(mask, acc,  1);
    // Lane 0 now holds the sum for the entire row
    if (lane == 0) y[warp_id] = acc;
}

// ──────────────────────────────────────────────────────────────
//  CPU reference SpMV
// ──────────────────────────────────────────────────────────────
static void spmv_cpu(const CSRMatrix* m, const float* x, float* y)
{
    for (int i = 0; i < m->M; ++i) {
        float acc = 0.0f;
        for (int j = m->row_ptr[i]; j < m->row_ptr[i+1]; ++j)
            acc += m->val[j] * x[m->col_idx[j]];
        y[i] = acc;
    }
}

// ──────────────────────────────────────────────────────────────
//  Run both kernels on one matrix, collect results
// ──────────────────────────────────────────────────────────────
static void bench_csr(CSRMatrix* h, const char* name,
                      char* json_buf, int json_buf_size)
{
    int M = h->M, N = h->N, nnz = h->nnz;

    // Allocate and copy to device
    int   *d_row_ptr, *d_col_idx;
    float *d_val, *d_x, *d_y1, *d_y2;
    CUDA_CHECK(cudaMalloc(&d_row_ptr, (M+1)*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_idx,  nnz  *sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_val,      nnz  *sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x,        N    *sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y1,       M    *sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y2,       M    *sizeof(float)));

    // Host x vector (all ones for simplicity)
    float *h_x   = (float*)malloc(N * sizeof(float));
    float *h_y1  = (float*)malloc(M * sizeof(float));
    float *h_y2  = (float*)malloc(M * sizeof(float));
    float *h_ref = (float*)malloc(M * sizeof(float));
    for (int i = 0; i < N; ++i) h_x[i] = 1.0f;

    CUDA_CHECK(cudaMemcpy(d_row_ptr, h->row_ptr, (M+1)*sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, h->col_idx, nnz*sizeof(int),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val,     h->val,     nnz*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,       h_x,        N*sizeof(float),   cudaMemcpyHostToDevice));

    // CPU reference
    spmv_cpu(h, h_x, h_ref);

    // ── Task 1: thread-per-row ──
    int blk1 = 256;
    int grd1 = (M + blk1 - 1) / blk1;
    spmv_thread_per_row<<<grd1,blk1>>>(M,d_row_ptr,d_col_idx,d_val,d_x,d_y1);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t s,e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    int REPS = 100;
    CUDA_CHECK(cudaEventRecord(s));
    for(int r=0;r<REPS;++r)
        spmv_thread_per_row<<<grd1,blk1>>>(M,d_row_ptr,d_col_idx,d_val,d_x,d_y1);
    CUDA_CHECK(cudaEventRecord(e)); CUDA_CHECK(cudaEventSynchronize(e));
    float ms1; CUDA_CHECK(cudaEventElapsedTime(&ms1,s,e)); ms1/=REPS;

    CUDA_CHECK(cudaMemcpy(h_y1, d_y1, M*sizeof(float), cudaMemcpyDeviceToHost));
    double err1=0; for(int i=0;i<M;++i){double d=fabs(h_y1[i]-h_ref[i]);if(d>err1)err1=d;}
    double gflops1 = (2.0*nnz/1e9)/(ms1/1e3);
    printf("  thread-per-row: %.4f ms  %.3f GFLOPS  max_err=%e  %s\n",
           ms1, gflops1, err1, err1<1e-3?"[PASS]":"[FAIL]");

    // ── Task 2: warp-per-row ──
    // Each warp handles one row → need M warps → M*32 threads
    // Pack into blocks of 128 threads (= 4 warps)
    int blk2 = 128;
    int grd2 = (M * 32 + blk2 - 1) / blk2;
    spmv_warp_per_row<<<grd2,blk2>>>(M,d_row_ptr,d_col_idx,d_val,d_x,d_y2);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(s));
    for(int r=0;r<REPS;++r)
        spmv_warp_per_row<<<grd2,blk2>>>(M,d_row_ptr,d_col_idx,d_val,d_x,d_y2);
    CUDA_CHECK(cudaEventRecord(e)); CUDA_CHECK(cudaEventSynchronize(e));
    float ms2; CUDA_CHECK(cudaEventElapsedTime(&ms2,s,e)); ms2/=REPS;

    CUDA_CHECK(cudaMemcpy(h_y2, d_y2, M*sizeof(float), cudaMemcpyDeviceToHost));
    double err2=0; for(int i=0;i<M;++i){double d=fabs(h_y2[i]-h_ref[i]);if(d>err2)err2=d;}
    double gflops2 = (2.0*nnz/1e9)/(ms2/1e3);
    printf("  warp-per-row:   %.4f ms  %.3f GFLOPS  max_err=%e  %s\n",
           ms2, gflops2, err2, err2<1e-3?"[PASS]":"[FAIL]");

    printf("  Speedup warp-per-row vs thread-per-row: %.2fx\n", ms1/ms2);

    // Append JSON
    snprintf(json_buf + strlen(json_buf),
             json_buf_size - strlen(json_buf),
             "  {\n"
             "    \"matrix\":\"%s\",\"M\":%d,\"N\":%d,\"nnz\":%d,\n"
             "    \"thread_per_row_ms\":%.4f,\"thread_per_row_gflops\":%.3f,\n"
             "    \"warp_per_row_ms\":%.4f,\"warp_per_row_gflops\":%.3f,\n"
             "    \"speedup\":%.2f\n"
             "  }",
             name, M, N, nnz, ms1, gflops1, ms2, gflops2, ms1/ms2);

    CUDA_CHECK(cudaEventDestroy(s)); CUDA_CHECK(cudaEventDestroy(e));
    CUDA_CHECK(cudaFree(d_row_ptr)); CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_val)); CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y1)); CUDA_CHECK(cudaFree(d_y2));
    free(h_x); free(h_y1); free(h_y2); free(h_ref);
}

// ──────────────────────────────────────────────────────────────
//  Synthetic matrix generator (fallback when .mtx not available)
//
//  uniform: every row has exactly nnz_per_row non-zeros
//  irregular: row i has (i % max_row_nnz) + 1 non-zeros
// ──────────────────────────────────────────────────────────────
static CSRMatrix* make_synthetic(int M, int avg_nnz, int irregular)
{
    CSRMatrix* mat = (CSRMatrix*)malloc(sizeof(CSRMatrix));
    mat->M = M; mat->N = M;

    mat->row_ptr = (int*)malloc((M + 1) * sizeof(int));
    mat->row_ptr[0] = 0;
    for (int i = 0; i < M; i++) {
        int rlen = irregular ? ((i % (2 * avg_nnz)) + 1) : avg_nnz;
        mat->row_ptr[i + 1] = mat->row_ptr[i] + rlen;
    }
    int nnz = mat->row_ptr[M];
    mat->nnz = nnz;
    mat->col_idx = (int*)  malloc(nnz * sizeof(int));
    mat->val     = (float*)malloc(nnz * sizeof(float));

    srand(42);
    for (int i = 0; i < M; i++) {
        int start = mat->row_ptr[i], end = mat->row_ptr[i + 1];
        for (int j = start; j < end; j++) {
            mat->col_idx[j] = rand() % M;
            mat->val[j]     = (float)rand() / RAND_MAX;
        }
    }
    printf("  [synthetic] %d×%d  nnz=%d  irregular=%d\n", M, M, nnz, irregular);
    return mat;
}

// ──────────────────────────────────────────────────────────────
//  bench_matrix variant that accepts an already-loaded CSRMatrix*
// ──────────────────────────────────────────────────────────────
static void bench_csr(CSRMatrix* h, const char* name,
                      char* json_buf, int json_buf_size);

int main(void)
{
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s\n", prop.name);
    printf("\n=== SESSION 2 TASKS 1 & 2: SpMV CSR ===\n");

    const char* paths[][2] = {
        {"/work/matrices/cant_1.mtx",   "cant_1"},
        {"/work/matrices/rajat31.mtx",  "rajat31"},
    };

    char json[8192]; json[0]='\0';
    strcat(json, "[\n");

    for (int i = 0; i < 2; ++i) {
        printf("\n── Matrix: %s ──\n", paths[i][1]);

        CSRMatrix* mat;
        FILE* test = fopen(paths[i][0], "r");
        if (test) {
            fclose(test);
            mat = read_mtx(paths[i][0]);
        } else {
            printf("  %s not found — using synthetic fallback.\n", paths[i][0]);
            printf("  Run:  bash /work/download_matrices.sh  to get real matrices.\n");
            // cant_1 is uniform (~27 nnz/row), rajat31 is irregular
            int irregular = (i == 1);
            mat = make_synthetic(200000, 27, irregular);
        }

        row_stats(mat, paths[i][1]);
        bench_csr(mat, paths[i][1], json, sizeof(json));
        free_csr(mat);

        if (i < 1) strcat(json, ",\n");
        else       strcat(json, "\n");
    }
    strcat(json, "]\n");

    printf("\n── Explanation: Why irregular matrices benefit more ──\n");
    printf("rajat31 has high coefficient of variation (CV) in row lengths.\n");
    printf("thread-per-row: the warp must wait for the thread with the\n");
    printf("  longest row — all 31 other threads idle during that time.\n");
    printf("warp-per-row: the long row's work is split across 32 threads.\n");
    printf("  Speedup ≈ min(CV, 1) × 32 / (overhead factor).\n");
    printf("cant_1 (uniform rows) shows less relative gain because\n");
    printf("all threads already finish at roughly the same time.\n");

    mkdir("/work/output", 0755);
    FILE* jf = fopen("/work/output/spmv_results.json","w");
    if(jf){ fprintf(jf, "%s", json); fclose(jf);
        printf("Results written to /work/output/spmv_results.json\n"); }

    return 0;
}
