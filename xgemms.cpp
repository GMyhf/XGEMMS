#include <algorithm>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <utility>

#ifdef _OPENMP
#include <exception>
#include <omp.h>
#endif

#include "xgemms.hpp"

enum class GemmMode { Plain, Accumulate };

template <int Columns, GemmMode Mode = GemmMode::Plain, int OutputCount>
static inline void update_16xn(int kb, __m256 alpha, const float* a, size_t a_stride, const float* b, int ldb,
                               float beta, float* const (&outputs)[OutputCount], int ldc, size_t tile_offset) {
    const __m256 beta_vec = _mm256_set1_ps(beta);
    __m256 top[Columns], bottom[Columns];
#pragma GCC unroll 6
    for (int col = 0; col < Columns; ++col) {
        if (beta == 0.0f) {
            top[col] = _mm256_setzero_ps();
            bottom[col] = _mm256_setzero_ps();
        } else {
            const float* dst = outputs[0] + tile_offset + (size_t)col * ldc;
            top[col] = _mm256_loadu_ps(dst);
            bottom[col] = _mm256_loadu_ps(dst + 8);
            if (beta != 1.0f) {
                top[col] = _mm256_mul_ps(beta_vec, top[col]);
                bottom[col] = _mm256_mul_ps(beta_vec, bottom[col]);
            }
        }
    }
    for (int kk = 0; kk < kb; ++kk) {
        const float* src = a + kk * a_stride;
        const __m256 a_top = _mm256_loadu_ps(src);
        const __m256 a_bottom = _mm256_loadu_ps(src + 8);
#pragma GCC unroll 6
        for (int col = 0; col < Columns; ++col) {
            __m256 b_vec = _mm256_broadcast_ss(b + (size_t)col * ldb + kk);
            if constexpr (Mode == GemmMode::Plain)
                b_vec = _mm256_mul_ps(alpha, b_vec);
            top[col] = _mm256_fmadd_ps(a_top, b_vec, top[col]);
            bottom[col] = _mm256_fmadd_ps(a_bottom, b_vec, bottom[col]);
        }
    }
#pragma GCC unroll 6
    for (int col = 0; col < Columns; ++col) {
        const size_t offset = tile_offset + static_cast<size_t>(col) * ldc;
        for (int out = 0; out < OutputCount; ++out) {
            float* dst = outputs[out] + offset;
            _mm256_storeu_ps(dst, top[col]);
            _mm256_storeu_ps(dst + 8, bottom[col]);
        }
    }
}

template <GemmMode Mode, int OutputCount>
static inline void update_32xn(int columns, int kb, __m256 alpha, const float* a, size_t a_stride,
                               const float* b, int ldb, float beta, float* const (&outputs)[OutputCount],
                               int ldc, size_t offset) {
    // Tile widths are even, so each block has 2, 4 or 6 columns.
    for (int row = 0; row < 32; row += 16) {
        const float* a_rows = a ? a + row : nullptr;
        const size_t c_offset = offset + row;
        if (columns == 6)
            update_16xn<6, Mode>(kb, alpha, a_rows, a_stride, b, ldb, beta, outputs, ldc, c_offset);
        else if (columns == 4)
            update_16xn<4, Mode>(kb, alpha, a_rows, a_stride, b, ldb, beta, outputs, ldc, c_offset);
        else
            update_16xn<2, Mode>(kb, alpha, a_rows, a_stride, b, ldb, beta, outputs, ldc, c_offset);
    }
}

template <int KC>
static void sgemm_nn(int m, int n, int k, float alpha, const float* A, int lda, const float* B, int ldb,
                     float beta, float* C, int ldc) {
    static_assert(KC > 0);
    constexpr int tile_m = 32, tile_n = 48;
    const int depth = alpha == 0.0f ? 0 : k;
    const __m256 alpha_vec = _mm256_set1_ps(alpha);
    // On this L1D, these column strides cycle through at most two sets.
    const bool pack_a = lda % 512 == 0;
    const size_t a_stride = pack_a ? tile_m : lda;
    alignas(64) float packed_a[KC * tile_m];
    float* const outputs[] = {C};
    for (int j = 0; j < n; j += tile_n) {
        const int tile_cols = std::min(tile_n, n - j);
        for (int i = 0; i < m; i += tile_m) {
            int p = 0;
            // An empty K still scales C once, without accessing A or B.
            do {
                const int kb = std::min(KC, depth - p);
                const float chunk_beta = p == 0 ? beta : 1.0f;
                const float* a_panel = nullptr;
                if (kb != 0) {
                    a_panel = A + static_cast<size_t>(p) * lda + i;
                    if (pack_a) {
                        for (int kk = 0; kk < kb; ++kk)
                            memcpy(packed_a + kk * tile_m, a_panel + static_cast<size_t>(kk) * lda,
                                   tile_m * sizeof(float));
                        a_panel = packed_a;
                    }
                }
                for (int col = 0; col < tile_cols; col += 6) {
                    const int columns = std::min(6, tile_cols - col);
                    const float* b = kb != 0 ? B + static_cast<size_t>(j + col) * ldb + p : nullptr;
                    const size_t offset = static_cast<size_t>(j + col) * ldc + i;
                    update_32xn<GemmMode::Plain>(columns, kb, alpha_vec, a_panel, a_stride,
                                                 b, ldb, chunk_beta, outputs, ldc, offset);
                }
                p += kb;
            } while (p < depth);
        }
    }
}

template <bool Masked>
static void sgemm_fringe_rows(int k, float alpha, const float* a, int lda, const float* b,
                              float beta, float* c, __m256i mask) {
    const auto load = [&](const float* ptr) {
        if constexpr (Masked)
            return _mm256_maskload_ps(ptr, mask);
        else
            return _mm256_loadu_ps(ptr);
    };
    __m256 sum = _mm256_setzero_ps();
    if (beta != 0.0f) {
        sum = load(c);
        if (beta != 1.0f)
            sum = _mm256_mul_ps(sum, _mm256_set1_ps(beta));
    }
    for (int p = 0; p < k; ++p)
        sum = _mm256_fmadd_ps(load(a + static_cast<size_t>(p) * lda), _mm256_set1_ps(alpha * b[p]), sum);

    if constexpr (Masked)
        _mm256_maskstore_ps(c, mask, sum);
    else
        _mm256_storeu_ps(c, sum);
}

static void sgemm_fringe(int m, int n, int k, float alpha, const float* a, int lda, const float* b, int ldb,
                         float beta, float* c, int ldc) {
    const int rows = m / 8 * 8;
    const auto lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const auto mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(m - rows), lanes);
    for (int col = 0; col < n; ++col) {
        const float* rhs = k != 0 ? b + static_cast<size_t>(col) * ldb : nullptr;
        float* dst = c + static_cast<size_t>(col) * ldc;
        for (int row = 0; row < rows; row += 8)
            sgemm_fringe_rows<false>(k, alpha, k != 0 ? a + row : nullptr, lda, rhs, beta, dst + row, mask);
        if (rows != m)
            sgemm_fringe_rows<true>(k, alpha, k != 0 ? a + rows : nullptr, lda, rhs, beta, dst + rows, mask);
    }
}

static bool sgemm_single_row(int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    // Gather the boundary row once, then traverse the contiguous K dimension of B.
    std::unique_ptr<float[]> packed;
    if (lda != 1) {
        packed.reset(new (std::nothrow) float[k]);
        if (!packed)
            return false;
        for (int p = 0; p < k; ++p)
            packed[p] = a[static_cast<size_t>(p) * lda];
        a = packed.get();
    }

    for (int col = 0; col < n; ++col) {
        const float* rhs = b + static_cast<size_t>(col) * ldb;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        int p = 0;
        for (; p <= k - 32; p += 32) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + p), _mm256_loadu_ps(rhs + p), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + p + 8), _mm256_loadu_ps(rhs + p + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + p + 16), _mm256_loadu_ps(rhs + p + 16), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + p + 24), _mm256_loadu_ps(rhs + p + 24), s3);
        }
        auto sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        for (; p <= k - 8; p += 8)
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + p), _mm256_loadu_ps(rhs + p), sum);
        auto reduced = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        reduced = _mm_hadd_ps(reduced, reduced);
        reduced = _mm_hadd_ps(reduced, reduced);
        float value = _mm_cvtss_f32(reduced);
        for (; p < k; ++p)
            value = fmaf(a[p], rhs[p], value);
        c[static_cast<size_t>(col) * ldc] = value;
    }
    return true;
}

static void sgemm_single_col(int m, int k, const float* a, int lda, const float* b,
                             float* __restrict c, bool accumulate) {
    if (!accumulate)
        std::fill_n(c, m, 0.0f);
    int p = 0;
    for (; p <= k - 4; p += 4) {
        const float* a0 = a + static_cast<size_t>(p) * lda;
        const float* a1 = a0 + lda;
        const float* a2 = a1 + lda;
        const float* a3 = a2 + lda;
        const float b0 = b[p], b1 = b[p + 1], b2 = b[p + 2], b3 = b[p + 3];
        for (int i = 0; i < m; ++i) {
            float sum = fmaf(a0[i], b0, c[i]);
            sum = fmaf(a1[i], b1, sum);
            sum = fmaf(a2[i], b2, sum);
            c[i] = fmaf(a3[i], b3, sum);
        }
    }
    for (; p < k; ++p) {
        const float* col = a + static_cast<size_t>(p) * lda;
        for (int i = 0; i < m; ++i)
            c[i] = fmaf(col[i], b[p], c[i]);
    }
}

static void sgemm_any_nn(int m, int n, int k, float alpha, const float* a, int lda, const float* b, int ldb,
                         float beta, float* c, int ldc) {
    const int depth = alpha == 0.0f ? 0 : k;
    if (m == 0 || n == 0 || (depth == 0 && beta == 1.0f))
        return;
    if (depth == 1 && m >= 32 && n >= 32 && alpha == 1.0f && beta == 1.0f) {
        for (int j = 0; j < n; ++j) {
            const float value = b[static_cast<size_t>(j) * ldb];
            float* dst = c + static_cast<size_t>(j) * ldc;
            for (int i = 0; i < m; ++i)
                dst[i] = fmaf(a[i], value, dst[i]);
        }
        return;
    }
    if (m == 1 && n >= 32 && depth >= 256 && alpha == 1.0f && beta == 0.0f &&
        sgemm_single_row(n, k, a, lda, b, ldb, c, ldc))
        return;

    // The existing kernel handles a whole 32-row tile and any even column count.
    const int rows = m / 32 * 32, cols = n / 2 * 2;
    if (rows != 0 && cols != 0)
        sgemm_nn<32>(rows, cols, depth, alpha, a, lda, b, ldb, beta, c, ldc);
    if (rows != m && cols != 0)
        sgemm_fringe(m - rows, cols, depth, alpha, depth ? a + rows : nullptr, lda, b, ldb, beta, c + rows, ldc);
    if (cols != n) {
        const float* rhs = depth ? b + static_cast<size_t>(cols) * ldb : nullptr;
        float* dst = c + static_cast<size_t>(cols) * ldc;
        if (m >= 256 && depth >= 64 && alpha == 1.0f && (beta == 0.0f || beta == 1.0f))
            sgemm_single_col(m, depth, a, lda, rhs, dst, beta == 1.0f);
        else
            sgemm_fringe(m, 1, depth, alpha, a, lda, rhs, ldb, beta, dst, ldc);
    }
}

namespace strassen_detail {

void gemm(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
          float* c, int ldc, bool accumulate) {
    sgemm_any_nn(m, n, k, 1.0f, a, lda, b, ldb, accumulate ? 1.0f : 0.0f, c, ldc);
}

void store_product(int rows, int cols, const float* product, int ld, float* __restrict c, int ldc, bool add) {
    for (int col = 0; col < cols; ++col) {
        const float* src = product + static_cast<size_t>(col) * ld;
        float* dst = c + static_cast<size_t>(col) * ldc;
        if (add)
            for (int row = 0; row < rows; ++row)
                dst[row] += src[row];
        else
            std::copy_n(src, rows, dst);
    }
}

template <Combine Operation>
static inline __m256 pack_operand(const float* first, const float* second, size_t offset) {
    const auto left = _mm256_loadu_ps(first + offset);
    if constexpr (Operation == Combine::Copy)
        return left;
    else if constexpr (Operation == Combine::Add)
        return _mm256_add_ps(left, _mm256_loadu_ps(second + offset));
    else
        return _mm256_sub_ps(left, _mm256_loadu_ps(second + offset));
}

template <int KC, int TileColumns, Combine AOp, Combine BOp>
static void product_tile(int m, int n, int k, const float* a1, const float* a2, int lda,
                         const float* b1, const float* b2, int ldb, ProductBlock result) {
    constexpr int tile_m = 32;
    const __m256 one = _mm256_set1_ps(1.0f);
    alignas(64) float packed_a[KC * tile_m];
    alignas(64) float packed_b[KC * TileColumns];
    float* const outputs[] = {result.data};

    for (int p = 0; p < k; p += KC) {
        const int kb = std::min(KC, k - p);
        const float beta = p == 0 ? 0.0f : 1.0f;
        for (int col = 0; col < n; ++col) {
            const auto offset = static_cast<size_t>(col) * ldb + p;
            for (int kk = 0; kk < kb; kk += 8) {
                const auto value = pack_operand<BOp>(b1, b2, offset + kk);
                _mm256_storeu_ps(packed_b + col * KC + kk, value);
            }
        }
        for (int i = 0; i < m; i += tile_m) {
            for (int kk = 0; kk < kb; ++kk) {
                const auto offset = static_cast<size_t>(p + kk) * lda + i;
                for (int row = 0; row < tile_m; row += 8) {
                    const auto value = pack_operand<AOp>(a1, a2, offset + row);
                    _mm256_storeu_ps(packed_a + kk * tile_m + row, value);
                }
            }
            for (int col = 0; col < n; col += 6) {
                const int columns = std::min(6, n - col);
                const auto offset = static_cast<size_t>(col) * result.ld + i;
                update_32xn<GemmMode::Accumulate>(columns, kb, one, packed_a, tile_m, packed_b + col * KC,
                                                  KC, beta, outputs, result.ld, offset);
            }
        }
    }
}

template <int KC, int TileColumns, std::size_t Index>
static void run_product(int m, int n, int k, const InputQuadrants& a, int lda,
                        const InputQuadrants& b, int ldb, ProductBlock result) {
    constexpr auto left = schedule[Index].a;
    constexpr auto right = schedule[Index].b;
    product_tile<KC, TileColumns, left.operation, right.operation>(
        m, n, k, a[left.first], a[left.second], lda, b[right.first], b[right.second], ldb, result);
}

template <int KC, int TileColumns, std::size_t... Index>
static constexpr auto product_kernels(std::index_sequence<Index...>) {
    return std::array{&run_product<KC, TileColumns, Index>...};
}

void multiply_product_256(int index, const InputQuadrants& a, int lda, const InputQuadrants& b,
                          int ldb, ProductBlock result) {
    // Pack the full K dimension once and write directly from registers.
    constexpr auto kernels = product_kernels<256, 256>(std::make_index_sequence<ProductCount>{});
    kernels[index](256, 256, 256, a, lda, b, ldb, result);
}

void merge_products(int rows, int begin_col, int end_col, const ProductBlocks& products,
                    const std::array<float*, 4>& c, int ldc) {
    for (int col = begin_col; col < end_col; ++col) {
        const auto offset = static_cast<size_t>(col) * ldc;
        std::array<const float*, ProductCount> src;
        for (std::size_t i = 0; i < src.size(); ++i)
            src[i] = products[i].data + static_cast<size_t>(col) * products[i].ld;
        for (int row = 0; row < rows; row += 8) {
            const auto m1 = _mm256_loadu_ps(src[M1] + row);
            const auto m2 = _mm256_loadu_ps(src[M2] + row);
            const auto m3 = _mm256_loadu_ps(src[M3] + row);
            const auto m4 = _mm256_loadu_ps(src[M4] + row);
            const auto m5 = _mm256_loadu_ps(src[M5] + row);
            const auto m6 = _mm256_loadu_ps(src[M6] + row);
            const auto m7 = _mm256_loadu_ps(src[M7] + row);
            // Pair the four-term sums and read every product before overwriting C.
            const auto c11 = _mm256_add_ps(_mm256_add_ps(m1, m4), _mm256_sub_ps(m7, m5));
            const auto c22 = _mm256_add_ps(_mm256_sub_ps(m1, m2), _mm256_add_ps(m3, m6));
            _mm256_storeu_ps(c[Q11] + offset + row, c11);
            _mm256_storeu_ps(c[Q12] + offset + row, _mm256_add_ps(m3, m5));
            _mm256_storeu_ps(c[Q21] + offset + row, _mm256_add_ps(m2, m4));
            _mm256_storeu_ps(c[Q22] + offset + row, c22);
        }
    }
}

template <Combine Operation>
static void combine_blocks(int rows, int cols, const float* first, const float* second, int ld, float* dst) {
    for (int col = 0; col < cols; ++col) {
        const auto offset = static_cast<size_t>(col) * ld;
        auto* packed = dst + static_cast<size_t>(col) * rows;
        for (int row = 0; row < rows; row += 8)
            _mm256_storeu_ps(packed + row, pack_operand<Operation>(first, second, offset + row));
    }
}

void combine(int rows, int cols, const InputQuadrants& source, int ld, Operand operand, float* dst) {
    const float* first = source[operand.first];
    const float* second = source[operand.second];
    if (operand.operation == Combine::Add)
        combine_blocks<Combine::Add>(rows, cols, first, second, ld, dst);
    else
        combine_blocks<Combine::Subtract>(rows, cols, first, second, ld, dst);
}

template <int KC, int TileColumns, int TileRows>
static void leaf_tile(int rows, int cols, int k, const InputQuadrants& a, int lda, int row,
                      const InputQuadrants& b, int ldb, int col, const std::array<float*, 4>& c, int ldc) {
    constexpr auto kernels = product_kernels<KC, TileColumns>(std::make_index_sequence<ProductCount>{});
    alignas(64) float scratch[3 * TileRows * TileColumns];
    auto qa = a;
    auto qb = b;
    auto qc = c;
    for (auto& ptr : qa) ptr += row;
    for (auto& ptr : qb) ptr += static_cast<size_t>(col) * ldb;
    for (auto& ptr : qc) ptr += row + static_cast<size_t>(col) * ldc;
    const auto products = workspace_products(qc, ldc, scratch, rows, cols);
    for (std::size_t i = 0; i < kernels.size(); ++i)
        kernels[i](rows, cols, k, qa, lda, qb, ldb, products[i]);
    merge_products(rows, 0, cols, products, qc, ldc);
}

template <int KC, int TileColumns, int TileRows>
static void fused_tiles(int mh, int nh, int kh, const InputQuadrants& qa, int lda,
                        const InputQuadrants& qb, int ldb, const std::array<float*, 4>& qc, int ldc) {
#ifdef _OPENMP
    // Each worker owns its tile workspace. Leaves inside outer tasks run serially.
    if (mh >= 512 && nh >= 512 && kh >= 512 && !omp_in_parallel() && omp_get_max_threads() > 1) {
#pragma omp parallel for collapse(2) schedule(static)
        for (int col = 0; col < nh; col += TileColumns) {
            for (int row = 0; row < mh; row += TileRows) {
                leaf_tile<KC, TileColumns, TileRows>(std::min(TileRows, mh - row), std::min(TileColumns, nh - col),
                                                     kh, qa, lda, row, qb, ldb, col, qc, ldc);
            }
        }
        return;
    }
#endif
    for (int col = 0; col < nh; col += TileColumns) {
        for (int row = 0; row < mh; row += TileRows) {
            leaf_tile<KC, TileColumns, TileRows>(std::min(TileRows, mh - row), std::min(TileColumns, nh - col),
                                                 kh, qa, lda, row, qb, ldb, col, qc, ldc);
        }
    }
}

void sgemm_multi_io(int rows, int cols, int k, const InputQuadrants& a, int lda,
                    const InputQuadrants& b, int ldb, const std::array<float*, 4>& c, int ldc) {
    if (rows == 128 && cols == 128 && k == 128) {
        // Pack A once across all columns of the 128-square product.
        fused_tiles<32, 128, 128>(128, 128, 128, a, lda, b, ldb, c, ldc);
    } else if (k <= 128) {
        fused_tiles<32, 48, 128>(rows, cols, k, a, lda, b, ldb, c, ldc);
    } else {
        fused_tiles<64, 144, 128>(rows, cols, k, a, lda, b, ldb, c, ldc);
    }
}

} // namespace strassen_detail

// Column-major SGEMM for nonnegative M, N and K.
void sgemm(char transa, char transb, int m, int n, int k, float alpha, float* A, int lda, float* B, int ldb,
           float beta, float* C, int ldc) {
    if (transa != 'N' || transb != 'N') {
        printf("Not supported in SGEMM.\n");
        return;
    }

#ifdef _OPENMP
    const double work = static_cast<double>(m) * n * k;
    if (alpha != 0 && work >= strassen_detail::min_parallel_work) {
        const int workers = strassen_detail::workers_for(work);
        const bool by_column = n >= workers || n >= m;
        const int extent = by_column ? n : m;
        const int jobs = std::min(workers, extent);
        if (jobs > 1) {
            strassen_detail::for_jobs(jobs, jobs, [&](int i) {
                const int start = strassen_detail::tile_boundary(i, jobs, extent);
                const int count = strassen_detail::tile_boundary(i + 1, jobs, extent) - start;
                const int row = by_column ? 0 : start, col = by_column ? start : 0;
                sgemm_any_nn(by_column ? m : count, by_column ? count : n, k, alpha, A + row, lda,
                             B + static_cast<size_t>(col) * ldb, ldb, beta, C + row + static_cast<size_t>(col) * ldc, ldc);
            });
            return;
        }
    }
#endif
    sgemm_any_nn(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

namespace strassen_detail {

int workers_for(double work) {
#ifdef _OPENMP
    if (omp_get_level() == 0) {
        const int limit = std::min(omp_get_max_threads(), omp_get_thread_limit());
        return static_cast<int>(std::min(static_cast<double>(limit), work / (min_parallel_work / 2)));
    }
#else
    (void)work;
#endif
    return 1;
}

void run_jobs(int jobs, int workers, void (*job)(int, void*), void* context) {
#ifdef _OPENMP
    std::exception_ptr failure;
#pragma omp parallel for schedule(static) num_threads(workers)
    for (int i = 0; i < jobs; ++i) {
        try {
            job(i, context);
        } catch (...) {
#pragma omp critical(strassen_worker_failure)
            { if (!failure) failure = std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
#else
    (void)workers;
    for (int i = 0; i < jobs; ++i) job(i, context);
#endif
}

} // namespace strassen_detail

// Double-precision kernels.
namespace strassen_detail {
namespace {

using Inputs = std::array<const double*, 4>;
using Outputs = std::array<double*, 4>;

constexpr int micro_rows = 8;
constexpr int micro_cols = 6;
constexpr int kc = 32;
constexpr int tile_rows = 128;
constexpr int tile_cols = 128;

template <Combine Op>
inline void pack(int count, const double* a, const double* b, double* dst) {
    int i = 0;
    for (; i <= count - 4; i += 4) {
        auto v = _mm256_loadu_pd(a + i);
        if constexpr (Op == Combine::Add) v = _mm256_add_pd(v, _mm256_loadu_pd(b + i));
        if constexpr (Op == Combine::Subtract) v = _mm256_sub_pd(v, _mm256_loadu_pd(b + i));
        _mm256_storeu_pd(dst + i, v);
    }
    for (; i < count; ++i) {
        if constexpr (Op == Combine::Add) dst[i] = a[i] + b[i];
        else if constexpr (Op == Combine::Subtract) dst[i] = a[i] - b[i];
        else dst[i] = a[i];
    }
}

template <int Width>
inline void microkernel(int k, const double* a, const double* b, double* c, int ldc, bool add) {
    constexpr int vectors = micro_rows / 4;
    __m256d acc[Width][vectors];
    for (int j = 0; j < Width; ++j)
        for (int r = 0; r < vectors; ++r)
            acc[j][r] = add ? _mm256_loadu_pd(c + std::size_t(j) * ldc + 4 * r) : _mm256_setzero_pd();
    for (int p = 0; p < k; ++p) {
        __m256d lhs[vectors];
        for (int r = 0; r < vectors; ++r)
            lhs[r] = _mm256_load_pd(a + p * micro_rows + 4 * r);
        for (int j = 0; j < Width; ++j) {
            const auto rhs = _mm256_broadcast_sd(b + j * kc + p);
            for (int r = 0; r < vectors; ++r)
                acc[j][r] = _mm256_fmadd_pd(lhs[r], rhs, acc[j][r]);
        }
    }
    for (int j = 0; j < Width; ++j)
        for (int r = 0; r < vectors; ++r)
            _mm256_storeu_pd(c + std::size_t(j) * ldc + 4 * r, acc[j][r]);
}

void update_panel(int cols, int k, const double* a, const double* b, double* c, int ldc, bool add) {
    int col = 0;
    for (; col <= cols - micro_cols; col += micro_cols)
        microkernel<micro_cols>(k, a, b + col * kc, c + std::size_t(col) * ldc, ldc, add);
    // Keep the same packed A for the last one to five columns.
    if (cols - col >= 4) {
        microkernel<4>(k, a, b + col * kc, c + std::size_t(col) * ldc, ldc, add);
        col += 4;
    }
    if (cols - col >= 2) {
        microkernel<2>(k, a, b + col * kc, c + std::size_t(col) * ldc, ldc, add);
        col += 2;
    }
    if (col < cols)
        microkernel<1>(k, a, b + col * kc, c + std::size_t(col) * ldc, ldc, add);
}

template <std::size_t Index>
void product(int rows, int cols, int k, const Inputs& a, int lda, const Inputs& b, int ldb, DoubleProductBlock out) {
    constexpr auto left = schedule[Index].a, right = schedule[Index].b;
    alignas(64) double pa[micro_rows * kc], pb[tile_cols * kc];
    for (int inner = 0; inner < k;) {
        const int width = std::min(kc, k - inner);
        for (int col = 0; col < cols; ++col) {
            const auto offset = std::size_t(col) * ldb + inner;
            pack<right.operation>(width, b[right.first] + offset, b[right.second] + offset, pb + col * kc);
        }
        int row = 0;
        for (; row <= rows - micro_rows; row += micro_rows) {
            for (int p = 0; p < width; ++p) {
                const auto offset = std::size_t(inner + p) * lda + row;
                pack<left.operation>(micro_rows, a[left.first] + offset, a[left.second] + offset, pa + p * micro_rows);
            }
            update_panel(cols, width, pa, pb, out.data + row, out.ld, inner != 0);
        }
        if (row < rows) {
            const int tail = rows - row;
            alignas(64) double edge[micro_rows * tile_cols];
            for (int p = 0; p < width; ++p) {
                const auto offset = std::size_t(inner + p) * lda + row;
                double* dst = pa + p * micro_rows;
                pack<left.operation>(tail, a[left.first] + offset, a[left.second] + offset, dst);
                std::fill(dst + tail, dst + micro_rows, 0.0);
            }
            if (inner != 0) {
                for (int col = 0; col < cols; ++col) {
                    double* dst = edge + col * micro_rows;
                    std::copy_n(out.data + std::size_t(col) * out.ld + row, tail, dst);
                    std::fill(dst + tail, dst + micro_rows, 0.0);
                }
            }
            update_panel(cols, width, pa, pb, edge, micro_rows, inner != 0);
            for (int col = 0; col < cols; ++col)
                std::copy_n(edge + col * micro_rows, tail, out.data + std::size_t(col) * out.ld + row);
        }
        inner += width;
    }
}

template <std::size_t... I>
constexpr auto product_kernels(std::index_sequence<I...>) {
    return std::array{&product<I>...};
}

void merge_column(int rows, const double* m1, const double* m4, const double* m5,
                  double* __restrict c11, double* __restrict c12,
                  double* __restrict c21, double* __restrict c22) {
    for (int i = 0; i < rows; ++i) {
        // Four products already occupy their final output buffers.
        const double m3 = c11[i], m6 = c12[i], m7 = c21[i], m2 = c22[i];
        c11[i] = (m1[i] + m4[i]) + (m7 - m5[i]);
        c12[i] = m3 + m5[i];
        c21[i] = m2 + m4[i];
        c22[i] = (m1[i] - m2) + (m3 + m6);
    }
}

} // namespace

void combine(int rows, int cols, const Inputs& source, int ld, Operand op, double* dst) {
    for (int j = 0; j < cols; ++j) {
        const auto offset = std::size_t(j) * ld;
        const double* a = source[op.first] + offset;
        const double* b = source[op.second] + offset;
        double* out = dst + std::size_t(j) * rows;
        if (op.operation == Combine::Add) pack<Combine::Add>(rows, a, b, out);
        else if (op.operation == Combine::Subtract) pack<Combine::Subtract>(rows, a, b, out);
        else std::copy_n(a, rows, out);
    }
}

void merge_products(int rows, int begin_col, int end_col, const std::array<DoubleProductBlock, ProductCount>& blocks,
                    const Outputs& c, int ldc) {
    for (int j = begin_col; j < end_col; ++j) {
        const auto src = std::size_t(j) * rows, dst = std::size_t(j) * ldc;
        merge_column(rows, blocks[M1].data + src, blocks[M4].data + src, blocks[M5].data + src,
                     c[Q11] + dst, c[Q12] + dst, c[Q21] + dst, c[Q22] + dst);
    }
}

void store_product(int rows, int cols, const double* src, int ld, double* c, int ldc, bool add) {
    for (int j = 0; j < cols; ++j) {
        double* dst = c + std::size_t(j) * ldc;
        const double* col = src + std::size_t(j) * ld;
        if (add) pack<Combine::Add>(rows, dst, col, dst);
        else std::copy_n(col, rows, dst);
    }
}

// The scheduler sends thin row, column and K remainders here.
void gemm(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc, bool add) {
    // On odd squares the same last row of A is needed in every column of C.
    // Pack it once per K panel instead of revisiting one page per dot-product term.
    if (m == 1) {
        constexpr int panel = 256;
        alignas(64) double lhs[panel];
        for (int start = 0; start < k;) {
            const int count = std::min(panel, k - start);
            for (int p = 0; p < count; ++p) lhs[p] = a[std::size_t(start + p) * lda];
            for (int j = 0; j < n; ++j) {
                const double* rhs = b + std::size_t(j) * ldb + start;
                auto v = _mm256_setzero_pd();
                int p = 0;
                for (; p <= count - 4; p += 4)
                    v = _mm256_fmadd_pd(_mm256_load_pd(lhs + p), _mm256_loadu_pd(rhs + p), v);
                auto pair = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
                double sum = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
                for (; p < count; ++p) sum += lhs[p] * rhs[p];
                double& out = c[std::size_t(j) * ldc];
                out = add || start ? out + sum : sum;
            }
            start += count;
        }
        return;
    }
    if (n == 1 || k == 1) {
        for (int j = 0; j < n; ++j) {
            double* dst = c + std::size_t(j) * ldc;
            const double* rhs = b + std::size_t(j) * ldb;
            if (!add) std::fill_n(dst, m, 0.0);
            for (int p = 0; p < k; ++p) {
                const double* lhs = a + std::size_t(p) * lda;
                for (int i = 0; i < m; ++i) dst[i] += lhs[i] * rhs[p];
            }
        }
        return;
    }
    for (int j = 0; j < n; ++j) {
        double* dst = c + std::size_t(j) * ldc;
        const double* rhs = b + std::size_t(j) * ldb;
        int i = 0;
        for (; i <= m - 4; i += 4) {
            auto sum = add ? _mm256_loadu_pd(dst + i) : _mm256_setzero_pd();
            for (int p = 0; p < k; ++p)
                sum = _mm256_fmadd_pd(_mm256_loadu_pd(a + std::size_t(p) * lda + i), _mm256_set1_pd(rhs[p]), sum);
            _mm256_storeu_pd(dst + i, sum);
        }
        for (; i < m; ++i) {
            double sum = add ? dst[i] : 0.0;
            for (int p = 0; p < k; ++p) sum += a[std::size_t(p) * lda + i] * rhs[p];
            dst[i] = sum;
        }
    }
}

void dgemm_multi_io(int rows, int cols, int k, const Inputs& a, int lda,
                    const Inputs& b, int ldb, const Outputs& c, int ldc) {
    if (rows < 0 || cols < 0 || k < 0) throw std::invalid_argument("Negative DGEMM leaf dimensions");
    if (rows == 0 || cols == 0) return;
    if (ldc < rows || (k && (lda < rows || ldb < k)))
        throw std::invalid_argument("DGEMM leaf leading dimension is too small");
    if (k == 0) {
        for (double* out : c)
            for (int col = 0; col < cols; ++col)
                std::fill_n(out + std::size_t(col) * ldc, rows, 0.0);
        return;
    }

    constexpr auto kernels = product_kernels(std::make_index_sequence<ProductCount>{});
    alignas(64) double scratch[3 * tile_rows * tile_cols];
    for (int col = 0; col < cols;) {
        const int n = std::min(tile_cols, cols - col);
        auto qb = b;
        for (auto& ptr : qb) ptr += std::size_t(col) * ldb;
        for (int row = 0; row < rows;) {
            const int m = std::min(tile_rows, rows - row);
            auto qa = a;
            auto qc = c;
            for (auto& ptr : qa) ptr += row;
            for (auto& ptr : qc) ptr += std::size_t(col) * ldc + row;
            const auto blocks = workspace_products(qc, ldc, scratch, m, n);
            for (std::size_t p = 0; p < kernels.size(); ++p)
                kernels[p](m, n, k, qa, lda, qb, ldb, blocks[p]);
            for (int j = 0; j < n; ++j) {
                const auto src = std::size_t(j) * m, dst = std::size_t(j) * ldc;
                merge_column(m, blocks[M1].data + src, blocks[M4].data + src, blocks[M5].data + src,
                             qc[Q11] + dst, qc[Q12] + dst, qc[Q21] + dst, qc[Q22] + dst);
            }
            row += m;
        }
        col += n;
    }
}

} // namespace strassen_detail
