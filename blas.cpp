#include <algorithm>
#include <immintrin.h>
#include <math.h>
#include <memory>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "strassen_winograd.hpp"


#define HPLAI_INDEX2D(PTR, R, C, LDIM) (((PTR) + (R)) + sizeof(char) * (C) / sizeof(char) * (LDIM))
#define A(i, j) *HPLAI_INDEX2D(A, (i), (j), lda)
#define B(i, j) *HPLAI_INDEX2D(B, (i), (j), ldb)
#define C(i, j) *HPLAI_INDEX2D(C, (i), (j), ldc)

static inline void add_product(float* dst, __m256 product, float beta) {
    if (beta != 0.0f) {
        const __m256 previous = _mm256_loadu_ps(dst);
        product = beta == 1.0f ? _mm256_add_ps(product, previous)
                              : _mm256_fmadd_ps(_mm256_set1_ps(beta), previous, product);
    }
    _mm256_storeu_ps(dst, product);
}

enum class GemmMode { Plain, Fused, PackedC };

template <int Columns, GemmMode Mode = GemmMode::Plain, int OutputCount>
static inline void update_16xn(int kb, __m256 alpha, const float* a, size_t a_stride, const float* b, int ldb,
                               float beta, float* const (&outputs)[OutputCount], int ldc, size_t tile_offset) {
    const __m256 beta_vec = _mm256_set1_ps(beta);
    __m256 top[Columns], bottom[Columns];
#pragma GCC unroll 6
    for (int col = 0; col < Columns; ++col) {
        if (Mode == GemmMode::Fused || beta == 0.0f) {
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
            if constexpr (Mode == GemmMode::Fused) {
                add_product(dst, top[col], beta);
                add_product(dst + 8, bottom[col], beta);
            } else {
                _mm256_storeu_ps(dst, top[col]);
                _mm256_storeu_ps(dst + 8, bottom[col]);
            }
        }
    }
}

template <GemmMode Mode, int OutputCount>
static inline void update_32xn(int columns, int kb, __m256 alpha, const float* a, size_t a_stride,
                               const float* b, int ldb, float beta, float* const (&outputs)[OutputCount],
                               int ldc, size_t offset) {
    // Matrix widths are multiples of 32, so the last block has 2, 4 or 6 columns.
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

// Compute one output tile across all K panels. The packing buffers belong to this tile.
template <int KC, bool PackC, int TileColumns, int input_nums_A, int input_nums_B, int output_nums>
static void sgemm_fused_tile(int j, int tile_cols, int row_begin, int row_end, int k,
                             const float* const (&A)[input_nums_A], int lda, const __m256* a_scales,
                             const float* const (&B)[input_nums_B], int ldb, const __m256* b_scales,
                             float beta, float* const (&C)[output_nums], int ldc) {
    constexpr int tile_m = 32;
    const __m256 one = _mm256_set1_ps(1.0f);
    alignas(64) float packed_a[KC * tile_m];
    alignas(64) float packed_b[KC * TileColumns];
    std::unique_ptr<float[]> packed_c;
    if constexpr (PackC)
        packed_c.reset(new float[static_cast<size_t>(row_end - row_begin) * TileColumns]);
    float* const product[] = {packed_c.get()};

    int p = 0;
    do {
        const int kb = std::min(KC, k - p);
        const float chunk_beta = p == 0 ? beta : 1.0f;
        // Reuse this B panel for all output row blocks.
        for (int col = 0; col < tile_cols; ++col) {
            const size_t col_offset = static_cast<size_t>(j + col) * ldb + p;
            for (int kk = 0; kk < kb; kk += 8) {
                __m256 value = _mm256_setzero_ps();
#pragma GCC unroll 8
                for (int input = 0; input < input_nums_B; ++input)
                    value = _mm256_fmadd_ps(b_scales[input], _mm256_loadu_ps(B[input] + col_offset + kk), value);
                _mm256_storeu_ps(packed_b + col * KC + kk, value);
            }
        }
        for (int i = row_begin; i < row_end; i += tile_m) {
            for (int kk = 0; kk < kb; ++kk) {
                const size_t col_offset = static_cast<size_t>(p + kk) * lda + i;
                for (int row = 0; row < tile_m; row += 8) {
                    __m256 value = _mm256_setzero_ps();
#pragma GCC unroll 8
                    for (int input = 0; input < input_nums_A; ++input)
                        value = _mm256_fmadd_ps(a_scales[input], _mm256_loadu_ps(A[input] + col_offset + row), value);
                    _mm256_storeu_ps(packed_a + kk * tile_m + row, value);
                }
            }
            for (int col = 0; col < tile_cols; col += 6) {
                const int columns = std::min(6, tile_cols - col);
                const float* b = packed_b + col * KC;
                if constexpr (PackC) {
                    const size_t offset = static_cast<size_t>(i - row_begin) * TileColumns + col * tile_m;
                    update_32xn<GemmMode::PackedC>(columns, kb, one, packed_a, tile_m, b, KC,
                                                   p == 0 ? 0.0f : 1.0f, product, tile_m, offset);
                } else {
                    const size_t offset = static_cast<size_t>(j + col) * ldc + i;
                    update_32xn<GemmMode::Fused>(columns, kb, one, packed_a, tile_m, b, KC,
                                                 chunk_beta, C, ldc, offset);
                }
            }
        }
        p += kb;
    } while (p < k);

    if constexpr (PackC) {
        for (int col = 0; col < tile_cols; ++col) {
            const size_t c_col = static_cast<size_t>(j + col) * ldc;
            for (int i = row_begin; i < row_end; i += tile_m) {
                const float* src = product[0] + static_cast<size_t>(i - row_begin) * TileColumns + col * tile_m;
                for (int row = 0; row < tile_m; row += 8) {
                    const __m256 value = _mm256_loadu_ps(src + row);
                    for (float* dst : C)
                        add_product(dst + c_col + i + row, value, beta);
                }
            }
        }
    }
}

// alphas holds the A coefficients followed by the B coefficients.
// Each disjoint output receives beta*C + P. M, N and K are multiples of 32.
template <int KC, int input_nums_A, int input_nums_B, int output_nums, bool PackC = false>
static void sgemm_fuse_nn(int m, int n, int k, const float* const* alphas,
                          const float* const (&A)[input_nums_A], int lda,
                          const float* const (&B)[input_nums_B], int ldb, float beta,
                          float* const (&C)[output_nums], int ldc) {
    static_assert(KC > 0 && KC % 8 == 0);
    static_assert(input_nums_A > 0 && input_nums_B > 0 && output_nums > 0);
    constexpr int tile_n = PackC ? 144 : 48;
    if (m == 0 || n == 0 || (k == 0 && beta == 1.0f))
        return;

    __m256 a_scales[input_nums_A], b_scales[input_nums_B];
    for (int i = 0; i < input_nums_A; ++i)
        a_scales[i] = _mm256_broadcast_ss(alphas[i]);
    for (int i = 0; i < input_nums_B; ++i)
        b_scales[i] = _mm256_broadcast_ss(alphas[input_nums_A + i]);

#ifdef _OPENMP
    // Leaves inside outer tasks run serially.
    if (m >= 512 && n >= 512 && k >= 512 && !omp_in_parallel() && omp_get_max_threads() > 1) {
        constexpr int target_tiles = 16;
        const int column_tiles = (n + tile_n - 1) / tile_n;
        const int wanted_row_tiles = std::min(m / 32, (target_tiles + column_tiles - 1) / column_tiles);
        const int tile_rows = ((m + wanted_row_tiles - 1) / wanted_row_tiles + 31) / 32 * 32;
#pragma omp parallel for collapse(2) schedule(static)
        for (int j = 0; j < n; j += tile_n) {
            for (int i = 0; i < m; i += tile_rows) {
                sgemm_fused_tile<KC, PackC, tile_n>(j, std::min(tile_n, n - j), i, std::min(m, i + tile_rows),
                                                    k, A, lda, a_scales, B, ldb, b_scales, beta, C, ldc);
            }
        }
        return;
    }
#endif
    for (int j = 0; j < n; j += tile_n) {
        sgemm_fused_tile<KC, PackC, tile_n>(j, std::min(tile_n, n - j), 0, m,
                                            k, A, lda, a_scales, B, ldb, b_scales, beta, C, ldc);
    }
}

template <int KC, int input_nums_A = 2, int input_nums_B = 2, int output_nums = 2, bool PackC = false>
static void sgemm_fuse_nn(int m, int n, int k, const float* const* alphas,
                          const float* A1, const float* A2, int lda, const float* B1, const float* B2,
                          int ldb, float beta, float* C1, float* C2, int ldc) {
    static_assert(input_nums_A == 2 && input_nums_B == 2 && output_nums == 2);
    const float* a[] = {A1, A2};
    const float* b[] = {B1, B2};
    float* c[] = {C1, C2};
    sgemm_fuse_nn<KC, 2, 2, 2, PackC>(m, n, k, alphas, a, lda, b, ldb, beta, c, ldc);
}

namespace winograd_detail {

template <int KC, bool PackC>
static void leaf_products(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    const int mh = m / 2, nh = n / 2, kh = k / 2;
    schedule(m, n, k, a, lda, b, ldb, c, ldc, [&](const auto& ap, const auto& bp,
                                                  const auto& outputs, const auto& scales, float beta) {
        constexpr int AC = std::tuple_size_v<std::decay_t<decltype(ap)>>;
        constexpr int BC = std::tuple_size_v<std::decay_t<decltype(bp)>>;
        constexpr int CC = std::tuple_size_v<std::decay_t<decltype(outputs)>>;
        const float* left[AC];
        const float* right[BC];
        float* dest[CC];
        const float* alphas[AC + BC];
        std::copy(ap.begin(), ap.end(), left);
        std::copy(bp.begin(), bp.end(), right);
        std::copy(outputs.begin(), outputs.end(), dest);
        for (int i = 0; i < AC + BC; ++i)
            alphas[i] = &scales[i];
        sgemm_fuse_nn<KC, AC, BC, CC, PackC>(mh, nh, kh, alphas, left, lda, right, ldb, beta, dest, ldc);
    });
}

void leaf(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    if (k <= 256)
        leaf_products<32, false>(m, n, k, a, lda, b, ldb, c, ldc);
    else if (m >= 1024 && n >= 1024 && k >= 1024)
        leaf_products<64, true>(m, n, k, a, lda, b, ldb, c, ldc);
    else
        leaf_products<8, true>(m, n, k, a, lda, b, ldb, c, ldc);
}

void combine(int rows, int cols, const float* const* inputs, int count, int ld,
             const float* scales, float* dst) {
    // Each Winograd operand has at most four terms.
    __m256 factors[4];
    for (int i = 0; i < count; ++i)
        factors[i] = _mm256_set1_ps(scales[i]);
    for (int col = 0; col < cols; ++col) {
        const size_t offset = static_cast<size_t>(col) * ld;
        float* packed = dst + static_cast<size_t>(col) * rows;
        for (int row = 0; row < rows; row += 8) {
            __m256 value = _mm256_setzero_ps();
            for (int i = 0; i < count; ++i)
                value = _mm256_fmadd_ps(factors[i], _mm256_loadu_ps(inputs[i] + offset + row), value);
            _mm256_storeu_ps(packed + row, value);
        }
    }
}

void writeback(int m, int n, const float* product, float* const* outputs, int count, int ldc, float beta) {
    for (int col = 0; col < n; ++col) {
        const float* src = product + static_cast<size_t>(col) * m;
        const size_t offset = static_cast<size_t>(col) * ldc;
        for (int row = 0; row < m; row += 8) {
            const __m256 value = _mm256_loadu_ps(src + row);
            for (int i = 0; i < count; ++i)
                add_product(outputs[i] + offset + row, value, beta);
        }
    }
}

} // namespace winograd_detail

// The caller supplies M, N and K as multiples of 32.
void sgemm(char transa, char transb, int m, int n, int k, float alpha, float* A, int lda, float* B, int ldb,
           float beta, float* C, int ldc) {
    if (transa != 'N' || transb != 'N') {
        printf("Not supported in SGEMM.\n");
        return;
    }

    if (m == 0 || n == 0) {
        return;
    }

    if ((alpha == 0.0f || k == 0) && beta == 1.0f) {
        return;
    }
    sgemm_nn<32>(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
void strsm(char side, char uplo, char transa, char diag, int m, int n, float alpha, float* A, int lda, float* B,
           int ldb) {

    int i, j, k;

    // Only support side=='L', transa=='N', alpha==1.0.
    if (side != 'L' || transa != 'N' || alpha != 1.0) {
        printf("Not supported in STRSM.\n");
        return;
    }

    if (m == 0 || n == 0) {
        return;
    }

    int nounit = diag == 'N';

    if (uplo == 'U') {
        for (j = 0; j < n; j++) {
            for (k = m - 1; k >= 0; k--) {
                if (nounit) {
                    B(k, j) = B(k, j) / A(k, k);
                }
                for (i = 0; i < k; i++) {
                    B(i, j) = B(i, j) - B(k, j) * A(i, k);
                }
            }
        }
    } else {
        for (j = 0; j < n; j++) {
            for (k = 0; k < m; k++) {
                if (nounit) {
                    B(k, j) = B(k, j) / A(k, k);
                }
                for (i = k + 1; i < m; i++) {
                    B(i, j) = B(i, j) - B(k, j) * A(i, k);
                }
            }
        }
    }
    return;
}
void dtrsm(char side, char uplo, char transa, char diag, int m, int n, double alpha, double* A, int lda, double* B,
           int ldb) {
    int i, j, k;

    // Only support side=='L', transa=='N', alpha==1.0.
    if (side != 'L' || transa != 'N' || alpha != 1.0) {
        printf("Not supported in DTRSM.\n");
        return;
    }

    if (m == 0 || n == 0) {
        return;
    }

    int nounit = diag == 'N';

    if (uplo == 'U') {
        for (j = 0; j < n; j++) {
            for (k = m - 1; k >= 0; k--) {
                if (nounit) {
                    B(k, j) = B(k, j) / A(k, k);
                }
                for (i = 0; i < k; i++) {
                    B(i, j) = B(i, j) - B(k, j) * A(i, k);
                }
            }
        }
    } else {
        for (j = 0; j < n; j++) {
            for (k = 0; k < m; k++) {
                if (nounit) {
                    B(k, j) = B(k, j) / A(k, k);
                }
                for (i = k + 1; i < m; i++) {
                    B(i, j) = B(i, j) - B(k, j) * A(i, k);
                }
            }
        }
    }
    return;
}

double dlange(char norm, int m, int n, double* A, int lda) {
    int i, j;

    // Frobenius norm
    if (norm == 'F') {
        double sum = 0.0;
        for (j = 0; j < n; ++j) {
            for (i = 0; i < m; ++i) {
                sum += A(i, j) * A(i, j);
            }
        }
        return sqrt(sum);
        // Infinity norm
    } else if (norm == 'I') {
        double* work = (double*)malloc(m * sizeof(double));
        memset(work, 0, m * sizeof(double));
        double max = 0.0;
        for (j = 0; j < n; ++j) {
            for (i = 0; i < m; ++i) {
                work[i] += fabs(A(i, j));
            }
        }
        for (i = 0; i < m; ++i) {
            if (max < work[i]) {
                max = work[i];
            }
        }
        free(work);
        return max;
    }
    return 0;
}

void dgemv(char trans, int m, int n, double alpha, double* A, int lda, double* X, int incx, double beta, double* Y,
           int incy) {
    int i, j;
    if (trans != 'N' || incx != 1 || incy != 1) {
        return;
    }

    if (beta != 1.0) {
        if (beta == 0.0) {
            for (i = 0; i < m; ++i) {
                Y[i] = 0;
            }
        } else {
            for (i = 0; i < m; ++i) {
                Y[i] = beta * Y[i];
            }
        }
    }

    if (alpha == 0.0) {
        return;
    }

    for (j = 0; j < n; ++j) {
        double temp = alpha * X[j];
        for (i = 0; i < m; ++i) {
            Y[i] += temp * A(i, j);
        }
    }
    return;
}
