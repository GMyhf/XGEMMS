#include <algorithm>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "strassen.hpp"


#define HPLAI_INDEX2D(PTR, R, C, LDIM) (((PTR) + (R)) + sizeof(char) * (C) / sizeof(char) * (LDIM))
#define A(i, j) *HPLAI_INDEX2D(A, (i), (j), lda)
#define B(i, j) *HPLAI_INDEX2D(B, (i), (j), ldb)
#define C(i, j) *HPLAI_INDEX2D(C, (i), (j), ldc)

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

namespace strassen_detail {

using InputQuadrants = std::array<const float*, 4>;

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
static void leaf_products(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
                          float* c, int ldc) {
    const int mh = m / 2, nh = n / 2, kh = k / 2;
    const auto qa = quadrants(a, mh, kh, lda);
    const auto qb = quadrants(b, kh, nh, ldb);
    const auto qc = quadrants(c, mh, nh, ldc);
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

void leaf(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    if (k <= 256) {
        leaf_products<32, 48, 128>(m, n, k, a, lda, b, ldb, c, ldc);
    } else {
        leaf_products<64, 144, 128>(m, n, k, a, lda, b, ldb, c, ldc);
    }
}

} // namespace strassen_detail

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
