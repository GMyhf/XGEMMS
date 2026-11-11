#include <algorithm>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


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

template <int Columns, bool Fused = false, int OutputCount = 2>
static inline void update_16xn(int kb, __m256 alpha, const float* a, size_t a_stride, const float* b, int ldb,
                               float beta, float* c, int ldc, float* c2 = nullptr,
                               float* const* extra_outputs = nullptr) {
    const __m256 beta_vec = _mm256_set1_ps(beta);
    __m256 top[Columns], bottom[Columns];
#pragma GCC unroll 6
    for (int col = 0; col < Columns; ++col) {
        if (Fused || beta == 0.0f) {
            top[col] = _mm256_setzero_ps();
            bottom[col] = _mm256_setzero_ps();
        } else {
            const float* dst = c + (size_t)col * ldc;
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
            if constexpr (!Fused)
                b_vec = _mm256_mul_ps(alpha, b_vec);
            top[col] = _mm256_fmadd_ps(a_top, b_vec, top[col]);
            bottom[col] = _mm256_fmadd_ps(a_bottom, b_vec, bottom[col]);
        }
    }
#pragma GCC unroll 6
    for (int col = 0; col < Columns; ++col) {
        const size_t offset = static_cast<size_t>(col) * ldc;
        float* dst = c + offset;
        if constexpr (Fused) {
            add_product(dst, top[col], beta);
            add_product(dst + 8, bottom[col], beta);
            if constexpr (OutputCount >= 2) {
                add_product(c2 + offset, top[col], beta);
                add_product(c2 + offset + 8, bottom[col], beta);
            }
            if constexpr (OutputCount > 2) {
                for (int i = 0; i < OutputCount - 2; ++i) {
                    float* extra = extra_outputs[i] + offset;
                    add_product(extra, top[col], beta);
                    add_product(extra + 8, bottom[col], beta);
                }
            }
        } else {
            _mm256_storeu_ps(dst, top[col]);
            _mm256_storeu_ps(dst + 8, bottom[col]);
        }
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
                    a_panel = &A(i, p);
                    if (pack_a) {
                        for (int kk = 0; kk < kb; ++kk)
                            memcpy(packed_a + kk * tile_m, &A(i, p + kk), tile_m * sizeof(float));
                        a_panel = packed_a;
                    }
                }
                for (int col = 0; col < tile_cols; col += 6) {
                    const int columns = std::min(6, tile_cols - col);
                    const float* b = kb != 0 ? &B(p, j + col) : nullptr;
                    for (int row = 0; row < tile_m; row += 16) {
                        const float* a = a_panel ? a_panel + row : nullptr;
                        float* c = &C(i + row, j + col);
                        if (columns == 6)
                            update_16xn<6>(kb, alpha_vec, a, a_stride, b, ldb, chunk_beta, c, ldc);
                        else if (columns == 4)
                            update_16xn<4>(kb, alpha_vec, a, a_stride, b, ldb, chunk_beta, c, ldc);
                        else
                            update_16xn<2>(kb, alpha_vec, a, a_stride, b, ldb, chunk_beta, c, ldc);
                    }
                }
                p += kb;
            } while (p < depth);
        }
    }
}

static inline void pack_combination(int rows, int cols, const float* first, const float* second, int ld,
                                    float alpha_first, float alpha_second, float* packed, int packed_ld) {
    const __m256 scale_first = _mm256_set1_ps(alpha_first);
    const __m256 scale_second = _mm256_set1_ps(alpha_second);
    for (int col = 0; col < cols; ++col) {
        const size_t offset = static_cast<size_t>(col) * ld;
        for (int row = 0; row < rows; row += 8) {
            __m256 value = _mm256_setzero_ps();
            if (alpha_first != 0.0f)
                value = _mm256_mul_ps(scale_first, _mm256_loadu_ps(first + offset + row));
            if (alpha_second != 0.0f)
                value = _mm256_fmadd_ps(scale_second, _mm256_loadu_ps(second + offset + row), value);
            _mm256_storeu_ps(packed + static_cast<size_t>(col) * packed_ld + row, value);
        }
    }
}

template <int InputCount>
static inline void pack_combination(int rows, int cols, const float* const (&inputs)[InputCount],
                                    size_t start, int ld, const float (&coefficients)[InputCount],
                                    float* packed, int packed_ld) {
    if constexpr (InputCount == 2) {
        pack_combination(rows, cols, coefficients[0] != 0.0f ? inputs[0] + start : nullptr,
                         coefficients[1] != 0.0f ? inputs[1] + start : nullptr, ld,
                         coefficients[0], coefficients[1], packed, packed_ld);
    } else {
        __m256 scales[InputCount];
        for (int i = 0; i < InputCount; ++i)
            scales[i] = _mm256_set1_ps(coefficients[i]);
        for (int col = 0; col < cols; ++col) {
            const size_t offset = start + static_cast<size_t>(col) * ld;
            for (int row = 0; row < rows; row += 8) {
                __m256 value = _mm256_setzero_ps();
                if (coefficients[0] != 0.0f)
                    value = _mm256_mul_ps(scales[0], _mm256_loadu_ps(inputs[0] + offset + row));
#pragma GCC unroll 8
                for (int i = 1; i < InputCount; ++i) {
                    if (coefficients[i] != 0.0f)
                        value = _mm256_fmadd_ps(scales[i], _mm256_loadu_ps(inputs[i] + offset + row), value);
                }
                _mm256_storeu_ps(packed + static_cast<size_t>(col) * packed_ld + row, value);
            }
        }
    }
}

// alphas holds the A coefficients followed by the B coefficients.
// Each disjoint output receives beta*C + P. M, N and K are multiples of 32.
// An input with a zero coefficient may be null.
template <int KC, int input_nums_A, int input_nums_B, int output_nums>
static void sgemm_fuse_nn(int m, int n, int k, const float* const* alphas,
                          const float* const (&A)[input_nums_A], int lda,
                          const float* const (&B)[input_nums_B], int ldb, float beta,
                          float* const (&C)[output_nums], int ldc) {
    static_assert(KC > 0 && KC % 8 == 0);
    static_assert(input_nums_A > 0 && input_nums_B > 0 && output_nums > 0);
    constexpr int tile_m = 32, tile_n = 48;
    if (m == 0 || n == 0)
        return;
    float a_coefficients[input_nums_A], b_coefficients[input_nums_B];
    for (int i = 0; i < input_nums_A; ++i)
        a_coefficients[i] = *alphas[i];
    for (int i = 0; i < input_nums_B; ++i)
        b_coefficients[i] = *alphas[input_nums_A + i];
    const auto nonzero = [](float coefficient) { return coefficient != 0.0f; };
    const bool has_a = std::any_of(a_coefficients, a_coefficients + input_nums_A, nonzero);
    const bool has_b = std::any_of(b_coefficients, b_coefficients + input_nums_B, nonzero);
    const int depth = has_a && has_b ? k : 0;
    if (depth == 0 && beta == 1.0f)
        return;
    const __m256 one = _mm256_set1_ps(1.0f);
    alignas(64) float packed_a[KC * tile_m];
    alignas(64) float packed_b[KC * tile_n];
    for (int j = 0; j < n; j += tile_n) {
        const int tile_cols = std::min(tile_n, n - j);
        int p = 0;
        do {
            const int kb = std::min(KC, depth - p);
            const float chunk_beta = p == 0 ? beta : 1.0f;
            // Reuse this B panel for all output row tiles.
            if (kb != 0) {
                const size_t offset = static_cast<size_t>(j) * ldb + p;
                // 只允许改这段函数
                pack_combination(kb, tile_cols, B, offset, ldb, b_coefficients, packed_b, KC);
                // 只允许改这段函数
            }
            for (int i = 0; i < m; i += tile_m) {
                if (kb != 0) {
                    const size_t offset = static_cast<size_t>(p) * lda + i;
                    // 只允许改这段函数
                    pack_combination(tile_m, kb, A, offset, lda, a_coefficients, packed_a, tile_m);
                    // 只允许改这段函数
                    // 不准大改架构，只把融合乘加的次数改多
                }
                for (int col = 0; col < tile_cols; col += 6) {
                    const int columns = std::min(6, tile_cols - col);
                    const float* b = packed_b + col * KC;
                    for (int row = 0; row < tile_m; row += 16) {
                        const float* a = packed_a + row;
                        const size_t offset = static_cast<size_t>(j + col) * ldc + i + row;
                        // 只允许改这段函数
                        float* c1 = C[0] + offset;
                        float* c2 = nullptr;
                        if constexpr (output_nums >= 2)
                            c2 = C[1] + offset;
                        float* extra_outputs[output_nums > 2 ? output_nums - 2 : 1];
                        if constexpr (output_nums > 2) {
                            for (int output = 2; output < output_nums; ++output)
                                extra_outputs[output - 2] = C[output] + offset;
                        }
                        if (columns == 6)
                            update_16xn<6, true, output_nums>(kb, one, a, tile_m, b, KC, chunk_beta, c1, ldc, c2, extra_outputs);
                        else if (columns == 4)
                            update_16xn<4, true, output_nums>(kb, one, a, tile_m, b, KC, chunk_beta, c1, ldc, c2, extra_outputs);
                        else
                            update_16xn<2, true, output_nums>(kb, one, a, tile_m, b, KC, chunk_beta, c1, ldc, c2, extra_outputs);
                        // 只允许改这段函数
                        // 只是算完之后多add_product几次
                    }
                }
            }
            p += kb;
        } while (p < depth);
    }
}

template <int KC, int input_nums_A = 2, int input_nums_B = 2, int output_nums = 2>
static void sgemm_fuse_nn(int m, int n, int k, const float* const* alphas,
                          const float* A1, const float* A2, int lda, const float* B1, const float* B2,
                          int ldb, float beta, float* C1, float* C2, int ldc) {
    static_assert(input_nums_A == 2 && input_nums_B == 2 && output_nums == 2);
    const float* a[] = {A1, A2};
    const float* b[] = {B1, B2};
    float* c[] = {C1, C2};
    sgemm_fuse_nn<KC, 2, 2, 2>(m, n, k, alphas, a, lda, b, ldb, beta, c, ldc);
}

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
