#include <algorithm>
#include <immintrin.h>
#include <math.h>
#include <memory>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>

#include "strassen_winograd.hpp"


#define HPLAI_INDEX2D(PTR, R, C, LDIM) (((PTR) + (R)) + sizeof(char) * (C) / sizeof(char) * (LDIM))
#define A(i, j) *HPLAI_INDEX2D(A, (i), (j), lda)
#define B(i, j) *HPLAI_INDEX2D(B, (i), (j), ldb)
#define C(i, j) *HPLAI_INDEX2D(C, (i), (j), ldc)

#if defined(__GNUC__) || defined(__clang__)
#define BLAS_ALWAYS_INLINE __attribute__((always_inline))
#else
#define BLAS_ALWAYS_INLINE
#endif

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
                               float beta, float* const (&outputs)[OutputCount], int ldc, size_t tile_offset = 0) {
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

template <int TileColumns, typename Update>
static inline BLAS_ALWAYS_INLINE void for_column_tiles(int n, const Update& update) {
    static_assert(TileColumns > 0 && TileColumns % 6 == 0);
    int j = 0;
    for (; n - j >= TileColumns; j += TileColumns)
        update(std::integral_constant<int, 0>{}, j, TileColumns);

    const int columns = n - j;
    if (columns == 0)
        return;
    // Only the final tile can have a partial microkernel column block.
    switch (columns % 6) {
    case 0: update(std::integral_constant<int, 0>{}, j, columns); break;
    case 2: update(std::integral_constant<int, 2>{}, j, columns); break;
    case 4: update(std::integral_constant<int, 4>{}, j, columns); break;
    }
}

template <int TailColumns, typename Update>
static inline void for_column_blocks(int columns, const Update& update) {
    const int full_columns = columns - TailColumns;
    for (int col = 0; col < full_columns; col += 6)
        update(std::integral_constant<int, 6>{}, col);
    if constexpr (TailColumns != 0)
        update(std::integral_constant<int, TailColumns>{}, full_columns);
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
    for_column_tiles<tile_n>(n, [&](auto tail, int j, int tile_cols) {
        constexpr int tail_columns = decltype(tail)::value;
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
                for_column_blocks<tail_columns>(tile_cols, [&](auto width, int col) {
                    constexpr int columns = decltype(width)::value;
                    const float* b = kb != 0 ? &B(p, j + col) : nullptr;
                    for (int row = 0; row < tile_m; row += 16) {
                        const float* a = a_panel ? a_panel + row : nullptr;
                        float* const outputs[] = {&C(i + row, j + col)};
                        update_16xn<columns>(kb, alpha_vec, a, a_stride, b, ldb, chunk_beta, outputs, ldc);
                    }
                });
                p += kb;
            } while (p < depth);
        }
    });
}

// alphas holds the A coefficients followed by the B coefficients.
// Each disjoint output receives beta*C + P. M, N and K are multiples of 32.
// Every listed A and B input is read when K is positive.
// PackC buffers one column panel of P and applies beta when scattering it to C.
template <int KC, int input_nums_A, int input_nums_B, int output_nums, bool PackC = false>
static void sgemm_fuse_nn(int m, int n, int k, const float* const* alphas,
                          const float* const (&A)[input_nums_A], int lda,
                          const float* const (&B)[input_nums_B], int ldb, float beta,
                          float* const (&C)[output_nums], int ldc) {
    static_assert(KC > 0 && KC % 8 == 0);
    static_assert(input_nums_A > 0 && input_nums_B > 0 && output_nums > 0);
    constexpr int tile_m = 32, tile_n = PackC ? 144 : 48;
    if (m == 0 || n == 0 || (k == 0 && beta == 1.0f))
        return;
    __m256 a_scales[input_nums_A], b_scales[input_nums_B];
    for (int i = 0; i < input_nums_A; ++i)
        a_scales[i] = _mm256_broadcast_ss(alphas[i]);
    for (int i = 0; i < input_nums_B; ++i)
        b_scales[i] = _mm256_broadcast_ss(alphas[input_nums_A + i]);
    const __m256 one = _mm256_set1_ps(1.0f);
    alignas(64) float packed_a[KC * tile_m];
    alignas(64) float packed_b[KC * tile_n];
    std::unique_ptr<float[]> packed_c;
    if constexpr (PackC)
        packed_c.reset(new float[static_cast<size_t>(m) * tile_n]);
    float* const product[] = {packed_c.get()};
    for_column_tiles<tile_n>(n, [&](auto tail, int j, int tile_cols) BLAS_ALWAYS_INLINE {
        constexpr int tail_columns = decltype(tail)::value;
        int p = 0;
        do {
            const int kb = std::min(KC, k - p);
            const float chunk_beta = p == 0 ? beta : 1.0f;
            // Reuse this B panel for all output row tiles.
            for (int col = 0; col < tile_cols; ++col) {
                const size_t col_offset = static_cast<size_t>(j + col) * ldb + p;
                for (int kk = 0; kk < kb; kk += 8) {
                    const size_t offset = col_offset + kk;
                    __m256 value = _mm256_setzero_ps();
#pragma GCC unroll 8
                    for (int input = 0; input < input_nums_B; ++input)
                        value = _mm256_fmadd_ps(b_scales[input], _mm256_loadu_ps(B[input] + offset), value);
                    _mm256_storeu_ps(packed_b + col * KC + kk, value);
                }
            }
            for (int i = 0; i < m; i += tile_m) {
                for (int kk = 0; kk < kb; ++kk) {
                    const size_t col_offset = static_cast<size_t>(p + kk) * lda + i;
                    for (int row = 0; row < tile_m; row += 8) {
                        const size_t offset = col_offset + row;
                        __m256 value = _mm256_setzero_ps();
#pragma GCC unroll 8
                        for (int input = 0; input < input_nums_A; ++input)
                            value = _mm256_fmadd_ps(a_scales[input], _mm256_loadu_ps(A[input] + offset), value);
                        _mm256_storeu_ps(packed_a + kk * tile_m + row, value);
                    }
                }
                for_column_blocks<tail_columns>(tile_cols, [&](auto width, int col) {
                    constexpr int columns = decltype(width)::value;
                    const float* b = packed_b + col * KC;
                    for (int row = 0; row < tile_m; row += 16) {
                        const float* a = packed_a + row;
                        if constexpr (PackC) {
                            const size_t offset = static_cast<size_t>(i) * tile_n + col * tile_m + row;
                            update_16xn<columns, GemmMode::PackedC>(kb, one, a, tile_m, b, KC,
                                                                   p == 0 ? 0.0f : 1.0f, product, tile_m, offset);
                        } else {
                            const size_t offset = static_cast<size_t>(j + col) * ldc + i + row;
                            update_16xn<columns, GemmMode::Fused>(kb, one, a, tile_m, b, KC, chunk_beta, C, ldc, offset);
                        }
                    }
                });
            }
            p += kb;
        } while (p < k);
        if constexpr (PackC) {
            // Each row tile of the product has a leading dimension of tile_m.
            for (int col = 0; col < tile_cols; ++col) {
                const size_t c_col = static_cast<size_t>(j + col) * ldc;
                for (int i = 0; i < m; i += tile_m) {
                    const float* src = product[0] + static_cast<size_t>(i) * tile_n + col * tile_m;
                    for (int row = 0; row < tile_m; row += 8) {
                        const __m256 value = _mm256_loadu_ps(src + row);
                        for (float* dst : C)
                            add_product(dst + c_col + i + row, value, beta);
                    }
                }
            }
        }
    });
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

#undef BLAS_ALWAYS_INLINE

namespace winograd_detail {

void leaf(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    const int mh = m / 2, nh = n / 2, kh = k / 2;
    const auto run = [&](auto chunk, auto pack) {
        constexpr int KC = decltype(chunk)::value;
        constexpr bool PackC = decltype(pack)::value;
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
    };
    if (k <= 256)
        run(std::integral_constant<int, 32>{}, std::false_type{});
    else
        run(std::integral_constant<int, 8>{}, std::true_type{});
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
