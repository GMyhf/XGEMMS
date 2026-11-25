#include <algorithm>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <utility>

#ifdef _OPENMP
#include <atomic>
#include <exception>
#include <omp.h>
#endif

#include "xgemms.hpp"

template <int Width, bool Scale = false>
static inline void microkernel(int k, const float* a, size_t lda, const float* b, size_t ldb,
                               const float* prior, int prior_ld, float* dst, int ld, float beta, float alpha = 1.0f) {
    __m256 top[Width], bottom[Width];
#pragma GCC unroll 6
    for (int j = 0; j < Width; ++j) {
        top[j] = bottom[j] = _mm256_setzero_ps();
        if (beta != 0) {
            const float* col = prior + size_t(j) * prior_ld;
            top[j] = _mm256_loadu_ps(col);
            bottom[j] = _mm256_loadu_ps(col + 8);
            if constexpr (Scale) {
                if (beta != 1) {
                    top[j] = _mm256_mul_ps(top[j], _mm256_set1_ps(beta));
                    bottom[j] = _mm256_mul_ps(bottom[j], _mm256_set1_ps(beta));
                }
            }
        }
    }
    for (int t = 0; t < k; ++t) {
        const auto a0 = _mm256_loadu_ps(a + size_t(t) * lda);
        const auto a1 = _mm256_loadu_ps(a + size_t(t) * lda + 8);
#pragma GCC unroll 6
        for (int j = 0; j < Width; ++j) {
            auto bj = _mm256_broadcast_ss(b + size_t(j) * ldb + t);
            if constexpr (Scale) bj = _mm256_mul_ps(_mm256_set1_ps(alpha), bj);
            top[j] = _mm256_fmadd_ps(a0, bj, top[j]);
            bottom[j] = _mm256_fmadd_ps(a1, bj, bottom[j]);
        }
    }
#pragma GCC unroll 6
    for (int j = 0; j < Width; ++j) {
        float* out = dst + size_t(j) * ld;
        _mm256_storeu_ps(out, top[j]);
        _mm256_storeu_ps(out + 8, bottom[j]);
    }
}

template <int Width>
static inline void microkernel(int k, const double* a, size_t lda, const double* b, size_t ldb,
                               const double* prior, int prior_ld, double* dst, int ld, bool add) {
    __m256d top[Width], bottom[Width];
#pragma GCC unroll 6
    for (int j = 0; j < Width; ++j) {
        top[j] = bottom[j] = _mm256_setzero_pd();
        if (add) {
            const double* col = prior + size_t(j) * prior_ld;
            top[j] = _mm256_loadu_pd(col);
            bottom[j] = _mm256_loadu_pd(col + 4);
        }
    }
    for (int t = 0; t < k; ++t) {
        const auto a0 = _mm256_loadu_pd(a + size_t(t) * lda);
        const auto a1 = _mm256_loadu_pd(a + size_t(t) * lda + 4);
#pragma GCC unroll 6
        for (int j = 0; j < Width; ++j) {
            const auto bj = _mm256_broadcast_sd(b + size_t(j) * ldb + t);
            top[j] = _mm256_fmadd_pd(a0, bj, top[j]);
            bottom[j] = _mm256_fmadd_pd(a1, bj, bottom[j]);
        }
    }
#pragma GCC unroll 6
    for (int j = 0; j < Width; ++j) {
        double* out = dst + size_t(j) * ld;
        _mm256_storeu_pd(out, top[j]);
        _mm256_storeu_pd(out + 4, bottom[j]);
    }
}

template <int KC>
static void sgemm_nn(int m, int n, int k, float alpha, const float* A, int lda, const float* B, int ldb,
                     float beta, float* C, int ldc) {
    static_assert(KC > 0);
    constexpr int tile_m = 32, tile_n = 48;
    const int depth = alpha == 0.0f ? 0 : k;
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
                    for (int r = 0; r < tile_m; r += 16) {
                        const float* lhs = kb ? a_panel + r : nullptr;
                        float* dst = C + offset + r;
                        if (columns == 6) microkernel<6, true>(kb, lhs, a_stride, b, ldb, dst, ldc, dst, ldc, chunk_beta, alpha);
                        else if (columns == 4) microkernel<4, true>(kb, lhs, a_stride, b, ldb, dst, ldc, dst, ldc, chunk_beta, alpha);
                        else microkernel<2, true>(kb, lhs, a_stride, b, ldb, dst, ldc, dst, ldc, chunk_beta, alpha);
                    }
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

template <Combine Op, typename T>
static inline void pack_geam(int count, const T* x, const T* y, T* __restrict dst) {
    for (int i = 0; i < count; ++i) {
        if constexpr (Op == Combine::Add) dst[i] = x[i] + y[i];
        else if constexpr (Op == Combine::Subtract) dst[i] = x[i] - y[i];
        else dst[i] = x[i];
    }
}

// A product can already occupy its output quadrant; read all seven values before storing.
template <typename T>
static inline void reconstruct(int count, const T* m1, const T* m2, const T* m3, const T* m4,
                               const T* m5, const T* m6, const T* m7, T* c11, T* c12, T* c21, T* c22) {
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int i = 0; i < count; ++i) {
        const T r11 = (m1[i] + m4[i]) + (m7[i] - m5[i]);
        const T r12 = m3[i] + m5[i], r21 = m2[i] + m4[i];
        const T r22 = (m1[i] - m2[i]) + (m3[i] + m6[i]);
        c11[i] = r11;
        c12[i] = r12;
        c21[i] = r21;
        c22[i] = r22;
    }
}

// The two packers evaluate input GEAMs. The optional output GEAM receives
// a completed microtile column exactly once, after its last K panel.
template <int KC, int Cols, typename T, class PackA, class PackB, class Finish>
static void gemm_geam(int rows, int cols, int k, int lda, int ldb, T* product, int pitch,
                      const PackA& pack_a, const PackB& pack_b, const Finish& finish) {
    constexpr bool has_output_geam = !std::is_same_v<Finish, std::nullptr_t>;
    constexpr int mr = 64 / sizeof(T);
    // Pack two register tiles at a time. The FP32 scheduler supplies full 32-row panels.
    constexpr int pack_rows = 2 * mr;
    alignas(64) T pa[KC * pack_rows], pb[KC * Cols];
    for (int p = 0; p < k;) {
        const int kb = std::min(KC, k - p);
        const bool last = kb == k - p;
        for (int j = 0; j < cols; ++j) {
            const size_t src = size_t(j) * ldb + p;
            pack_b(src, kb, pb + j * KC);
        }
        for (int row = 0; row < rows; row += pack_rows) {
            const int active = std::is_same_v<T, float> ? pack_rows : std::min(pack_rows, rows - row);
            if (active == pack_rows) {
                for (int t = 0; t < kb; ++t) {
                    const size_t src = size_t(p + t) * lda + row;
                    pack_a(src, pack_rows, pa + t * pack_rows);
                }
            } else {
                for (int t = 0; t < kb; ++t) {
                    const size_t src = size_t(p + t) * lda + row;
                    T* dest = pa + t * pack_rows;
                    pack_a(src, active, dest);
                    std::fill(dest + active, dest + pack_rows, T{});
                }
            }
            for (int col = 0; col < cols;) {
                const int left_cols = cols - col;
                const int width = left_cols >= 6 ? 6 : left_cols >= 4 ? 4 : left_cols >= 2 ? 2 : 1;
                const T* rhs = pb + col * KC;
                for (int r = 0; r < active; r += mr) {
                    const int live = std::min(mr, active - r);
                    const T* lhs = pa + r;
                    T* dst = product + size_t(col) * pitch + row + r;
                    const T* prev = dst;
                    int prev_ld = pitch;
                    alignas(64) T edge[6 * mr];
                    if (live < mr && p) {
                        for (int j = 0; j < width; ++j) {
                            T* to = edge + j * mr;
                            std::copy_n(dst + size_t(j) * pitch, live, to);
                            std::fill(to + live, to + mr, T{});
                        }
                        prev = edge;
                        prev_ld = mr;
                    }
                    const bool post = has_output_geam && last;
                    T* result = post || live < mr ? edge : dst;
                    const int ld = result == edge ? mr : pitch;
                    if (width == 6) microkernel<6>(kb, lhs, pack_rows, rhs, KC, prev, prev_ld, result, ld, p != 0);
                    else if (width == 4) microkernel<4>(kb, lhs, pack_rows, rhs, KC, prev, prev_ld, result, ld, p != 0);
                    else if (width == 2) microkernel<2>(kb, lhs, pack_rows, rhs, KC, prev, prev_ld, result, ld, p != 0);
                    else microkernel<1>(kb, lhs, pack_rows, rhs, KC, prev, prev_ld, result, ld, p != 0);
                    if constexpr (has_output_geam) {
                        if (last) {
                            for (int j = 0; j < width; ++j)
                                finish(row + r, col + j, live, edge + j * mr);
                            continue;
                        }
                    }
                    if (live < mr) {
                        for (int j = 0; j < width; ++j)
                            std::copy_n(edge + j * mr, live, dst + size_t(j) * pitch);
                    }
                }
                col += width;
            }
        }
        p += kb;
    }
}

template <Product P, int KC, int Cols, bool Reconstruct, typename T>
static void strassen_product(int rows, int cols, int k, const std::array<const T*, 4>& a, int lda,
                             const std::array<const T*, 4>& b, int ldb, const std::array<T*, 4>& c, int ldc,
                             T* dst, int pitch, const T* scratch) {
    constexpr auto left = schedule[P].a, right = schedule[P].b;
    const auto pack_a = [&](size_t src, int n, T* to) {
        pack_geam<left.operation>(n, a[left.first] + src, a[left.second] + src, to);
    };
    const auto pack_b = [&](size_t src, int n, T* to) {
        pack_geam<right.operation>(n, b[right.first] + src, b[right.second] + src, to);
    };
    if constexpr (Reconstruct && P == M7) {
        const auto finish = [&](int row, int col, int n, const T* m7) {
            const size_t out = size_t(col) * ldc + row;
            const T* m1 = scratch + size_t(col) * rows + row;
            const T* m4 = m1 + size_t(rows) * cols;
            const T* m5 = m4 + size_t(rows) * cols;
            reconstruct(n, m1, c[Q22] + out, c[Q11] + out, m4, m5, c[Q12] + out, m7,
                        c[Q11] + out, c[Q12] + out, c[Q21] + out, c[Q22] + out);
        };
        if constexpr (std::is_same_v<T, double>) {
            // For one short K panel, run the same output GEAM on contiguous tile columns.
            if (k <= KC) {
                gemm_geam<KC, Cols>(rows, cols, k, lda, ldb, dst, pitch, pack_a, pack_b, nullptr);
                for (int j = 0; j < cols; ++j) finish(0, j, rows, dst + size_t(j) * pitch);
                return;
            }
        }
        gemm_geam<KC, Cols>(rows, cols, k, lda, ldb, dst, pitch, pack_a, pack_b, finish);
    } else {
        gemm_geam<KC, Cols>(rows, cols, k, lda, ldb, dst, pitch, pack_a, pack_b, nullptr);
    }
}

template <int KC, int Cols, bool Reconstruct, typename T, std::size_t... I>
static constexpr auto product_kernels(std::index_sequence<I...>) {
    return std::array{&strassen_product<static_cast<Product>(I), KC, Cols, Reconstruct, T>...};
}

// Four products use C as workspace; M1, M4 and M5 stay in tile-local storage.
// M7 reconstructs all four quadrants from completed products.
template <int KC, int Cols, int Rows, typename T>
static void leaf_tile(int rows, int cols, int k, const std::array<const T*, 4>& a, int lda, int row,
                      const std::array<const T*, 4>& b, int ldb, int col, const std::array<T*, 4>& c, int ldc) {
    auto qa = a;
    auto qb = b;
    auto qc = c;
    for (auto& ptr : qa) ptr += row;
    for (auto& ptr : qb) ptr += size_t(col) * ldb;
    for (auto& ptr : qc) ptr += size_t(col) * ldc + row;
    alignas(64) T scratch[3 * Rows * Cols];
    const auto dst = workspace_products(qc, ldc, scratch, rows, cols);
    constexpr auto products = product_kernels<KC, Cols, true, T>(std::make_index_sequence<ProductCount>{});
    for (int i = 0; i < ProductCount; ++i)
        products[i](rows, cols, k, qa, lda, qb, ldb, qc, ldc, dst[i].data, dst[i].ld, scratch);
}

void multiply_product_256(int index, const InputQuadrants& a, int lda, const InputQuadrants& b, int ldb,
                          ProductBlock result) {
    constexpr auto products = product_kernels<256, 256, false, float>(std::make_index_sequence<ProductCount>{});
    products[index](256, 256, 256, a, lda, b, ldb, {result.data}, result.ld, result.data, result.ld, nullptr);
}

template <typename Block, typename T>
static void merge_columns(int rows, int begin, int end, const std::array<Block, ProductCount>& p,
                          const std::array<T*, 4>& c, int ldc) {
    for (int j = begin; j < end; ++j) {
        const T* m[ProductCount];
        for (int s = 0; s < ProductCount; ++s) m[s] = p[s].data + size_t(j) * p[s].ld;
        const size_t offset = size_t(j) * ldc;
        reconstruct(rows, m[M1], m[M2], m[M3], m[M4], m[M5], m[M6], m[M7],
                    c[Q11] + offset, c[Q12] + offset, c[Q21] + offset, c[Q22] + offset);
    }
}

void merge_products(int rows, int begin, int end, const ProductBlocks& p, const std::array<float*, 4>& c, int ldc) {
    merge_columns(rows, begin, end, p, c, ldc);
}

template <typename T>
static void combine_operand(int rows, int cols, const std::array<const T*, 4>& source, int ld,
                            Operand op, T* dst, int dst_ld) {
    for (int col = 0; col < cols; ++col) {
        const T* x = source[op.first] + size_t(col) * ld;
        const T* y = source[op.second] + size_t(col) * ld;
        T* to = dst + size_t(col) * dst_ld;
        if (op.operation == Combine::Add) pack_geam<Combine::Add>(rows, x, y, to);
        else if (op.operation == Combine::Subtract) pack_geam<Combine::Subtract>(rows, x, y, to);
        else std::copy_n(x, rows, to);
    }
}

void combine(int rows, int cols, const InputQuadrants& src, int ld, Operand op, float* dst, int dst_ld) {
    combine_operand(rows, cols, src, ld, op, dst, dst_ld);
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
    if (!rows || !cols) return;
    if (!k) {
        for (float* out : c)
            for (int col = 0; col < cols; ++col)
                std::fill_n(out + size_t(col) * ldc, rows, 0.0f);
        return;
    }
    if (rows == 128 && cols == 128 && k == 128) {
        // Pack A once across all columns of the 128-square product.
        fused_tiles<32, 128, 128>(128, 128, 128, a, lda, b, ldb, c, ldc);
    } else if (k <= 128) {
        fused_tiles<32, 48, 128>(rows, cols, k, a, lda, b, ldb, c, ldc);
    } else {
        fused_tiles<64, 144, 128>(rows, cols, k, a, lda, b, ldb, c, ldc);
    }
}

namespace {

// One job owns matching tiles in all four output quadrants. Its seven
// products and their reconstruction stay local to the same worker.
template <int TileRows, int TileCols = TileRows, bool FullHalfK = false, typename T>
bool fused_level(int m, int n, int k, const T* a, int lda, const T* b, int ldb,
                 T* c, int ldc, int workers) {
    constexpr bool single = std::is_same_v<T, float>;
    // FP32 requires aligned microtiles. Use the nearest aligned pair of row
    // blocks and pack just the lower boundary when the pair exceeds M.
    const int mh = single ? (m / 64 + (m % 64 > 32)) * 32 : m / 2;
    const int nh = single ? n / 4 * 2 : n / 2;
    // Long reductions take the full half K; only an odd last term needs a fringe update.
    const int kh = single && !FullHalfK ? k / 16 * 8 : k / 2;
    if (!mh || !nh || !kh || mh >= m) return false;
    const int lower = std::min(mh, m - mh), body_m = mh + lower;
    const int row_tiles = (mh - 1) / TileRows + 1, col_tiles = (nh - 1) / TileCols + 1;
    const auto body_jobs = static_cast<long long>(row_tiles) * col_tiles;
    const int right_jobs = n > 2 * nh ? (body_m - 1) / TileRows + 1 : 0;
    const int bottom_jobs = m > body_m ? (n - 1) / TileCols + 1 : 0;
    const auto jobs = body_jobs + right_jobs + bottom_jobs;
    workers = static_cast<int>(std::min<long long>(workers, jobs));

    const auto qa = quadrants(a, mh, kh, lda), qb = quadrants(b, kh, nh, ldb);
    const auto qc = quadrants(c, mh, nh, ldc);
    const int edge_row = lower == mh ? mh : lower / TileRows * TileRows;
    const int edge_rows = mh - edge_row;
    const int edge_tile = std::min(TileRows, edge_rows);
    std::unique_ptr<T[]> edge_a, edge_c;
    if (edge_rows) {
        edge_a.reset(new (std::nothrow) T[std::size_t(4) * edge_rows * kh]);
        edge_c.reset(new (std::nothrow) T[std::size_t(workers) * 4 * edge_tile * TileCols]);
        if (!edge_a || !edge_c) return false;
        for (int q = 0; q < 4; ++q)
            pack_padded((q >= Q21 ? lower : mh) - edge_row, kh, qa[q] + edge_row, lda,
                        edge_rows, kh, edge_a.get() + std::size_t(q) * edge_rows * kh);
    }
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if(workers > 1) schedule(dynamic, 1)
#endif
    for (long long job = 0; job < jobs; ++job) {
        if (job >= body_jobs + right_jobs) {
            const int col = static_cast<int>(job - body_jobs - right_jobs) * TileCols;
            gemm(m - body_m, std::min(TileCols, n - col), k, a + body_m, lda, b + std::size_t(col) * ldb, ldb,
                 c + body_m + std::size_t(col) * ldc, ldc, false);
            continue;
        }
        if (job >= body_jobs) {
            const int row = static_cast<int>(job - body_jobs) * TileRows;
            gemm(std::min(TileRows, body_m - row), n - 2 * nh, k, a + row, lda, b + std::size_t(2 * nh) * ldb,
                 ldb, c + row + std::size_t(2 * nh) * ldc, ldc, false);
            continue;
        }

        const int row = static_cast<int>(job % row_tiles) * TileRows, col = static_cast<int>(job / row_tiles) * TileCols;
        const int rows = std::min(TileRows, mh - row), cols = std::min(TileCols, nh - col);
        const bool edge = row >= edge_row;
        auto left = qa, right = qb;
        auto out = qc;
#ifdef _OPENMP
        const int worker = omp_get_thread_num();
#else
        const int worker = 0;
#endif
        for (int q = 0; q < 4; ++q) {
            left[q] = edge ? edge_a.get() + std::size_t(q) * edge_rows * kh + (row - edge_row) : qa[q] + row;
            right[q] += std::size_t(col) * ldb;
            out[q] = edge ? edge_c.get() + (std::size_t(worker) * 4 + q) * edge_tile * TileCols
                          : qc[q] + row + std::size_t(col) * ldc;
        }
        const int la = edge ? edge_rows : lda, lc = edge ? rows : ldc;
        leaf_tile<128, TileCols, TileRows>(rows, cols, kh, left, la, 0, right, ldb, 0, out, lc);

        if (!edge && k == 2 * kh) continue;
        for (int q = 0; q < 4; ++q) {
            const int r = row + (q >= Q21 ? mh : 0);
            const int j = col + (q == Q12 || q == Q22 ? nh : 0);
            const int valid = std::min(rows, m - r);
            if (valid <= 0) continue;
            T* dst = c + r + std::size_t(j) * ldc;
            if (edge) store_product(valid, cols, out[q], lc, dst, ldc, false);
            if (k != 2 * kh)
                gemm(valid, cols, k - 2 * kh, a + r + std::size_t(2 * kh) * lda, lda,
                     b + 2 * kh + std::size_t(j) * ldb, ldb, dst, ldc, true);
        }
    }
    return true;
}
} // namespace

template <typename T>
bool multiply_fused_level(int m, int n, int k, const T* a, int lda, const T* b, int ldb,
                          T* c, int ldc, int workers) {
    const auto tiles = ((static_cast<long long>(m) + 255) / 256) * ((static_cast<long long>(n) + 255) / 256);
    if constexpr (std::is_same_v<T, float>) {
        // Wide queues can use 96-column tiles and the full half K.
        if (workers > 1 && k >= 1024 && (std::min)(m, n) >= 1024 && tiles >= 8LL * workers)
            return fused_level<128, 96, true>(m, n, k, a, lda, b, ldb, c, ldc, workers);
    }
    if (workers > 1 && tiles < 3LL * workers)
        return fused_level<64>(m, n, k, a, lda, b, ldb, c, ldc, workers);
    return fused_level<128>(m, n, k, a, lda, b, ldb, c, ldc, workers);
}

template bool multiply_fused_level(int, int, int, const float*, int, const float*, int, float*, int, int);
template bool multiply_fused_level(int, int, int, const double*, int, const double*, int, double*, int, int);


#ifdef _OPENMP
namespace {

struct GraphTeam {
    // Each default (tied) OpenMP task resumes on its original worker.
    struct Worker { std::unique_ptr<float[]> blocks[7][3]; };
    std::unique_ptr<Worker[]> workers;
    std::atomic<bool> failed{false};
    explicit GraphTeam(int count) : workers(new (std::nothrow) Worker[count]) {}
};

class GraphBuffer {
    std::unique_ptr<float[]> data;
    std::unique_ptr<float[]>* reusable = nullptr;

public:
    GraphBuffer(GraphTeam& team, int depth, int count, std::size_t area) {
        const auto size = count * area;
        // At a given depth each of the three block sizes is constant for this call.
        if (size <= 1024 * 1024) {
            reusable = &team.workers[omp_get_thread_num()].blocks[depth][count - 1];
            data = std::move(*reusable);
        }
        if (!data) data.reset(new (std::nothrow) float[size]);
        if (!data) team.failed.store(true, std::memory_order_relaxed);
    }
    ~GraphBuffer() {
        if (reusable && !*reusable) *reusable = std::move(data);
    }
    float* get() const { return data.get(); }
};

template <int Depth>
void graph_node(int n, const float* a, int lda, const float* b, int ldb,
                float* c, int ldc, GraphTeam& team);

template <int Depth, std::size_t Slot>
void graph_product(int half, InputQuadrants a, int lda, InputQuadrants b, int ldb,
                   ProductBlock out, GraphTeam& team) {
#pragma omp task firstprivate(half, a, lda, b, ldb, out) shared(team)
    {
        if (!team.failed.load(std::memory_order_relaxed)) {
            constexpr auto left = schedule[Slot].a, right = schedule[Slot].b;
            constexpr int count = (left.operation != Combine::Copy) + (right.operation != Combine::Copy);
            static_assert(count >= 1);
            const auto area = std::size_t(half) * half;
            GraphBuffer sums(team, Depth, count, area);
            if (sums.get()) {
                float* sa = sums.get();
                float* sb = sa + (left.operation != Combine::Copy ? area : 0);
                const auto prepare = [&](int col, int cols) {
                    for (int j = col; j < col + cols; ++j) {
                        if constexpr (left.operation != Combine::Copy)
                            pack_geam<left.operation>(half, a[left.first] + size_t(j) * lda,
                                a[left.second] + size_t(j) * lda, sa + size_t(j) * half);
                        if constexpr (right.operation != Combine::Copy)
                            pack_geam<right.operation>(half, b[right.first] + size_t(j) * ldb,
                                b[right.second] + size_t(j) * ldb, sb + size_t(j) * half);
                    }
                };
                if (half >= 2048) {
                    const auto stripe = static_cast<unsigned>(std::max(1, 262144 / half));
#pragma omp taskloop grainsize(1) shared(prepare)
                    for (unsigned col = 0; col < static_cast<unsigned>(half); col += stripe)
                        prepare(col, std::min(stripe, static_cast<unsigned>(half) - col));
                } else {
                    prepare(0, half);
                }
                graph_node<Depth - 1>(half, left.operation == Combine::Copy ? a[left.first] : sa,
                    left.operation == Combine::Copy ? lda : half, right.operation == Combine::Copy ? b[right.first] : sb,
                    right.operation == Combine::Copy ? ldb : half, out.data, out.ld, team);
            }
        }
    }
}

template <int Depth, std::size_t... Slot>
void graph_children(int half, const InputQuadrants& a, int lda, const InputQuadrants& b, int ldb,
                    const ProductBlocks& products, GraphTeam& team, std::index_sequence<Slot...>) {
    (graph_product<Depth, Slot>(half, a, lda, b, ldb, products[Slot], team), ...);
}

template <int Depth>
void graph_node(int n, const float* a, int lda, const float* b, int ldb,
                float* c, int ldc, GraphTeam& team) {
    const int half = n / 2;
    const auto qa = quadrants(a, half, half, lda), qb = quadrants(b, half, half, ldb);
    const auto qc = quadrants(c, half, half, ldc);
    if constexpr (Depth == 1) {
        // One job owns the four output microtiles and merges its seven products in cache.
        constexpr int tile = 128;
        if (half <= tile) {
            leaf_tile<32, tile, tile>(half, half, half, qa, lda, 0, qb, ldb, 0, qc, ldc);
            return;
        }
#pragma omp taskgroup
        {
            for (int col = 0; col < half; col += tile)
                for (int row = 0; row < half; row += tile) {
#pragma omp task firstprivate(col, row, half, qa, qb, qc, lda, ldb, ldc)
                    leaf_tile<64, tile, tile>(std::min(tile, half - row), std::min(tile, half - col),
                                              half, qa, lda, row, qb, ldb, col, qc, ldc);
                }
        }
    } else {
        GraphBuffer scratch(team, Depth, 3, std::size_t(half) * half);
        if (!scratch.get()) return;
        const auto products = workspace_products(qc, ldc, scratch.get(), half, half);
#pragma omp taskgroup
        {
            graph_children<Depth>(half, qa, lda, qb, ldb, products, team, std::make_index_sequence<ProductCount>{});
        }
        if (team.failed.load(std::memory_order_relaxed)) return;
        if (half >= 1024) {
            const auto stripe = static_cast<unsigned>(std::max(1, 131072 / half));
#pragma omp taskloop grainsize(1) shared(products, qc)
            for (unsigned col = 0; col < static_cast<unsigned>(half); col += stripe)
                merge_products(half, col, std::min(static_cast<unsigned>(half), col + stripe), products, qc, ldc);
        } else {
            merge_products(half, 0, half, products, qc, ldc);
        }
    }
}
} // namespace
#endif

bool multiply_task_graph(int depth, int n, const float* a, int lda, const float* b, int ldb,
                         float* c, int ldc, int workers) {
#ifdef _OPENMP
    if (depth < 2 || depth > 6 || n < (32 << depth) || n % (32 << depth) || workers < 2) return false;
    GraphTeam team(workers);
    if (!team.workers) return false;
#pragma omp parallel num_threads(workers)
    {
#pragma omp single nowait
        {
            switch (depth) {
                case 2: graph_node<2>(n, a, lda, b, ldb, c, ldc, team); break;
                case 3: graph_node<3>(n, a, lda, b, ldb, c, ldc, team); break;
                case 4: graph_node<4>(n, a, lda, b, ldb, c, ldc, team); break;
                case 5: graph_node<5>(n, a, lda, b, ldb, c, ldc, team); break;
                case 6: graph_node<6>(n, a, lda, b, ldb, c, ldc, team); break;
            }
        }
    }
    return !team.failed.load(std::memory_order_relaxed);
#else
    (void)depth; (void)n; (void)a; (void)lda; (void)b; (void)ldb; (void)c; (void)ldc; (void)workers;
    return false;
#endif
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

namespace {

struct PanelAxis {
    int padded, step, parts;

    PanelAxis(int length, int alignment, int target)
        : padded(round_up(length, alignment)), step(alignment),
          parts(std::min(padded / step, std::max(1, static_cast<int>(
              (static_cast<long long>(length) + target / 2) / target)))) {}

    int start(int part) const {
        return static_cast<int>(static_cast<long long>(padded / step) * part / parts) * step;
    }
    int max_width() const { return ((padded / step - 1) / parts + 1) * step; }
};

} // namespace

template <typename T>
bool multiply_packed_tiles(int depth, int m, int n, int k, const T* a, int lda, const T* b, int ldb,
                           T* c, int ldc, int workers, RecursionKernel<T> kernel) {
    // Several output tiles per worker leave room for cores with different speeds.
    // Bound each tile so both compact operands can be reused in private cache.
    int across = 2;
    while (across < 8 && across * across < 4LL * workers) across *= 2;
    const int target = std::clamp(std::min(m, n) / across, 128, 768);
    constexpr bool fp32 = std::is_same_v<T, float>;
    if (!fits_packed_tile<T>(depth, m, n, k)) return false;
    const PanelAxis rows(m, (fp32 ? 32 : 8) << depth, target);
    const PanelAxis cols(n, (fp32 ? 2 : 1) << depth, target);
    const PanelAxis inner(k, (fp32 ? 8 : 1) << depth, 2 * target);
    if (!rows.parts || !cols.parts || !inner.parts) return false;

    const int mr = rows.max_width(), nc = cols.max_width(), kc = inner.max_width();
    const std::size_t area = std::size_t(mr) * nc;
    const std::size_t stride = 2 * area + workspace_elements<T>(mr, nc, kc, depth);
    const auto jobs = static_cast<long long>(rows.parts) * cols.parts;
    workers = static_cast<int>(std::min<long long>(workers, jobs));
    // Keep whole panels while the queue is long. Split the final wave in two
    // so a worker can help finish a panel that would otherwise run on one core.
    const int strips = workers > 1 && cols.padded / cols.step / cols.parts >= 2 ? 2 : 1;
    const auto whole_jobs = jobs - workers;
    const auto tasks = whole_jobs + static_cast<long long>(workers) * strips;
    const auto left_panels = static_cast<long long>(rows.parts) * inner.parts;
    const auto pack_jobs = left_panels + static_cast<long long>(inner.parts) * cols.parts;
    std::unique_ptr<T[]> ap(new T[std::size_t(rows.padded) * inner.padded]);
    std::unique_ptr<T[]> bp(new T[std::size_t(inner.padded) * cols.padded]);
    std::unique_ptr<T[]> work(new T[stride * workers]);

    // K-major A panels and column-major B panels are read-only after the barrier.
    const auto pa = [&](int row, int p, int width) {
        return ap.get() + std::size_t(p) * rows.padded + std::size_t(row) * width;
    };
    const auto pb = [&](int p, int col, int width) {
        return bp.get() + std::size_t(col) * inner.padded + std::size_t(p) * width;
    };
#ifdef _OPENMP
#pragma omp parallel num_threads(workers) if(workers > 1)
#endif
    {
#ifdef _OPENMP
        const int worker = omp_get_thread_num();
#pragma omp for schedule(static)
#else
        const int worker = 0;
#endif
        for (long long id = 0; id < pack_jobs; ++id) {
            if (id < left_panels) {
                const int ri = static_cast<int>(id % rows.parts), pi = static_cast<int>(id / rows.parts);
                const int row = rows.start(ri), p = inner.start(pi);
                const int height = rows.start(ri + 1) - row, width = inner.start(pi + 1) - p;
                pack_padded(std::min(height, m - row), std::min(width, k - p),
                            a + row + std::size_t(p) * lda, lda, height, width, pa(row, p, width));
            } else {
                const auto right = id - left_panels;
                const int pi = static_cast<int>(right % inner.parts), ci = static_cast<int>(right / inner.parts);
                const int p = inner.start(pi), col = cols.start(ci);
                const int height = inner.start(pi + 1) - p, width = cols.start(ci + 1) - col;
                pack_padded(std::min(height, k - p), std::min(width, n - col),
                            b + p + std::size_t(col) * ldb, ldb, height, width, pb(p, col, width));
            }
        }

        T* sum = work.get() + stride * worker;
        T* partial = sum + area;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long task = 0; task < tasks; ++task) {
            const auto id = task < whole_jobs ? task : whole_jobs + (task - whole_jobs) / strips;
            const int ri = static_cast<int>(id % rows.parts), ci = static_cast<int>(id / rows.parts);
            const int row = rows.start(ri), col = cols.start(ci);
            const int height = rows.start(ri + 1) - row, panel_cols = cols.start(ci + 1) - col;
            const int middle = panel_cols / cols.step / 2 * cols.step;
            const bool split = task >= whole_jobs && strips == 2;
            const int first = split && (task - whole_jobs) % 2 ? middle : 0;
            const int width = split && first == 0 ? middle : panel_cols - first;
            for (int pi = 0; pi < inner.parts; ++pi) {
                const int p = inner.start(pi), count = inner.start(pi + 1) - p;
                const T* rhs = pb(p, col, panel_cols) + std::size_t(first) * count;
                kernel(height, width, count, pa(row, p, count), height, rhs, count,
                       pi ? partial : sum, height, partial + area);
                if (pi) store_product(height, width, partial, height, sum, height, true);
            }
            store_product(std::min(height, m - row), std::min(width, n - col - first), sum, height,
                          c + row + std::size_t(col + first) * ldc, ldc, false);
        }
    }
    return true;
}

template bool multiply_packed_tiles<float>(int, int, int, int, const float*, int, const float*, int,
                                           float*, int, int, RecursionKernel<float>);
template bool multiply_packed_tiles<double>(int, int, int, int, const double*, int, const double*, int,
                                            double*, int, int, RecursionKernel<double>);

int current_worker() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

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

} // namespace

void combine(int rows, int cols, const Inputs& src, int ld, Operand op, double* dst, int dst_ld) {
    combine_operand(rows, cols, src, ld, op, dst, dst_ld);
}

void merge_products(int rows, int begin_col, int end_col, const std::array<DoubleProductBlock, ProductCount>& blocks,
                    const Outputs& c, int ldc) {
    merge_columns(rows, begin_col, end_col, blocks, c, ldc);
}

void store_product(int rows, int cols, const double* src, int ld, double* c, int ldc, bool add) {
    for (int j = 0; j < cols; ++j) {
        double* dst = c + std::size_t(j) * ldc;
        const double* col = src + std::size_t(j) * ld;
        if (add) {
            for (int i = 0; i < rows; ++i) dst[i] += col[i];
        } else std::copy_n(col, rows, dst);
    }
}

namespace {
template <bool Add, typename T>
void multiply_skinny(int m, int n, int k, const T* a, int lda, const T* b, int ldb, T* c, int ldc);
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
    // Long dot products on a short row or column strip otherwise traverse A
    // with its full leading dimension separately for every output column.
    if (static_cast<double>(m) * n * k >= 32768) {
        constexpr int inner_panel = 128;
        for (int inner = 0; inner < k;) {
            const int width = std::min(inner_panel, k - inner);
            const double* lhs = a + std::size_t(inner) * lda;
            if (add || inner)
                multiply_skinny<true>(m, n, width, lhs, lda, b + inner, ldb, c, ldc);
            else
                multiply_skinny<false>(m, n, width, lhs, lda, b + inner, ldb, c, ldc);
            inner += width;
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

    constexpr int tile = 128;
    for (int col = 0; col < cols;) {
        const int n = std::min(tile, cols - col);
        for (int row = 0; row < rows;) {
            const int m = std::min(tile, rows - row);
            leaf_tile<32, tile, tile>(m, n, k, a, lda, row, b, ldb, col, c, ldc);
            row += m;
        }
        col += n;
    }
}

namespace {

template <int Width, bool Add, typename T>
void skinny_columns(int rows, int k, const T* packed, const T* b, int ldb, T* c, int ldc) {
    constexpr int mr = 64 / sizeof(T); // Two AVX vectors per output column.
    int i = 0;
    for (; i <= rows - mr; i += mr) {
        T* dst = c + i;
        microkernel<Width>(k, packed + i * k, mr, b, ldb, dst, ldc, dst, ldc, Add);
    }
    if (i < rows) {
        const int live = rows - i;
        alignas(64) T edge[Width * mr];
        if constexpr (Add) {
            for (int j = 0; j < Width; ++j) {
                T* to = edge + j * mr;
                std::copy_n(c + size_t(j) * ldc + i, live, to);
                std::fill(to + live, to + mr, T{});
            }
        }
        microkernel<Width>(k, packed + i * k, mr, b, ldb, edge, mr, edge, mr, Add);
        for (int j = 0; j < Width; ++j)
            std::copy_n(edge + j * mr, live, c + size_t(j) * ldc + i);
    }
}

template <bool Add, typename T>
void multiply_skinny(int m, int n, int k, const T* a, int lda, const T* b, int ldb, T* c, int ldc) {
    constexpr int panel = 128, mr = 64 / sizeof(T);
    alignas(64) T packed[panel * skinny_max_k];
    for (int row = 0; row < m;) {
        const int rows = std::min(panel, m - row);
        int i = 0;
        for (; i <= rows - mr; i += mr)
            for (int p = 0; p < k; ++p)
                std::copy_n(a + std::size_t(p) * lda + row + i, mr, packed + i * k + p * mr);
        if (i < rows) {
            for (int p = 0; p < k; ++p) {
                T* dst = packed + i * k + p * mr;
                std::copy_n(a + std::size_t(p) * lda + row + i, rows - i, dst);
                std::fill(dst + (rows - i), dst + mr, T{});
            }
        }
        int j = 0;
        for (; j <= n - 6; j += 6)
            skinny_columns<6, Add>(rows, k, packed, b + std::size_t(j) * ldb, ldb, c + std::size_t(j) * ldc + row, ldc);
        if (n - j >= 4) {
            skinny_columns<4, Add>(rows, k, packed, b + std::size_t(j) * ldb, ldb, c + std::size_t(j) * ldc + row, ldc);
            j += 4;
        }
        if (n - j >= 2) {
            skinny_columns<2, Add>(rows, k, packed, b + std::size_t(j) * ldb, ldb, c + std::size_t(j) * ldc + row, ldc);
            j += 2;
        }
        if (j < n)
            skinny_columns<1, Add>(rows, k, packed, b + std::size_t(j) * ldb, ldb, c + std::size_t(j) * ldc + row, ldc);
        row += rows;
    }
}

template <typename T>
void direct_product(int m, int n, int k, const T* a, int lda, const T* b, int ldb, T* c, int ldc) {
    // Each panel continues the same dot products from C in increasing K order.
    const int panel = k <= skinny_max_k ? k : (std::is_same_v<T, float> ? 192 : skinny_max_k);
    for (int p = 0; p < k;) {
        const int count = std::min(panel, k - p);
        const T* lhs = a + std::size_t(p) * lda;
        if (p) multiply_skinny<true>(m, n, count, lhs, lda, b + p, ldb, c, ldc);
        else multiply_skinny<false>(m, n, count, lhs, lda, b + p, ldb, c, ldc);
        p += count;
    }
}

} // namespace

void skinny_product(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    direct_product(m, n, k, a, lda, b, ldb, c, ldc);
}

void skinny_product(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc) {
    direct_product(m, n, k, a, lda, b, ldb, c, ldc);
}

} // namespace strassen_detail
