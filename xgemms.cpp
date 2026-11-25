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
static void combine_blocks(int rows, int cols, const float* first, const float* second, int ld, float* dst, int dst_ld) {
    for (int col = 0; col < cols; ++col) {
        const auto offset = static_cast<size_t>(col) * ld;
        auto* packed = dst + static_cast<size_t>(col) * dst_ld;
        for (int row = 0; row < rows; row += 8)
            _mm256_storeu_ps(packed + row, pack_operand<Operation>(first, second, offset + row));
    }
}

void combine(int rows, int cols, const InputQuadrants& source, int ld, Operand operand, float* dst, int dst_ld) {
    const float* first = source[operand.first];
    const float* second = source[operand.second];
    if (operand.operation == Combine::Add)
        combine_blocks<Combine::Add>(rows, cols, first, second, ld, dst, dst_ld);
    else
        combine_blocks<Combine::Subtract>(rows, cols, first, second, ld, dst, dst_ld);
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

namespace {

// Pack every Strassen operand while its four source vectors are still in registers.
template <bool Left, std::size_t Slot>
inline __m256 combined_operand(const __m256 (&values)[4]) {
    constexpr auto operand = Left ? schedule[Slot].a : schedule[Slot].b;
    if constexpr (operand.operation == Combine::Add)
        return _mm256_add_ps(values[operand.first], values[operand.second]);
    else if constexpr (operand.operation == Combine::Subtract)
        return _mm256_sub_ps(values[operand.first], values[operand.second]);
    else
        return values[operand.first];
}

template <bool Left, bool Masked = false, int Size, std::size_t... Slot>
inline void pack_all(const InputQuadrants& src, std::size_t offset, float (&packed)[ProductCount][Size],
                     int dst, std::index_sequence<Slot...>, __m256i mask = {}) {
    const auto load = [&](const float* p) {
        if constexpr (Masked) return _mm256_maskload_ps(p + offset, mask);
        else return _mm256_loadu_ps(p + offset);
    };
    const __m256 values[4]{load(src[Q11]), load(src[Q12]), load(src[Q21]), load(src[Q22])};
    (_mm256_storeu_ps(packed[Slot] + dst, combined_operand<Left, Slot>(values)), ...);
}

template <int TileRows, int TileCols>
void fused_panel_tile(int rows, int cols, int k, const InputQuadrants& a, int lda,
                      const InputQuadrants& b, int ldb, const std::array<float*, 4>& c, int ldc) {
    constexpr int mr = 32, kc = 64;
    constexpr auto slots = std::make_index_sequence<ProductCount>{};
    alignas(64) float scratch[3 * TileRows * TileCols];
    alignas(64) float packed_a[ProductCount][kc * mr], packed_b[ProductCount][kc * TileCols];
    const auto products = workspace_products(c, ldc, scratch, rows, cols);
    for (int p = 0; p < k; p += kc) {
        const int kb = std::min(kc, k - p);
        const int full = kb / 8 * 8;
        const auto mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(kb - full), _mm256_setr_epi32(0,1,2,3,4,5,6,7));
        for (int j = 0; j < cols; ++j) {
            const auto offset = std::size_t(j) * ldb + p;
            for (int t = 0; t < full; t += 8)
                pack_all<false>(b, offset + t, packed_b, j * kc + t, slots);
            if (full < kb)
                pack_all<false, true>(b, offset + full, packed_b, j * kc + full, slots, mask);
        }
        for (int row = 0; row < rows; row += mr) {
            for (int t = 0; t < kb; ++t)
                for (int r = 0; r < mr; r += 8)
                    pack_all<true>(a, std::size_t(p + t) * lda + row + r, packed_a, t * mr + r, slots);
            for (std::size_t s = 0; s < ProductCount; ++s) {
                const auto [data, ld] = products[s];
                float* out[]{data + row};
                for (int j = 0; j < cols; j += 6)
                    update_32xn<GemmMode::Accumulate>(std::min(6, cols - j), kb, _mm256_set1_ps(1.0f),
                        packed_a[s], mr, packed_b[s] + j * kc, kc, p ? 1.0f : 0.0f, out, ld, std::size_t(j) * ld);
            }
        }
    }
    merge_products(rows, 0, cols, products, c, ldc);
}

// One job owns matching tiles in all four output quadrants. Its seven
// products and their reconstruction stay local to the same worker.
template <int TileRows, int TileCols = TileRows, bool PackTogether = false, typename T>
bool fused_level(int m, int n, int k, const T* a, int lda, const T* b, int ldb,
                 T* c, int ldc, int workers) {
    constexpr bool single = std::is_same_v<T, float>;
    // FP32 requires aligned microtiles. Use the nearest aligned pair of row
    // blocks and pack just the lower boundary when the pair exceeds M.
    const int mh = single ? (m / 64 + (m % 64 > 32)) * 32 : m / 2;
    const int nh = single ? n / 4 * 2 : n / 2;
    // The panel kernel masks its final B vector, leaving at most a rank-one update.
    const int kh = single && !PackTogether ? k / 16 * 8 : k / 2;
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
        if constexpr (PackTogether)
            fused_panel_tile<TileRows, TileCols>(rows, cols, kh, left, la, right, ldb, out, lc);
        else if constexpr (single)
            leaf_tile<128, TileCols, TileRows>(rows, cols, kh, left, la, 0, right, ldb, 0, out, lc);
        else
            dgemm_multi_io(rows, cols, kh, left, la, right, ldb, out, lc);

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
        // Amortize the seven packed panels over a long reduction and a full queue of tiles.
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
                    if constexpr (left.operation != Combine::Copy)
                        combine_blocks<left.operation>(half, cols, a[left.first] + std::size_t(col) * lda,
                            a[left.second] + std::size_t(col) * lda, lda, sa + std::size_t(col) * half, half);
                    if constexpr (right.operation != Combine::Copy)
                        combine_blocks<right.operation>(half, cols, b[right.first] + std::size_t(col) * ldb,
                            b[right.second] + std::size_t(col) * ldb, ldb, sb + std::size_t(col) * half, half);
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

template <int Width, bool PackedB = true>
inline void microkernel(int k, const double* a, const double* b, double* c, int ldc, bool add, int ldb = kc) {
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
            const auto rhs = _mm256_broadcast_sd(b + std::size_t(j) * (PackedB ? kc : ldb) + p);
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

void combine(int rows, int cols, const Inputs& source, int ld, Operand op, double* dst, int dst_ld) {
    for (int j = 0; j < cols; ++j) {
        const auto offset = std::size_t(j) * ld;
        const double* a = source[op.first] + offset;
        const double* b = source[op.second] + offset;
        double* out = dst + std::size_t(j) * dst_ld;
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

namespace {

template <int Width, bool Add>
inline void skinny_microkernel(int k, const float* a, const float* b, int ldb, float* c, int ldc) {
    float* outputs[]{c};
    update_16xn<Width, GemmMode::Accumulate>(k, _mm256_set1_ps(1.0f), a, 16, b, ldb,
                                             Add ? 1.0f : 0.0f, outputs, ldc, 0);
}

template <int Width, bool Add>
inline void skinny_microkernel(int k, const double* a, const double* b, int ldb, double* c, int ldc) {
    microkernel<Width, false>(k, a, b, c, ldc, Add, ldb);
}

template <int Width, bool Add, typename T>
void skinny_columns(int rows, int k, const T* packed, const T* b, int ldb, T* c, int ldc) {
    constexpr int mr = 64 / sizeof(T); // Two AVX vectors per output column.
    int i = 0;
    for (; i <= rows - mr; i += mr)
        skinny_microkernel<Width, Add>(k, packed + i * k, b, ldb, c + i, ldc);
    if (i < rows) {
        alignas(64) T edge[Width * mr];
        if constexpr (Add) {
            for (int j = 0; j < Width; ++j) {
                T* dst = edge + j * mr;
                std::copy_n(c + std::size_t(j) * ldc + i, rows - i, dst);
                std::fill(dst + (rows - i), dst + mr, T{});
            }
        }
        skinny_microkernel<Width, Add>(k, packed + i * k, b, ldb, edge, mr);
        for (int j = 0; j < Width; ++j)
            std::copy_n(edge + j * mr, rows - i, c + std::size_t(j) * ldc + i);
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
