#include "strassen.hpp"

#include <immintrin.h>

namespace strassen_detail {
namespace {

using Inputs = std::array<const double*, 4>;
using Outputs = std::array<double*, 4>;
struct LeafProduct { double* data; int ld; };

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
void product(int rows, int cols, int k, const Inputs& a, int lda, const Inputs& b, int ldb, LeafProduct out) {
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
            const auto blocks = workspace_products<LeafProduct>(qc, ldc, scratch, m, n);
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
