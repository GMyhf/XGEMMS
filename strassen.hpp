#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>

namespace strassen_detail {

enum class Combine { Copy, Add, Subtract };
enum Quadrant { Q11, Q12, Q21, Q22 };
// Keep the product order used by the flat scheduler.
enum Product { M1, M3, M4, M2, M5, M6, M7, ProductCount };

struct Operand {
    Quadrant first, second;
    Combine operation;
};

struct ProductOperands {
    Operand a, b;
};

inline constexpr std::array<ProductOperands, ProductCount> schedule{{
    {{Q11, Q22, Combine::Add},      {Q11, Q22, Combine::Add}},      // M1
    {{Q11, Q11, Combine::Copy},     {Q12, Q22, Combine::Subtract}}, // M3
    {{Q22, Q22, Combine::Copy},     {Q21, Q11, Combine::Subtract}}, // M4
    {{Q21, Q22, Combine::Add},      {Q11, Q11, Combine::Copy}},     // M2
    {{Q11, Q12, Combine::Add},      {Q22, Q22, Combine::Copy}},     // M5
    {{Q21, Q11, Combine::Subtract}, {Q11, Q12, Combine::Add}},      // M6
    {{Q12, Q22, Combine::Subtract}, {Q21, Q22, Combine::Add}},      // M7
}};

template <typename T>
std::array<T*, 4> quadrants(T* matrix, int half_rows, int half_cols, int ld) {
    T* right = matrix + static_cast<std::size_t>(half_cols) * ld;
    return {matrix, right, matrix + half_rows, right + half_rows};
}

struct ProductBlock {
    float* data = nullptr;
    int ld = 0;
};
using ProductBlocks = std::array<ProductBlock, ProductCount>;

inline ProductBlocks in_place_products(const std::array<float*, 4>& c, int ldc) {
    ProductBlocks products{};
    products[M3] = {c[Q11], ldc};
    products[M6] = {c[Q12], ldc};
    products[M7] = {c[Q21], ldc};
    products[M2] = {c[Q22], ldc};
    return products;
}

inline ProductBlocks workspace_products(const std::array<float*, 4>& c, int ldc,
                                        float* workspace, int rows, int cols) {
    auto products = in_place_products(c, ldc);
    const auto elements = static_cast<std::size_t>(rows) * cols;
    products[M1] = {workspace, rows};
    products[M4] = {workspace + elements, rows};
    products[M5] = {workspace + 2 * elements, rows};
    return products;
}

void merge_products(int rows, int begin_col, int end_col, const ProductBlocks& products,
                    const std::array<float*, 4>& c, int ldc);

// Copy operands refer directly to their input block.
void combine(int rows, int cols, const std::array<const float*, 4>& source, int ld,
             Operand operand, float* dst);

void leaf(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc);
void multiply_product_256(int index, const std::array<const float*, 4>& a, int lda,
                          const std::array<const float*, 4>& b, int ldb, ProductBlock result);

template <int Depth>
void recurse(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
             float* c, int ldc, float* workspace) {
    if constexpr (Depth == 1) {
        leaf(m, n, k, a, lda, b, ldb, c, ldc);
    } else {
        const int mh = m / 2, nh = n / 2, kh = k / 2;
        const auto qa = quadrants(a, mh, kh, lda);
        const auto qb = quadrants(b, kh, nh, ldb);
        const auto qc = quadrants(c, mh, nh, ldc);
        float* sum_a = workspace;
        float* sum_b = sum_a + static_cast<std::size_t>(mh) * kh;
        float* product_workspace = sum_b + static_cast<std::size_t>(kh) * nh;
        const auto products = workspace_products(qc, ldc, product_workspace, mh, nh);
        float* child_workspace = product_workspace + 3 * static_cast<std::size_t>(mh) * nh;

        for (std::size_t i = 0; i < schedule.size(); ++i) {
            const auto [left, right] = schedule[i];
            const float* lhs = qa[left.first];
            const float* rhs = qb[right.first];
            int left_stride = lda, right_stride = ldb;
            if (left.operation != Combine::Copy) {
                combine(mh, kh, qa, lda, left, sum_a);
                lhs = sum_a;
                left_stride = mh;
            }
            if (right.operation != Combine::Copy) {
                combine(kh, nh, qb, ldb, right, sum_b);
                rhs = sum_b;
                right_stride = kh;
            }
            const auto [product, product_ld] = products[i];
            recurse<Depth - 1>(mh, nh, kh, lhs, left_stride, rhs, right_stride,
                               product, product_ld, child_workspace);
        }
        merge_products(mh, 0, nh, products, qc, ldc);
    }
}

} // namespace strassen_detail

// Column-major C = A*B. Dimensions are positive multiples of 32 * 2^Depth.
// A, B and C are disjoint.
template <int Depth = 1>
void strassen(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
              float* c, int ldc) {
    static_assert(Depth >= 1 && Depth <= std::numeric_limits<int>::digits - 6,
                  "Depth must be positive and leave room for a 32-wide leaf in int dimensions");
    constexpr int multiple = 32 << Depth;
    if (m <= 0 || n <= 0 || k <= 0 || m % multiple || n % multiple || k % multiple)
        throw std::invalid_argument("M, N and K must be positive multiples of 32 * 2^Depth");

    std::unique_ptr<float[]> workspace;
    if constexpr (Depth > 1) {
        std::size_t elements = 0;
        int mh = m, nh = n, kh = k;
        for (int level = 1; level < Depth; ++level) {
            mh /= 2;
            nh /= 2;
            kh /= 2;
            elements += static_cast<std::size_t>(mh) * kh + static_cast<std::size_t>(kh) * nh
                      + 3 * static_cast<std::size_t>(mh) * nh;
        }
        workspace.reset(new float[elements]);
    }
    strassen_detail::recurse<Depth>(m, n, k, a, lda, b, ldb, c, ldc, workspace.get());
}
