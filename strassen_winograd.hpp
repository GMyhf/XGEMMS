#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>

namespace winograd_detail {

void leaf(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc);
void combine(int rows, int cols, const float* const* inputs, int count, int ld,
             const float* scales, float* dst);
void writeback(int m, int n, const float* product, float* const* outputs, int count, int ldc, float beta);

// One Winograd level, using the P labels from arXiv:0707.2347, section 2.
template <typename Multiply>
void schedule(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
              float* c, int ldc, const Multiply& multiply) {
    const int mh = m / 2, nh = n / 2, kh = k / 2;
    const float* a11 = a;
    const float* a12 = a + static_cast<std::size_t>(kh) * lda;
    const float* a21 = a + mh;
    const float* a22 = a12 + mh;
    const float* b11 = b;
    const float* b12 = b + static_cast<std::size_t>(nh) * ldb;
    const float* b21 = b + kh;
    const float* b22 = b12 + kh;
    float* c11 = c;
    float* c12 = c + static_cast<std::size_t>(nh) * ldc;
    float* c21 = c + mh;
    float* c22 = c12 + mh;

    multiply(std::array{a11}, std::array{b11}, std::array{c11, c12, c21, c22},
             std::array{1.0f, 1.0f}, 0.0f); // P1
    multiply(std::array{a12}, std::array{b21}, std::array{c11},
             std::array{1.0f, 1.0f}, 1.0f); // P2
    multiply(std::array{a21, a22, a11}, std::array{b22, b12, b11}, std::array{c12, c21, c22},
             std::array{1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f}, 1.0f); // P6
    multiply(std::array{a11, a21}, std::array{b22, b12}, std::array{c21, c22},
             std::array{1.0f, -1.0f, 1.0f, -1.0f}, 1.0f); // P7
    multiply(std::array{a21, a22}, std::array{b12, b11}, std::array{c12, c22},
             std::array{1.0f, 1.0f, 1.0f, -1.0f}, 1.0f); // P5
    multiply(std::array{a12, a21, a22, a11}, std::array{b22}, std::array{c12},
             std::array{1.0f, -1.0f, -1.0f, 1.0f, 1.0f}, 1.0f); // P3
    multiply(std::array{a22}, std::array{b21, b22, b12, b11}, std::array{c21},
             std::array{1.0f, 1.0f, -1.0f, 1.0f, -1.0f}, 1.0f); // -P4
}

template <int Depth>
void recurse(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
             float* c, int ldc, float* workspace) {
    if constexpr (Depth == 1) {
        leaf(m, n, k, a, lda, b, ldb, c, ldc);
    } else {
        const int mh = m / 2, nh = n / 2, kh = k / 2;
        float* sum_a = workspace;
        float* sum_b = sum_a + static_cast<std::size_t>(mh) * kh;
        float* product = sum_b + static_cast<std::size_t>(kh) * nh;
        float* child_workspace = product + static_cast<std::size_t>(mh) * nh;

        schedule(m, n, k, a, lda, b, ldb, c, ldc, [&](const auto& ap, const auto& bp,
                                                     const auto& outputs, const auto& scales, float beta) {
            const float* lhs = ap.front();
            const float* rhs = bp.front();
            int left_stride = lda, right_stride = ldb;
            if (ap.size() > 1) {
                combine(mh, kh, ap.data(), static_cast<int>(ap.size()), lda, scales.data(), sum_a);
                lhs = sum_a;
                left_stride = mh;
            }
            if (bp.size() > 1) {
                combine(kh, nh, bp.data(), static_cast<int>(bp.size()), ldb, scales.data() + ap.size(), sum_b);
                rhs = sum_b;
                right_stride = kh;
            }
            recurse<Depth - 1>(mh, nh, kh, lhs, left_stride, rhs, right_stride, product, mh, child_workspace);
            writeback(mh, nh, product, outputs.data(), static_cast<int>(outputs.size()), ldc, beta);
        });
    }
}

} // namespace winograd_detail

// Column-major C = A*B. Dimensions are positive multiples of 32 * 2^Depth.
// A, B and C are disjoint.
template <int Depth = 1>
void strassen_winograd(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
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
                      + static_cast<std::size_t>(mh) * nh;
        }
        workspace.reset(new float[elements]);
    }
    winograd_detail::recurse<Depth>(m, n, k, a, lda, b, ldb, c, ldc, workspace.get());
}
