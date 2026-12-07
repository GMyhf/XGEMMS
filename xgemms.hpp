#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

// sgemms (FP32) and dgemms (FP64) compute C = A*B with Strassen.
// Compile xgemms.cpp with C++17, AVX2 and FMA. Optional OpenMP enables CPU teams.
// Column-major SGEMM computes C = alpha*A*B + beta*C with transa = transb = 'N'.
void sgemm(char transa, char transb, int m, int n, int k, float alpha, float* A, int lda, float* B, int ldb,
           float beta, float* C, int ldc);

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

template <typename Block = ProductBlock, typename T>
inline auto in_place_products(const std::array<T*, 4>& c, int ldc) {
    std::array<Block, ProductCount> products{};
    products[M3] = {c[Q11], ldc};
    products[M6] = {c[Q12], ldc};
    products[M7] = {c[Q21], ldc};
    products[M2] = {c[Q22], ldc};
    return products;
}

template <typename Block = ProductBlock, typename T>
inline auto workspace_products(const std::array<T*, 4>& c, int ldc, T* workspace, int rows, int cols) {
    auto products = in_place_products<Block>(c, ldc);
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
             Operand operand, float* dst, int dst_ld);
inline void combine(int rows, int cols, const std::array<const float*, 4>& source, int ld, Operand op, float* dst) {
    combine(rows, cols, source, ld, op, dst, rows);
}

using InputQuadrants = std::array<const float*, 4>;

// Fused SGEMM on quadrant views. One product needs rows divisible by 32,
// cols divisible by 2 and k divisible by 8. The scheduler supplies these sizes.
void sgemm_multi_io(int rows, int cols, int k, const InputQuadrants& a, int lda,
                    const InputQuadrants& b, int ldb, const std::array<float*, 4>& c, int ldc);

inline constexpr int skinny_max_k = 256;
template <typename T>
inline bool use_skinny_product(int m, int n, int k) {
    // Amortize packing A across columns and keep the entire reduction in registers.
    constexpr int short_k = std::is_same_v<T, float> ? 64 : 32;
    return k >= 8 && k <= skinny_max_k && m >= 128 && n >= 96 &&
           (std::min)(m, n) >= 12 * (k - short_k);
}
// Direct products accept positive K and block long reductions into bounded panels.
void skinny_product(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc);
void skinny_product(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc);

// Single FP64 leaf, linked from xgemms.cpp (C++17, AVX2, FMA). Quadrant order
// is 11, 12, 21, 22. Each A is rows x k, B is k x cols and C is rows x cols,
// column-major with element strides. Outputs are disjoint from each other and
// from the inputs. All four outputs are overwritten, including zeros for k=0.
void dgemm_multi_io(int rows, int cols, int k, const std::array<const double*, 4>& a, int lda,
                    const std::array<const double*, 4>& b, int ldb, const std::array<double*, 4>& c, int ldc);

inline void leaf(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    const int mh = m / 2, nh = n / 2, kh = k / 2;
    sgemm_multi_io(mh, nh, kh, quadrants(a, mh, kh, lda), lda, quadrants(b, kh, nh, ldb), ldb,
                   quadrants(c, mh, nh, ldc), ldc);
}

void multiply_product_256(int index, const std::array<const float*, 4>& a, int lda,
                          const std::array<const float*, 4>& b, int ldb, ProductBlock result);
void gemm(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
          float* c, int ldc, bool accumulate);
void store_product(int rows, int cols, const float* product, int ld, float* c, int ldc, bool add);

struct DoubleProductBlock { double* data; int ld; };
inline auto workspace_products(const std::array<double*, 4>& c, int ldc, double* workspace, int rows, int cols) {
    return workspace_products<DoubleProductBlock>(c, ldc, workspace, rows, cols);
}
void combine(int rows, int cols, const std::array<const double*, 4>& source, int ld, Operand operand,
             double* dst, int dst_ld);
inline void combine(int rows, int cols, const std::array<const double*, 4>& source, int ld, Operand op, double* dst) {
    combine(rows, cols, source, ld, op, dst, rows);
}
void merge_products(int rows, int begin_col, int end_col, const std::array<DoubleProductBlock, ProductCount>& products,
                    const std::array<double*, 4>& c, int ldc);
void gemm(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc, bool accumulate);
void store_product(int rows, int cols, const double* product, int ld, double* c, int ldc, bool add);

inline void leaf(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc) {
    const int mh = m / 2, nh = n / 2, kh = k / 2;
    dgemm_multi_io(mh, nh, kh, quadrants(a, mh, kh, lda), lda, quadrants(b, kh, nh, ldb), ldb,
                   quadrants(c, mh, nh, ldc), ldc);
}

template <typename T>
constexpr int sum_stride(int rows) {
    // A 4 KiB column stride repeatedly hits the same L1 sets. Skew by one cache line.
    if constexpr (std::is_same_v<T, double>) {
        // Keep the pitch monotone so the largest panel also bounds the scratch for its tail.
        if (rows >= 512 && rows % 512 < 8) return rows + (8 - rows % 512);
    }
    return rows;
}

template <int Depth, typename T = float>
void recurse(int m, int n, int k, const T* a, int lda, const T* b, int ldb,
             T* c, int ldc, T* workspace) {
    if constexpr (Depth == 1) {
        leaf(m, n, k, a, lda, b, ldb, c, ldc);
    } else {
        const int mh = m / 2, nh = n / 2, kh = k / 2;
        const auto qa = quadrants(a, mh, kh, lda);
        const auto qb = quadrants(b, kh, nh, ldb);
        const auto qc = quadrants(c, mh, nh, ldc);
        T* sum_a = workspace;
        const int sum_lda = sum_stride<T>(mh), sum_ldb = sum_stride<T>(kh);
        T* sum_b = sum_a + static_cast<std::size_t>(sum_lda) * kh;
        T* product_workspace = sum_b + static_cast<std::size_t>(sum_ldb) * nh;
        const auto products = workspace_products(qc, ldc, product_workspace, mh, nh);
        T* child_workspace = product_workspace + 3 * static_cast<std::size_t>(mh) * nh;

        for (std::size_t i = 0; i < schedule.size(); ++i) {
            const auto [left, right] = schedule[i];
            const T* lhs = qa[left.first];
            const T* rhs = qb[right.first];
            int left_stride = lda, right_stride = ldb;
            if (left.operation != Combine::Copy) {
                combine(mh, kh, qa, lda, left, sum_a, sum_lda);
                lhs = sum_a;
                left_stride = sum_lda;
            }
            if (right.operation != Combine::Copy) {
                combine(kh, nh, qb, ldb, right, sum_b, sum_ldb);
                rhs = sum_b;
                right_stride = sum_ldb;
            }
            const auto [product, product_ld] = products[i];
            recurse<Depth - 1>(mh, nh, kh, lhs, left_stride, rhs, right_stride,
                               product, product_ld, child_workspace);
        }
        merge_products(mh, 0, nh, products, qc, ldc);
    }
}

// Untyped callers get enough space for either precision.
template <typename T = double>
inline std::size_t workspace_elements(int m, int n, int k, int depth) {
    std::size_t elements = 0;
    for (int level = 1; level < depth; ++level) {
        m /= 2;
        n /= 2;
        k /= 2;
        elements += static_cast<std::size_t>(sum_stride<T>(m)) * k + static_cast<std::size_t>(sum_stride<T>(k)) * n
                  + 3 * static_cast<std::size_t>(m) * n;
    }
    return elements;
}

struct Block {
    int row, col, inner;
    int m, n, k;
    int depth;
    bool accumulate;
};

struct ShapePlan {
    int m, n, k, depth;
    int panel = 0;
};

template <typename T>
using RecursionKernel = void (*)(int, int, int, const T*, int, const T*, int, T*, int, T*);
using AlignedKernel = RecursionKernel<float>;

template <typename T = float, typename Visit>
void visit_blocks(Block block, const Visit& visit) {
    const auto [row, col, inner, m, n, k, max_depth, accumulate] = block;
    if (m == 0 || n == 0 || k == 0)
        return;

    for (int depth = max_depth; depth > 0; --depth) {
        // FP64 handles arbitrary quadrant sizes. FP32 consumes 32 x 2 x 8 per leaf.
        constexpr bool fp64 = std::is_same_v<T, double>;
        const int multiple = (fp64 ? 1 : 32) << depth;
        const int col_step = fp64 || depth > 3 ? multiple : 2 << depth;
        const int inner_step = fp64 || depth > 3 ? multiple : 8 << depth;
        if constexpr (fp64) {
            if ((std::min)({m, n, k}) / (1 << depth) < 8) continue;
        } else {
            const bool skinny_leaf = depth == 1 && k == 32 && m >= 256 && n >= 128;
            if (!skinny_leaf && (std::min)({m, n, k}) < multiple) continue;
        }
        const int m0 = m - m % multiple, n0 = n - n % col_step, k0 = k - k % inner_step;

        visit(Block{row, col, inner, m0, n0, k0, depth, accumulate});
        // Finish the top-left dot products, then visit disjoint output strips.
        visit_blocks<T>(Block{row, col, inner + k0, m0, n0, k - k0, depth - 1, true}, visit);
        visit_blocks<T>(Block{row, col + n0, inner, m0, n - n0, k, depth - 1, accumulate}, visit);
        visit_blocks<T>(Block{row + m0, col, inner, m - m0, n, k, depth - 1, accumulate}, visit);
        return;
    }

    block.depth = 0;
    visit(block);
}

inline double estimate_block_cost(int m, int n, int k, int depth, double traffic_cost) {
    double work = static_cast<double>(m) * n * k;
    double area = static_cast<double>(m) * k + static_cast<double>(k) * n + static_cast<double>(m) * n;
    double traffic = 0;
    for (int level = 0; level < depth; ++level) {
        traffic += area;
        work *= 7.0 / 8.0;
        area *= 7.0 / 4.0;
    }
    return work + traffic_cost * traffic;
}

inline int round_up(int value, int multiple) {
    const int pad = (multiple - value % multiple) % multiple;
    return value <= (std::numeric_limits<int>::max)() - pad ? value + pad : 0;
}

inline ShapePlan choose_shape_plan(int m, int n, int k, int max_depth) {
    const ShapePlan unpadded{m, n, k, max_depth};
    const int multiple = 32 << max_depth;
    const int shortest = (std::min)({m, n, k});
    if (shortest < 512 || (m % multiple == 0 && n % multiple == 0 && k % multiple == 0))
        return unpadded;

    // Keep recursive operands local on elongated products. Full power-of-two
    // panels need no input copies, and only a split K needs a partial output.
    const int longest = (std::max)({m, n, k});
    if (max_depth >= 3 && shortest <= 2048 && longest / shortest >= 3) {
        const int panel = shortest < 768 ? 1024 : 2048;
        if (longest > panel)
            return {m, n, k, 3, panel};
    }

    // Deep levels incur proportionally more packing, combinations and writeback.
    const double traffic_cost = shortest < 3072 ? 14.0 : 4.0;
    constexpr double max_padding_ratio = 1.09;
    constexpr double copy_cost = 32.0;
    const double volume = static_cast<double>(m) * n * k;
    const double area = static_cast<double>(m) * k + static_cast<double>(k) * n + static_cast<double>(m) * n;
    ShapePlan best = unpadded;
    double best_cost = std::numeric_limits<double>::infinity();

    for (int depth = 1; depth <= max_depth; ++depth) {
        double peeled_cost = 0;
        visit_blocks({0, 0, 0, m, n, k, depth, false}, [&](const Block& block) {
            peeled_cost += estimate_block_cost(block.m, block.n, block.k, block.depth, traffic_cost);
            if (block.accumulate && block.depth > 0)
                peeled_cost += traffic_cost * block.m * block.n;
        });
        if (peeled_cost < best_cost) {
            best = {m, n, k, depth};
            best_cost = peeled_cost;
        }

        const int step = 32 << depth;
        const int mp = round_up(m, step), np = round_up(n, step), kp = round_up(k, step);
        if (mp == 0 || np == 0 || kp == 0 || (mp == m && np == n && kp == k) ||
            static_cast<double>(mp) * np * kp > max_padding_ratio * volume)
            continue;
        const double padded_cost = estimate_block_cost(mp, np, kp, depth, traffic_cost) + copy_cost * area;
        if (padded_cost < best_cost) {
            best = {mp, np, kp, depth};
            best_cost = padded_cost;
        }
    }
    return best;
}

template <typename T>
inline void pack_padded(int rows, int cols, const T* src, int ld, int padded_rows, int padded_cols,
                        T* dst) {
    for (int col = 0; col < cols; ++col) {
        T* out = dst + static_cast<std::size_t>(col) * padded_rows;
        std::copy_n(src + static_cast<std::size_t>(col) * ld, rows, out);
        std::fill(out + rows, out + padded_rows, T(0));
    }
    std::fill(dst + static_cast<std::size_t>(cols) * padded_rows,
              dst + static_cast<std::size_t>(padded_cols) * padded_rows, T(0));
}

inline void multiply_padded(ShapePlan plan, int m, int n, int k, const float* a, int lda,
                            const float* b, int ldb, float* c, int ldc, AlignedKernel kernel) {
    const int mp = plan.m, np = plan.n, kp = plan.k;
    const auto work = workspace_elements<float>(mp, np, kp, plan.depth);
    std::unique_ptr<float[]> ap(new float[static_cast<std::size_t>(mp) * kp]);
    std::unique_ptr<float[]> bp(new float[static_cast<std::size_t>(kp) * np]);
    std::unique_ptr<float[]> cp(new float[static_cast<std::size_t>(mp) * np]);
    std::unique_ptr<float[]> workspace(work ? new float[work] : nullptr);
    pack_padded(m, k, a, lda, mp, kp, ap.get());
    pack_padded(k, n, b, ldb, kp, np, bp.get());
    kernel(mp, np, kp, ap.get(), mp, bp.get(), kp, cp.get(), mp, workspace.get());
    store_product(m, n, cp.get(), mp, c, ldc, false);
}

inline void multiply_panels(ShapePlan plan, const float* a, int lda, const float* b, int ldb,
                            float* c, int ldc, AlignedKernel kernel) {
    const auto [m, n, k, depth, panel] = plan;
    // At the last level product_tile consumes 32 rows, 2 columns and 8 K terms.
    const int row_step = 32 << depth, col_step = 2 << depth, inner_step = 8 << depth;
    // A thin fringe just above an aligned extent is cheaper to finish once
    // than to pad and multiply it in every panel on the other two axes.
    const auto body = [](int extent, int step) {
        const int tail = extent % step;
        return tail <= (std::min)(32, step / 4) ? extent - tail : extent;
    };
    const int m0 = body(m, row_step), n0 = body(n, col_step);
    // Padding K forces copies of both inputs, so peel up to half a K step.
    const int inner_tail = k % inner_step;
    const int k0 = inner_tail <= inner_step / 2 ? k - inner_tail : k;
    const int max_rows = round_up((std::min)(m0, panel), row_step);
    const int max_cols = round_up((std::min)(n0, panel), col_step);
    const int max_inner = round_up((std::min)(k0, panel), inner_step);
    const auto scratch = [](bool needed, int rows, int cols) {
        return std::unique_ptr<float[]>(needed ? new float[static_cast<std::size_t>(rows) * cols] : nullptr);
    };
    auto ap = scratch(m0 % row_step || k0 % inner_step, max_rows, max_inner);
    auto bp = scratch(k0 % inner_step || n0 % col_step, max_inner, max_cols);
    auto cp = scratch(k0 > panel || m0 % row_step || n0 % col_step, max_rows, max_cols);
    std::unique_ptr<float[]> workspace(new float[workspace_elements<float>(max_rows, max_cols, max_inner, depth)]);

    constexpr int min_panel_side = 128;
    for (int col = 0; col < n0;) {
        const int cols = (std::min)(panel, n0 - col), np = round_up(cols, col_step);
        for (int inner = 0; inner < k0;) {
            const int width = (std::min)(panel, k0 - inner), kp = round_up(width, inner_step);
            const float* rhs = b + inner + static_cast<std::size_t>(col) * ldb;
            const bool pack_b = width != kp || cols != np;
            const bool use_strassen = cols >= min_panel_side && width >= min_panel_side;
            if (pack_b && use_strassen)
                pack_padded(width, cols, rhs, ldb, kp, np, bp.get());
            for (int row = 0; row < m0;) {
                const int rows = (std::min)(panel, m0 - row), mp = round_up(rows, row_step);
                const float* lhs = a + row + static_cast<std::size_t>(inner) * lda;
                float* dst = c + row + static_cast<std::size_t>(col) * ldc;
                if (rows < row_step || !use_strassen) {
                    gemm(rows, cols, width, lhs, lda, rhs, ldb, dst, ldc, inner != 0);
                } else {
                    const bool pack_a = rows != mp || width != kp;
                    const bool temp_c = inner != 0 || rows != mp || cols != np;
                    if (pack_a)
                        pack_padded(rows, width, lhs, lda, mp, kp, ap.get());
                    kernel(mp, np, kp, pack_a ? ap.get() : lhs, pack_a ? mp : lda,
                           pack_b ? bp.get() : rhs, pack_b ? kp : ldb,
                           temp_c ? cp.get() : dst, temp_c ? mp : ldc, workspace.get());
                    if (temp_c)
                        store_product(rows, cols, cp.get(), mp, dst, ldc, inner != 0);
                }
                row += rows;
            }
            inner += width;
        }
        col += cols;
    }
    if (k0 < k)
        gemm(m0, n0, k - k0, a + static_cast<std::size_t>(k0) * lda, lda, b + k0, ldb, c, ldc, true);
    if (n0 < n)
        gemm(m0, n - n0, k, a, lda, b + static_cast<std::size_t>(n0) * ldb, ldb,
             c + static_cast<std::size_t>(n0) * ldc, ldc, false);
    if (m0 < m)
        gemm(m - m0, n, k, a + m0, lda, b, ldb, c + m0, ldc, false);
}

template <typename T = float, std::size_t... Index>
constexpr auto aligned_kernels(std::index_sequence<Index...>) {
    return std::array{&recurse<Index + 1, T>...};
}

// Uninitialized scratch for overwrite-only kernels. Keep the old allocation if growth fails.
template <typename T>
class ScratchBuffer {
    std::unique_ptr<T[]> data_;
    std::size_t capacity_ = 0;

public:
    T* get(std::size_t count) {
        if (count && (count > capacity_ || !data_)) {
            data_.reset(new T[count]);
            capacity_ = count;
        }
        return data_.get();
    }
};

template <typename T>
struct BlockScratch {
    ScratchBuffer<T> recursion, product;
};

template <typename T>
struct ParallelScratch {
    ScratchBuffer<T> frontier, padding;
};

struct DoubleScratch {
    ScratchBuffer<double> partial;
    ParallelScratch<double> parallel;
    std::vector<BlockScratch<double>> tiles;

    void reserve_tiles(int workers) {
        if (tiles.size() < std::size_t(workers)) tiles.resize(workers);
    }
};

template <typename T, typename Kernels>
void multiply_blocks(Block full, const T* a, int lda, const T* b, int ldb, T* c, int ldc, const Kernels& kernels,
                     BlockScratch<T>* retained = nullptr) {
    std::size_t workspace_size = 0, product_size = 0;
    visit_blocks<T>(full, [&](const Block& block) {
        workspace_size = (std::max)(workspace_size, workspace_elements<T>(block.m, block.n, block.k, block.depth));
        if (block.depth > 0 && block.accumulate)
            product_size = (std::max)(product_size, static_cast<std::size_t>(block.m) * block.n);
    });
    BlockScratch<T> local;
    auto& scratch = retained ? *retained : local;
    T* workspace = scratch.recursion.get(workspace_size);
    T* product = scratch.product.get(product_size);

    visit_blocks<T>(full, [&](const Block& block) {
        const auto [row, col, inner, rows, cols, width, depth, accumulate] = block;
        const T* lhs = a + row + static_cast<std::size_t>(inner) * lda;
        const T* rhs = b + inner + static_cast<std::size_t>(col) * ldb;
        T* dst = c + row + static_cast<std::size_t>(col) * ldc;
        if (depth == 0) {
            gemm(rows, cols, width, lhs, lda, rhs, ldb, dst, ldc, accumulate);
            return;
        }

        // Strassen uses its output quadrants as scratch, so preserve C for K updates.
        T* output = accumulate ? product : dst;
        const int output_stride = accumulate ? rows : ldc;
        kernels[depth - 1](rows, cols, width, lhs, lda, rhs, ldb, output, output_stride, workspace);
        if (accumulate)
            store_product(rows, cols, output, rows, dst, ldc, true);
    });
}

template <int Depth>
void multiply_unaligned(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
                        float* c, int ldc, int max_depth = Depth) {
    constexpr auto kernels = aligned_kernels(std::make_index_sequence<Depth>{});
    const auto plan = choose_shape_plan(m, n, k, max_depth);
    int depth_limit = plan.depth;
    if (plan.panel || plan.m != m || plan.n != n || plan.k != k) {
        try {
            if (plan.panel)
                multiply_panels(plan, a, lda, b, ldb, c, ldc, kernels[plan.depth - 1]);
            else
                multiply_padded(plan, m, n, k, a, lda, b, ldb, c, ldc, kernels[plan.depth - 1]);
            return;
        } catch (const std::bad_alloc&) {
            // Both paths allocate their scratch before writing C.
            depth_limit = max_depth;
        }
    }
    multiply_blocks(Block{0, 0, 0, m, n, k, depth_limit, false}, a, lda, b, ldb, c, ldc, kernels);
}

// Serial calls directly instantiate their requested depth. Worker tiles use
// the same recursion kernels with a depth selected for their local shape.
template <int Depth, bool FixedDepth = true>
void multiply_tile(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
                   float* c, int ldc, int depth = Depth) {
    if constexpr (FixedDepth) depth = Depth;
    const int multiple = 32 << depth;
    if (m % multiple || n % multiple || k % multiple) {
        multiply_unaligned<Depth>(m, n, k, a, lda, b, ldb, c, ldc, depth);
        return;
    }
    std::unique_ptr<float[]> workspace;
    if (depth > 1)
        workspace.reset(new float[workspace_elements<float>(m, n, k, depth)]);
    if constexpr (FixedDepth) {
        recurse<Depth>(m, n, k, a, lda, b, ldb, c, ldc, workspace.get());
    } else {
        constexpr auto kernels = aligned_kernels(std::make_index_sequence<Depth>{});
        kernels[depth - 1](m, n, k, a, lda, b, ldb, c, ldc, workspace.get());
    }
}

// Keep OpenMP in the backend so callers can compile this header without OpenMP.
template <typename T>
bool multiply_fused_level(int m, int n, int k, const T* a, int lda, const T* b, int ldb,
                          T* c, int ldc, int workers);
bool multiply_task_graph(int depth, int n, const float* a, int lda, const float* b, int ldb,
                         float* c, int ldc, int workers);
template <typename T>
bool multiply_parallel_strassen(int m, int n, int k, int depth, const T* a, int lda, const T* b, int ldb,
                                T* c, int ldc, int workers, ParallelScratch<T>* retained = nullptr);
template <typename T>
constexpr bool fits_packed_tile(int depth, int m, int n, int k) {
    constexpr bool fp32 = std::is_same_v<T, float>;
    return m >= ((fp32 ? 32 : 8) << depth) && n >= ((fp32 ? 2 : 1) << depth) &&
           k >= ((fp32 ? 8 : 1) << depth);
}

template <typename T>
bool multiply_packed_tiles(int depth, int m, int n, int k, const T* a, int lda,
                           const T* b, int ldb, T* c, int ldc, int workers, RecursionKernel<T> kernel);
int workers_for(double work);
int current_worker();
inline constexpr int min_parallel_work = 2 << 20;
void run_jobs(int jobs, int workers, void (*job)(int, void*), void* context);

template <typename Job>
inline void for_jobs(int jobs, int workers, Job job) {
    run_jobs(jobs, workers, [](int i, void* state) { (*static_cast<Job*>(state))(i); }, &job);
}

template <typename T>
inline void skinny_tiles(int m, int n, int k, const T* a, int lda, const T* b, int ldb,
                         T* c, int ldc, int workers) {
    if (workers <= 1) {
        skinny_product(m, n, k, a, lda, b, ldb, c, ldc);
        return;
    }
    const int jobs = (std::min)(workers, n);
    for_jobs(jobs, jobs, [&](int i) {
        const int col = static_cast<int>(static_cast<long long>(n) * i / jobs);
        const int end = static_cast<int>(static_cast<long long>(n) * (i + 1) / jobs);
        skinny_product(m, end - col, k, a, lda, b + std::size_t(col) * ldb, ldb,
                       c + std::size_t(col) * ldc, ldc);
    });
}

// Leave aligned interiors intact when distributing an odd extent among workers.
inline int tile_boundary(int part, int parts, int extent) {
    if (part == parts) return extent;
    const int tile = extent / parts;
    const int grain = tile >= 1024 ? 256 : tile >= 128 ? 32 : 1;
    const auto target = static_cast<long long>(extent) * part / parts;
    return static_cast<int>((target + grain / 2) / grain * grain);
}

template <typename T, typename Kernel>
inline bool multiply_parallel(int m, int n, int k, const T* a, int lda, const T* b, int ldb,
                              T* c, int ldc, int depth, int workers, Kernel kernel, ScratchBuffer<T>* retained_partial = nullptr) {
    // Splitting K buys compact subproblems on large cubes. At most one extra
    // output matrix is needed. Skinny K is shared by all independent C tiles.
    const bool long_k = k >= 1024 && k / 2 >= (std::max)(m, n);
    const bool large_k = k >= 4096 && workers >= 8;
    const bool split_k = (long_k || large_k) && workers % 2 == 0 && (std::min)(m, n) >= 256 &&
                         static_cast<double>(k) * k * workers >= 8.0 * m * n;
    const int kp = split_k ? 2 : 1;
    const int tiles = workers / kp;
    int rp = 1, cp = 1;
    double best = (std::numeric_limits<double>::max)();
    for (int r = 1; r <= tiles && r <= m; ++r) {
        const int cols = (std::min)(n, tiles / r);
        const double height = static_cast<double>(m) / r, width = static_cast<double>(n) / cols;
        // Minimize the slowest tile's compute and operand packing costs.
        const double cost = height * width + 32 * (height + width);
        if (cost < best) {
            best = cost;
            rp = r;
            cp = cols;
        }
    }
    if (rp * cp * kp < 2) return false;
    const int shortest = (std::min)({m / rp, n / cp, k / kp});
    int local_depth = 1;
    // Add a level only when the resulting leaf products retain at least 192 elements per side.
    while (local_depth < depth && shortest / (1 << local_depth) >= 384)
        ++local_depth;

    struct Tile {
        int row, col, rows, cols;
        // Partial products are compact inside each column stripe.
        std::size_t partial_offset(int m) const {
            return static_cast<std::size_t>(col) * m + static_cast<std::size_t>(row) * cols;
        }
    };
    const auto output_tile = [&](int job) {
        const int ri = job % rp, ci = (job / rp) % cp;
        const int row = tile_boundary(ri, rp, m), col = tile_boundary(ci, cp, n);
        return Tile{row, col, tile_boundary(ri + 1, rp, m) - row, tile_boundary(ci + 1, cp, n) - col};
    };
    ScratchBuffer<T> local_partial;
    T* partial = kp == 2 ? (retained_partial ? *retained_partial : local_partial).get(std::size_t(m) * n) : nullptr;
    for_jobs(rp * cp * kp, workers, [&](int job) {
        const auto tile = output_tile(job);
        const auto [row, col, rows, cols] = tile;
        const int pi = job / (rp * cp);
        const int inner = tile_boundary(pi, kp, k);
        const int width = tile_boundary(pi + 1, kp, k) - inner;
        const int ld = pi ? rows : ldc;
        T* dst = pi ? partial + tile.partial_offset(m) : c + row + static_cast<std::size_t>(col) * ldc;
        kernel(rows, cols, width, a + row + static_cast<std::size_t>(inner) * lda, lda,
               b + inner + static_cast<std::size_t>(col) * ldb, ldb, dst, ld, local_depth);
    });
    if (partial) {
        for_jobs(rp * cp * 2, workers, [&](int i) {
            const auto tile = output_tile(i);
            const auto [row, col, rows, cols] = tile;
            const int half = i / (rp * cp);
            const int first = half ? cols / 2 : 0, last = half ? cols : cols / 2;
            const T* src = partial + tile.partial_offset(m) + static_cast<std::size_t>(first) * rows;
            store_product(rows, last - first, src, rows,
                          c + row + static_cast<std::size_t>(col + first) * ldc, ldc, true);
        });
    }
    return true;
}

} // namespace strassen_detail

enum class xgemms_schedule { automatic, task_graph, packed_tiles, classical };

// Column-major C = A*B. A, B and C are disjoint.
// The default selects a kernel and parallel depth from the shape and team size.
// A positive Depth caps recursion. Serial aligned shapes use every requested level.
// packed_tiles packs each input panel once and runs Depth levels per panel product (1..6).
// Workers claim disjoint output tiles; the final wave uses narrower column strips.
// Shapes too small for one recursive tile use the standard capped path.
// task_graph at depth 1 uses a rectangular fused level for either precision; FP32 depths 2..6 use a square core.
// classical at depth 0 explicitly selects GEMM without recursion.
template <int Depth = 0, xgemms_schedule Schedule = xgemms_schedule::automatic>
void sgemms(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc);

namespace strassen_detail {
template <int Depth, xgemms_schedule Schedule>
void sgemms_impl(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc,
                 ParallelScratch<float>* scratch) {
    static_assert(Depth >= 0 && Depth <= std::numeric_limits<int>::digits - 6, "Unsupported Strassen depth");
    static_assert(Schedule != xgemms_schedule::task_graph || (Depth >= 1 && Depth <= 6),
                  "The parallel task graph supports depths 1 through 6");
    static_assert(Schedule != xgemms_schedule::classical || Depth == 0, "Classical GEMM requires depth 0");
    static_assert(Schedule != xgemms_schedule::packed_tiles || (Depth >= 1 && Depth <= 6),
                  "Packed tiles support explicit depths 1 through 6");
    constexpr int limit = Depth ? Depth : 1;
    if (m < 0 || n < 0 || k < 0)
        throw std::invalid_argument("M, N and K must be nonnegative");
    if (m == 0 || n == 0)
        return;
    if (ldc < m || (k != 0 && (lda < m || ldb < k)))
        throw std::invalid_argument("Leading dimensions are too small");
    if (k == 0) {
        strassen_detail::gemm(m, n, k, a, lda, b, ldb, c, ldc, false);
        return;
    }

    const double work = static_cast<double>(m) * n * k;
    const int workers = work < strassen_detail::min_parallel_work ? 1 : strassen_detail::workers_for(work);
    if constexpr (Schedule == xgemms_schedule::classical) {
        strassen_detail::skinny_tiles(m, n, k, a, lda, b, ldb, c, ldc, workers);
        return;
    }
    if constexpr (Schedule == xgemms_schedule::task_graph && Depth == 1) {
        if (strassen_detail::multiply_fused_level(m, n, k, a, lda, b, ldb, c, ldc, workers)) return;
    }
    if constexpr (Schedule == xgemms_schedule::packed_tiles) {
        try {
            if (strassen_detail::multiply_packed_tiles(Depth, m, n, k, a, lda, b, ldb, c, ldc, workers,
                                                       strassen_detail::recurse<Depth, float>)) return;
        } catch (const std::bad_alloc&) {
            // All allocation precedes packing and output writes.
        }
    }
    if constexpr (Schedule == xgemms_schedule::automatic && (Depth == 0 || Depth == 5 || Depth == 6)) {
        if (workers > 1 && multiply_parallel_strassen(m, n, k, Depth, a, lda, b, ldb, c, ldc, workers, scratch))
            return;
    }
    if constexpr (!Depth) {
        if (strassen_detail::use_skinny_product<float>(m, n, k)) {
            strassen_detail::skinny_tiles(m, n, k, a, lda, b, ldb, c, ldc, workers);
            return;
        }
        const int side = (std::min)({m, n, k});
        const bool near_square = (std::max)({m, n, k}) - side <= side / 16;
        if (workers == 1 && near_square && side >= 1536) {
            // A single worker can recurse further without competing for shared bandwidth.
            if (side >= 6144) return sgemms<5>(m, n, k, a, lda, b, ldb, c, ldc);
            if (side >= 3072) return sgemms<4>(m, n, k, a, lda, b, ldb, c, ldc);
            return sgemms<3>(m, n, k, a, lda, b, ldb, c, ldc);
        }
        if (workers > 1 && near_square && side >= 4096) {
            // Larger teams benefit from independently claimable output tiles.
            // Keep the last global product near 1024 to limit intermediate traffic.
            if (workers >= 16 && side >= 12288)
                return sgemms<4, xgemms_schedule::task_graph>(m, n, k, a, lda, b, ldb, c, ldc);
            if (workers >= 16 && side >= 6144)
                return sgemms<3, xgemms_schedule::task_graph>(m, n, k, a, lda, b, ldb, c, ldc);
            if (workers >= 16)
                return sgemms<2, xgemms_schedule::task_graph>(m, n, k, a, lda, b, ldb, c, ldc);
            return sgemms<5>(m, n, k, a, lda, b, ldb, c, ldc);
        }
    }
    if (workers > 1) {
        if constexpr (Schedule == xgemms_schedule::task_graph && Depth >= 2) {
            constexpr int alignment = 32 << Depth;
            const int core = (std::min)({m, n, k}) / alignment * alignment;
            if (core && strassen_detail::multiply_task_graph(Depth, core, a, lda, b, ldb, c, ldc, workers)) {
                if (k > core) {
                    const int jobs = (std::min)(workers, core);
                    strassen_detail::for_jobs(jobs, jobs, [&](int i) {
                        const int first = static_cast<int>(static_cast<long long>(core) * i / jobs);
                        const int end = static_cast<int>(static_cast<long long>(core) * (i + 1) / jobs);
                        strassen_detail::gemm(core, end - first, k - core, a + std::size_t(core) * lda, lda,
                            b + std::size_t(first) * ldb + core, ldb, c + std::size_t(first) * ldc, ldc, true);
                    });
                }
                if (n > core)
                    sgemms<Depth>(core, n - core, k, a, lda, b + std::size_t(core) * ldb, ldb,
                                  c + std::size_t(core) * ldc, ldc);
                if (m > core) sgemms<Depth>(m - core, n, k, a + core, lda, b, ldb, c + core, ldc);
                return;
            }
        }
        try {
            if (strassen_detail::multiply_parallel(m, n, k, a, lda, b, ldb, c, ldc, limit, workers,
                                                   strassen_detail::multiply_tile<limit, false>))
                return;
        } catch (const std::bad_alloc&) {
            // All workers have joined. Serial C=A*B overwrites any completed tiles.
        }
    }
    strassen_detail::multiply_tile<limit>(m, n, k, a, lda, b, ldb, c, ldc);
}
} // namespace strassen_detail

template <int Depth, xgemms_schedule Schedule>
void sgemms(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    strassen_detail::sgemms_impl<Depth, Schedule>(m, n, k, a, lda, b, ldb, c, ldc, nullptr);
}

// Reuse parallel scratch across repeated FP32 calls. Use one workspace per concurrent call stream.
// The buffers grow on demand and are released on destruction.
class sgemms_workspace {
    strassen_detail::ParallelScratch<float> scratch_;

public:
    template <int Depth = 0>
    void multiply(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
        strassen_detail::sgemms_impl<Depth, xgemms_schedule::automatic>(m, n, k, a, lda, b, ldb, c, ldc, &scratch_);
    }

    template <int Depth = 0>
    void multiply_row_major(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
        multiply<Depth>(n, m, k, b, ldb, a, lda, c, ldc);
    }
};

// Row-major C = A*B with disjoint matrices. Row strides are in float elements.
// For compact matrices, lda = k, ldb = n and ldc = n.
template <int Depth = 0, xgemms_schedule Schedule = xgemms_schedule::automatic>
inline void sgemms_row_major(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
                             float* c, int ldc) {
    // The same buffers represent C^T = B^T * A^T in column-major order.
    sgemms<Depth, Schedule>(n, m, k, b, ldb, a, lda, c, ldc);
}

namespace strassen_detail {
template <int Depth, xgemms_schedule Schedule>
void dgemms_impl(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc,
                 DoubleScratch* scratch) {
    static_assert(Depth >= 0 && Depth <= 25, "Unsupported Strassen depth");
    static_assert(Schedule != xgemms_schedule::task_graph || Depth == 1, "FP64 supports a single fused graph level");
    static_assert(Schedule != xgemms_schedule::classical || Depth == 0, "Classical GEMM requires depth 0");
    static_assert(Schedule != xgemms_schedule::packed_tiles || (Depth >= 1 && Depth <= 6),
                  "Packed tiles support explicit depths 1 through 6");
    if (m < 0 || n < 0 || k < 0) throw std::invalid_argument("M, N and K must be nonnegative");
    if (m == 0 || n == 0) return;
    if (ldc < m || (k != 0 && (lda < m || ldb < k))) throw std::invalid_argument("Leading dimensions are too small");
    if (k == 0) {
        for (int j = 0; j < n; ++j) std::fill_n(c + std::size_t(j) * ldc, m, 0.0);
        return;
    }
    const double work = static_cast<double>(m) * n * k;
    const int workers = work < min_parallel_work ? 1 : workers_for(work);
    if constexpr (Schedule == xgemms_schedule::classical) {
        skinny_tiles(m, n, k, a, lda, b, ldb, c, ldc, workers);
        return;
    }
    if constexpr (Schedule == xgemms_schedule::task_graph && Depth == 1) {
        if (multiply_fused_level(m, n, k, a, lda, b, ldb, c, ldc, workers)) return;
    }
    if constexpr (Schedule == xgemms_schedule::packed_tiles) {
        try {
            if (multiply_packed_tiles(Depth, m, n, k, a, lda, b, ldb, c, ldc, workers,
                                      recurse<Depth, double>)) return;
        } catch (const std::bad_alloc&) {
            // All allocation precedes packing and output writes.
        }
    }
    if constexpr (Schedule == xgemms_schedule::automatic && (Depth == 0 || Depth == 5 || Depth == 6)) {
        if (workers > 1 && multiply_parallel_strassen(m, n, k, Depth, a, lda, b, ldb, c, ldc, workers,
                                                       scratch ? &scratch->parallel : nullptr)) return;
    }
    constexpr int limit = Depth ? Depth : 8;
    constexpr auto kernels = aligned_kernels<double>(std::make_index_sequence<limit>{});
    int depth = limit;
    if constexpr (!Depth) {
        if (use_skinny_product<double>(m, n, k)) {
            skinny_tiles(m, n, k, a, lda, b, ldb, c, ldc, workers);
            return;
        }
        depth = 1;
        const int shortest = (std::min)({m, n, k});
        if (shortest >= 768)
            while (depth < limit && shortest / (1 << depth) >= 256) ++depth;
    }
    if (workers > 1) {
        const auto tile = [&](int rows, int cols, int width, const double* lhs, int la, const double* rhs,
                              int lb, double* dst, int lc, int levels) {
            multiply_blocks(Block{0, 0, 0, rows, cols, width, levels, false}, lhs, la, rhs, lb, dst, lc,
                            kernels, scratch ? &scratch->tiles[current_worker()] : nullptr);
        };
        try {
            if (scratch) scratch->reserve_tiles(workers);
            if (multiply_parallel(m, n, k, a, lda, b, ldb, c, ldc, depth, workers, tile,
                                  scratch ? &scratch->partial : nullptr)) return;
        } catch (const std::bad_alloc&) {
            // Joined tiles can be safely overwritten by the serial calculation.
            if (scratch) *scratch = DoubleScratch{};
        }
    }
    if (scratch) scratch->reserve_tiles(1);
    multiply_blocks(Block{0, 0, 0, m, n, k, depth, false}, a, lda, b, ldb, c, ldc,
                    kernels, scratch ? &scratch->tiles[0] : nullptr);
}

} // namespace strassen_detail

// Column-major FP64 C = A*B. Depth caps recursion; the default chooses from the shape.
template <int Depth = 0, xgemms_schedule Schedule = xgemms_schedule::automatic>
void dgemms(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc) {
    strassen_detail::dgemms_impl<Depth, Schedule>(m, n, k, a, lda, b, ldb, c, ldc, nullptr);
}

// For repeated FP64 calls with a tuned depth. One workspace per concurrent call stream.
// It grows on demand and releases its buffers on destruction. Matrix contents are never cached.
class dgemms_workspace {
    strassen_detail::DoubleScratch scratch_;

public:
    template <int Depth = 0>
    void multiply(int m, int n, int k, const double* a, int lda, const double* b, int ldb, double* c, int ldc) {
        strassen_detail::dgemms_impl<Depth, xgemms_schedule::automatic>(m, n, k, a, lda, b, ldb, c, ldc, &scratch_);
    }

    template <int Depth = 0>
    void multiply_row_major(int m, int n, int k, const double* a, int lda, const double* b, int ldb,
                            double* c, int ldc) {
        multiply<Depth>(n, m, k, b, ldb, a, lda, c, ldc);
    }
};

template <int Depth = 0, xgemms_schedule Schedule = xgemms_schedule::automatic>
inline void dgemms_row_major(int m, int n, int k, const double* a, int lda, const double* b, int ldb,
                             double* c, int ldc) {
    dgemms<Depth, Schedule>(n, m, k, b, ldb, a, lda, c, ldc);
}
