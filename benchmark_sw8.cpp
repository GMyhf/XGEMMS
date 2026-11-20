#include "benchmark_support.hpp"
#include "strassen.hpp"

#include <omp.h>
#include <condition_variable>
#include <exception>
#include <mutex>

using Sgemm = void (*)(int, int, int, int, int, int, float, const float*, int,
                       const float*, int, float, float*, int);

enum class ParallelMode { Library, Leaf, Outer, Dag, FusedDag, FlatCompare };

static const char* mode_name(ParallelMode mode) {
    switch (mode) {
    case ParallelMode::Library: return "strassen";
    case ParallelMode::Leaf: return "strassen_leaf";
    case ParallelMode::Outer: return "strassen_outer";
    case ParallelMode::Dag: return "strassen_dag";
    case ParallelMode::FusedDag: return "strassen_fused_dag";
    case ParallelMode::FlatCompare: return "flat-compare";
    }
    return "unknown";
}

template <int Depth>
static void run_strassen(int size, const float* a, const float* b, float* c) {
    strassen<Depth>(size, size, size, a, size, b, size, c, size);
}

template <int Depth>
static void run_strassen_outer(int size, const float* a, const float* b, float* c) {
    constexpr int minimum = 32 << Depth;
    const int row_parts = size / 2 >= minimum ? 2 : 1;
    const int column_parts = size / 4 >= minimum ? 4 : (size / 2 >= minimum ? 2 : 1);
    const int rows = size / row_parts, columns = size / column_parts;
#pragma omp parallel for collapse(2) schedule(static)
    for (int row_tile = 0; row_tile < row_parts; ++row_tile) {
        for (int column_tile = 0; column_tile < column_parts; ++column_tile) {
            const int row = row_tile * rows, column = column_tile * columns;
            strassen<Depth>(rows, columns, size, a + row, size,
                                      b + static_cast<size_t>(column) * size, size,
                                      c + static_cast<size_t>(column) * size + row, size);
        }
    }
}

struct ProductSet {
    std::array<float*, 4> output;
    strassen_detail::ProductBlocks blocks;
    std::array<std::unique_ptr<float[]>, strassen_detail::ProductCount> storage;
    int ldc;

    void initialize(int half, float* c, int ld, bool in_place) {
        output = strassen_detail::quadrants(c, half, half, ld);
        ldc = ld;
        if (in_place)
            blocks = strassen_detail::in_place_products(output, ld);
    }

    void allocate(int index, int size) {
        auto& block = blocks[index];
        if (!block.data) {
            storage[index].reset(new float[static_cast<size_t>(size) * size]);
            block = {storage[index].get(), size};
        }
    }

    void merge(int half, int begin, int end) const {
        strassen_detail::merge_products(half, begin, end, blocks, output, ldc);
    }
};

struct ProductInputs {
    std::unique_ptr<float[]> sum_a, sum_b;
    const float* a;
    const float* b;
    int lda, ldb;
};

using InputQuadrants = std::array<const float*, 4>;

static ProductInputs prepare_product(int index, int size, const InputQuadrants& qa, int lda,
                                     const InputQuadrants& qb, int ldb) {
    using namespace strassen_detail;
    const auto [left, right] = schedule[index];
    ProductInputs inputs{nullptr, nullptr, qa[left.first], qb[right.first], lda, ldb};
    const size_t elements = static_cast<size_t>(size) * size;
    if (left.operation != Combine::Copy) {
        inputs.sum_a.reset(new float[elements]);
        combine(size, size, qa, lda, left, inputs.sum_a.get());
        inputs.a = inputs.sum_a.get();
        inputs.lda = size;
    }
    if (right.operation != Combine::Copy) {
        inputs.sum_b.reset(new float[elements]);
        combine(size, size, qb, ldb, right, inputs.sum_b.get());
        inputs.b = inputs.sum_b.get();
        inputs.ldb = size;
    }
    return inputs;
}

template <int Depth, bool Fused>
static void run_strassen_dag_node(int size, const float* a, int lda,
                                  const float* b, int ldb, float* c, int ldc, int task_levels,
                                  bool root) {
    if constexpr (Depth == 1) {
        strassen<1>(size, size, size, a, lda, b, ldb, c, ldc);
    } else {
        if (task_levels == 0) {
            strassen<Depth>(size, size, size, a, lda, b, ldb, c, ldc);
            return;
        }
        const int half = size / 2;
        const auto qa = strassen_detail::quadrants(a, half, half, lda);
        const auto qb = strassen_detail::quadrants(b, half, half, ldb);
        ProductSet products{};
        products.initialize(half, c, ldc, Fused);
#pragma omp taskgroup
        {
            for (int index = 0; index < strassen_detail::ProductCount; ++index) {
#pragma omp task firstprivate(index) shared(products)
                {
                    auto inputs = prepare_product(index, half, qa, lda, qb, ldb);
                    products.allocate(index, half);
                    const auto [product, product_ld] = products.blocks[index];
                    run_strassen_dag_node<Depth - 1, Fused>(half, inputs.a, inputs.lda, inputs.b,
                                                            inputs.ldb, product, product_ld, task_levels - 1, false);
                }
            }
        }
        if constexpr (Fused) {
            if (root) {
                const int grain = std::max(1, half / (2 * omp_get_num_threads()));
#pragma omp taskloop grainsize(1) shared(products)
                for (int col = 0; col < half; col += grain)
                    products.merge(half, col, std::min(col + grain, half));
                return;
            }
        }
        products.merge(half, 0, half);
    }
}

template <int Depth, bool Fused = false>
static void run_strassen_dag(int size, const float* a, const float* b, float* c) {
    if constexpr (Depth == 1 && Fused) {
        // No recursive products can become tasks at this depth.
        run_strassen_outer<1>(size, a, b, c);
        return;
    }
    // A second task level materializes 49 products. Keep the largest case bounded.
    const int task_levels = size >= 16384 ? 1 : 2;
#pragma omp parallel num_threads(8)
#pragma omp single
    run_strassen_dag_node<Depth, Fused>(size, a, size, b, size, c, size, task_levels, true);
}

template <int Size, int Tile>
struct FlatPlan {
    struct Node {
        int size;
        int parent;
        int slot;
        int first_child;
    };

    static constexpr int leaf_count = [] {
        int count = 1;
        for (int size = Size; size > Tile; size /= 2)
            count *= strassen_detail::ProductCount;
        return count;
    }();
    static constexpr int internal_count = (leaf_count - 1) / (strassen_detail::ProductCount - 1);
    static constexpr auto nodes = [] {
        std::array<Node, internal_count + leaf_count> result{};
        result[0] = {Size, -1, 0, 1};
        for (int id = 1; id < static_cast<int>(result.size()); ++id) {
            constexpr int children = strassen_detail::ProductCount;
            const int parent = (id - 1) / children;
            result[id] = {result[parent].size / 2, parent, (id - 1) % children,
                          id < internal_count ? id * children + 1 : 0};
        }
        return result;
    }();
};

struct FlatNodeState {
    ProductSet products{};
    ProductInputs inputs{};
    int pending_children = strassen_detail::ProductCount;
};

// A shared LIFO favors finishing a subtree before opening more temporary matrices.
// The queue mutex also publishes operand pointers and completed products to consumers.
template <int Size, int Tile, int LeafDepth>
static void run_flat(const float* a, const float* b, float* c) {
    using Plan = FlatPlan<Size, Tile>;
    static_assert(Size > Tile && (Tile >> LeafDepth) == 256);
    constexpr int root_merge_parts = 16;
    struct ReadyTask {
        int id;
        int merge_part; // -1 starts a node
    };
    std::vector<FlatNodeState> state(Plan::internal_count);
    std::vector<ReadyTask> ready;
    ready.reserve(Plan::nodes.size() + root_merge_parts);
    std::mutex mutex;
    std::condition_variable work_available;
    int pending_root_merges = root_merge_parts;
    bool done = false;
    std::exception_ptr failure;

    state[0].inputs = {nullptr, nullptr, a, b, Size, Size};
    state[0].products.initialize(Size / 2, c, Size, true);
    for (int i = strassen_detail::ProductCount - 1; i >= 0; --i)
        ready.push_back({Plan::nodes[0].first_child + i, -1});

#pragma omp parallel num_threads(8)
    {
        // Reuse leaf products after merge without touching the shared queue lock.
        std::array<std::unique_ptr<float[]>, 8> leaf_buffers;
        size_t leaf_buffer_count = 0;
        for (;;) {
            ReadyTask task;
            {
                std::unique_lock lock(mutex);
                work_available.wait(lock, [&] { return done || !ready.empty(); });
                if (done)
                    break;
                task = ready.back();
                ready.pop_back();
            }

            const auto& node = Plan::nodes[task.id];
            try {
                if (task.merge_part >= 0) {
                    auto& current = state[task.id];
                    const int half = node.size / 2;
                    if (task.id == 0) {
                        const int cols = half / root_merge_parts;
                        const int begin = task.merge_part * cols;
                        current.products.merge(half, begin, begin + cols);
                        std::lock_guard lock(mutex);
                        if (--pending_root_merges == 0) {
                            done = true;
                            work_available.notify_all();
                        }
                        continue;
                    }
                    current.products.merge(half, 0, half);
                    for (auto& storage : current.products.storage) {
                        if constexpr (LeafDepth == 0) {
                            if (half == Tile && storage && leaf_buffer_count < leaf_buffers.size()) {
                                leaf_buffers[leaf_buffer_count++] = std::move(storage);
                                continue;
                            }
                        }
                        storage.reset();
                    }
                    current.inputs.sum_a.reset();
                    current.inputs.sum_b.reset();
                } else {
                    auto& parent = state[node.parent];
                    auto& products = parent.products;
                    auto& block = products.blocks[node.slot];
                    const auto& operands = parent.inputs;
                    const auto qa = strassen_detail::quadrants(operands.a, node.size, node.size, operands.lda);
                    const auto qb = strassen_detail::quadrants(operands.b, node.size, node.size, operands.ldb);
                    if (node.first_child != 0) {
                        auto inputs = prepare_product(node.slot, node.size, qa, operands.lda, qb, operands.ldb);
                        products.allocate(node.slot, node.size);
                        auto& current = state[task.id];
                        current.products.initialize(node.size / 2, block.data, block.ld, true);
                        current.inputs = std::move(inputs);
                        {
                            std::lock_guard lock(mutex);
                            for (int i = strassen_detail::ProductCount - 1; i >= 0; --i)
                                ready.push_back({node.first_child + i, -1});
                        }
                        work_available.notify_all();
                        continue;
                    }
                    if constexpr (LeafDepth == 0) {
                        if (!block.data && leaf_buffer_count != 0) {
                            auto& storage = products.storage[node.slot];
                            storage = std::move(leaf_buffers[--leaf_buffer_count]);
                            block = {storage.get(), Tile};
                        }
                        products.allocate(node.slot, Tile);
                        strassen_detail::multiply_product_256(node.slot, qa, operands.lda, qb, operands.ldb, block);
                    } else {
                        auto inputs = prepare_product(node.slot, Tile, qa, operands.lda, qb, operands.ldb);
                        products.allocate(node.slot, Tile);
                        strassen<LeafDepth>(Tile, Tile, Tile, inputs.a, inputs.lda, inputs.b,
                                            inputs.ldb, block.data, block.ld);
                    }
                }

                {
                    std::lock_guard lock(mutex);
                    if (--state[node.parent].pending_children == 0) {
                        if (node.parent == 0) {
                            for (int part = 0; part < root_merge_parts; ++part)
                                ready.push_back({0, part});
                            work_available.notify_all();
                        } else {
                            ready.push_back({node.parent, 0});
                            work_available.notify_one();
                        }
                    }
                }
            } catch (...) {
                std::lock_guard lock(mutex);
                if (!failure)
                    failure = std::current_exception();
                done = true;
                work_available.notify_all();
            }
        }
    }
    if (failure)
        std::rethrow_exception(failure);
}

template <int Size, int Depth>
static void run_flat_method(int method, const float* a, const float* b, float* c) {
    if (method == 1)
        run_strassen_dag<Depth, true>(Size, a, b, c);
    else if (method == 2)
        run_flat<Size, 512, 1>(a, b, c);
    else
        run_flat<Size, 256, 0>(a, b, c);
}

static int flat_depth(int size) {
    int depth = 0;
    for (; size > 256; size /= 2)
        ++depth;
    return depth;
}

static void benchmark_flat(int size, Sgemm openblas, const float* a, const float* b, float* c,
                           const std::vector<std::pair<int, int>>& points,
                           const std::vector<double>& expected, const std::vector<double>& tolerance) {
    const int depth = flat_depth(size);
    const size_t count = static_cast<size_t>(size) * size;
    constexpr const char* names[]{"openblas", "strassen_fused_dag", "flat512", "flat256"};
    const auto run = [&](int method) {
        if (method == 0) {
            openblas(102, 111, 111, size, size, size, 1.0f, a, size, b, size, 0.0f, c, size);
            return;
        }
        switch (size) {
        case 1024: run_flat_method<1024, 2>(method, a, b, c); break;
        case 2048: run_flat_method<2048, 3>(method, a, b, c); break;
        case 4096: run_flat_method<4096, 4>(method, a, b, c); break;
        case 8192: run_flat_method<8192, 5>(method, a, b, c); break;
        default: throw std::runtime_error("Unsupported flat-compare size");
        }
    };
    const auto measure = [&](int method, int repeats) {
        const auto start = Clock::now();
        for (int i = 0; i < repeats; ++i)
            run(method);
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
    };
    int repeats[4];
    double max_error[4]{};
    double times[4][4];
    for (int method = 0; method < 4; ++method) {
        std::fill_n(c, count, std::numeric_limits<float>::quiet_NaN());
        const double warm_ms = measure(method, 1);
        repeats[method] = std::clamp(static_cast<int>(50.0 / warm_ms), 1, 100);
        for (size_t i = 0; i < points.size(); ++i) {
            const auto [row, col] = points[i];
            const double error = std::abs(c[static_cast<size_t>(col) * size + row] - expected[i]);
            if (!(error <= tolerance[i])) {
                std::fprintf(stderr, "%s failed size=%d at (%d,%d): error=%g tolerance=%g\n",
                             names[method], size, row, col, error, tolerance[i]);
                throw std::runtime_error("Flat comparison failed the double precision reference check");
            }
            max_error[method] = std::max(max_error[method], error);
        }
        std::printf("# checked %d,%s\n", size, names[method]);
        std::fflush(stdout);
    }
    // Each method takes every position once. The adjacent pairs also run in both orders.
    constexpr int order[4][4]{{0,1,3,2}, {1,2,0,3}, {2,3,1,0}, {3,0,2,1}};
    for (int batch = 0; batch < 4; ++batch) {
        for (int method : order[batch]) {
            times[method][batch] = measure(method, repeats[method]);
            std::printf("# batch,%d,%s,%d,%.6f\n", size, names[method], batch + 1, times[method][batch]);
            std::fflush(stdout);
        }
    }
    double baseline_ms = 0;
    for (int method = 0; method < 4; ++method) {
        auto& samples = times[method];
        std::sort(samples, samples + 4);
        const double median = (samples[1] + samples[2]) / 2;
        if (method == 0)
            baseline_ms = median;
        const double gflops = 2.0 * size * size * size / (1e6 * median);
        std::printf("%d,%s,%d,4,%d,%.6f,%.6f,%.6f,%.3f,%.4f,%.4g,PASS\n",
                    size, names[method], method == 0 ? 0 : depth, repeats[method],
                    median, samples[0], samples[3], gflops, baseline_ms / median, max_error[method]);
    }
    std::fflush(stdout);
}

static void run_method(int depth, int size, Sgemm openblas, ParallelMode mode,
                       const float* a, const float* b, float* c) {
    switch (depth) {
    case 0: openblas(102, 111, 111, size, size, size, 1.0f, a, size, b, size, 0.0f, c, size); break;
#define RUN_DEPTH(D) case D: if (mode == ParallelMode::Library) run_strassen<D>(size, a, b, c); \
                         else if (size <= 256 || mode == ParallelMode::Leaf) \
                             strassen_detail::multiply_tile<D>(size, size, size, a, size, b, size, c, size); \
                         else if (mode == ParallelMode::Outer) run_strassen_outer<D>(size, a, b, c); \
                         else if (mode == ParallelMode::Dag) run_strassen_dag<D>(size, a, b, c); \
                         else if (mode == ParallelMode::FusedDag) run_strassen_dag<D, true>(size, a, b, c); \
                         else run_strassen<D>(size, a, b, c); break
    RUN_DEPTH(1);
    RUN_DEPTH(2);
    RUN_DEPTH(3);
    RUN_DEPTH(4);
    RUN_DEPTH(5);
    RUN_DEPTH(6);
    RUN_DEPTH(7);
    RUN_DEPTH(8);
#undef RUN_DEPTH
    default: throw std::runtime_error("Unsupported Strassen depth");
    }
}

static void benchmark_size(int size, Sgemm openblas, int only_depth, ParallelMode mode) {
    auto a = allocate_matrix<float>(size, size);
    auto b = allocate_matrix<float>(size, size);
    auto c = allocate_matrix<float>(size, size);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    const size_t count = static_cast<size_t>(size) * size;
    for (size_t i = 0; i < count; ++i) {
        a[i] = random(rng);
        b[i] = random(rng);
    }

    std::vector<std::pair<int, int>> points;
    for (int row : {0, size / 2 - 1, size / 2, size - 1})
        for (int col : {0, size / 2 - 1, size / 2, size - 1})
            points.emplace_back(row, col);
    while (points.size() < 64)
        points.emplace_back(static_cast<int>(rng() % size), static_cast<int>(rng() % size));
    std::vector<double> expected(points.size()), tolerance(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
        const auto [row, col] = points[i];
        double magnitude = 0.0;
        for (int p = 0; p < size; ++p) {
            const double product = static_cast<double>(a[static_cast<size_t>(p) * size + row]) *
                                   b[static_cast<size_t>(col) * size + p];
            expected[i] += product;
            magnitude += std::abs(product);
        }
        tolerance[i] = 2e-5 + 1e-5 * magnitude;
    }

    if (mode == ParallelMode::FlatCompare) {
        benchmark_flat(size, openblas, a.get(), b.get(), c.get(), points, expected, tolerance);
        return;
    }
    int max_depth = 0;
    for (int limit = size / 32; limit > 1 && max_depth < 8; limit /= 2)
        ++max_depth;
    double openblas_ms = 0.0;
    std::printf("# size=%d, max_depth=%d\n", size, max_depth);
    std::fflush(stdout);
    for (int depth = 0; depth <= max_depth; ++depth) {
        if (only_depth >= 0 && depth != 0 && depth != only_depth)
            continue;
        const auto run = [&] { run_method(depth, size, openblas, mode, a.get(), b.get(), c.get()); };
        std::printf("# checking size=%d depth=%d\n", size, depth);
        std::fflush(stdout);
        std::fill_n(c.get(), count, std::numeric_limits<float>::quiet_NaN());
        run();
        double max_error = 0.0;
        bool passed = true;
        for (size_t i = 0; i < points.size(); ++i) {
            const auto [row, col] = points[i];
            const double error = std::abs(c[static_cast<size_t>(col) * size + row] - expected[i]);
            if (!(error <= tolerance[i])) {
                if (passed) {
                    std::printf("# FAIL size=%d depth=%d at (%d,%d): error=%.9g tolerance=%.9g\n",
                                size, depth, row, col, error, tolerance[i]);
                    std::fflush(stdout);
                }
                passed = false;
            }
            max_error = std::max(max_error, error);
        }
        const auto measure = [&](int repeats) {
            const auto start = Clock::now();
            for (int rep = 0; rep < repeats; ++rep)
                run();
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
        };
        const double warm_ms = measure(1);
        const int repeats = std::clamp(static_cast<int>(25.0 / warm_ms), 1, 1000);
        const int batches = size >= 4096 ? 5 : 7;
        std::array<double, 7> times{};
        for (int batch = 0; batch < batches; ++batch) {
            times[batch] = measure(repeats);
            std::printf("# batch,%d,%d,%d,%.6f\n", size, depth, batch + 1, times[batch]);
            std::fflush(stdout);
        }
        std::sort(times.begin(), times.begin() + batches);
        const double median = times[batches / 2];
        if (depth == 0)
            openblas_ms = median;
        const double gflops = 2.0 * size * size * size / (1e6 * median);
        std::printf("%d,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.3f,%.4f,%.4g,%s\n",
                    size, depth == 0 ? "openblas" : mode_name(mode),
                    depth, batches, repeats,
                    median, times.front(), times[batches - 1], gflops, openblas_ms / median, max_error,
                    passed ? "PASS" : "FAIL");
        std::fflush(stdout);
    }
}

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc < 2 || argc > 6)
            throw std::runtime_error("Usage: benchmark_sw8 DLL [max_size [start_size [only_depth [library|leaf|outer|dag|fused-dag|flat-compare]]]]");
        int max_size = 16384;
        int start_size = 256;
        int only_depth = -1;
        ParallelMode mode = ParallelMode::Library;
        if (argc >= 3) {
            wchar_t* end = nullptr;
            max_size = static_cast<int>(std::wcstol(argv[2], &end, 10));
            if (*end || max_size < 256 || max_size > 16384 || (max_size & (max_size - 1)))
                throw std::runtime_error("max_size must be a power of two from 256 to 16384");
        }
        if (argc >= 4) {
            wchar_t* end = nullptr;
            start_size = static_cast<int>(std::wcstol(argv[3], &end, 10));
            if (*end || start_size < 256 || start_size > max_size || (start_size & (start_size - 1)))
                throw std::runtime_error("start_size must be a power of two from 256 to max_size");
        }
        if (argc >= 5) {
            wchar_t* end = nullptr;
            only_depth = static_cast<int>(std::wcstol(argv[4], &end, 10));
            if (*end || only_depth < -1 || only_depth == 0 || only_depth > 8 ||
                (only_depth != -1 && start_size != max_size))
                throw std::runtime_error("only_depth must be -1 or a depth from 1 to 8 for one size");
        }
        if (argc == 6) {
            if (std::wcscmp(argv[5], L"library") == 0)
                mode = ParallelMode::Library;
            else if (std::wcscmp(argv[5], L"outer") == 0)
                mode = ParallelMode::Outer;
            else if (std::wcscmp(argv[5], L"dag") == 0)
                mode = ParallelMode::Dag;
            else if (std::wcscmp(argv[5], L"fused-dag") == 0)
                mode = ParallelMode::FusedDag;
            else if (std::wcscmp(argv[5], L"leaf") == 0)
                mode = ParallelMode::Leaf;
            else if (std::wcscmp(argv[5], L"flat-compare") == 0)
                mode = ParallelMode::FlatCompare;
            else
                throw std::runtime_error("mode must be library, leaf, outer, dag, fused-dag or flat-compare");
        }
        if (mode == ParallelMode::FlatCompare &&
            (start_size < 1024 || max_size > 8192 || (only_depth != -1 && only_depth != flat_depth(start_size))))
            throw std::runtime_error("flat-compare supports sizes 1024..8192 and chooses depth for 256-wide products");
        omp_set_dynamic(0);
        omp_set_num_threads(8);
        omp_set_max_active_levels(1);
        SetEnvironmentVariableW(L"OPENBLAS_NUM_THREADS", L"8");
        const HMODULE library = LoadLibraryW(argv[1]);
        if (!library)
            throw std::runtime_error("Cannot load OpenBLAS DLL");
        const auto set_threads = reinterpret_cast<void (*)(int)>(GetProcAddress(library, "scipy_openblas_set_num_threads"));
        const auto get_threads = reinterpret_cast<int (*)()>(GetProcAddress(library, "scipy_openblas_get_num_threads"));
        const auto config = reinterpret_cast<const char* (*)()>(GetProcAddress(library, "scipy_openblas_get_config"));
        const auto core = reinterpret_cast<const char* (*)()>(GetProcAddress(library, "scipy_openblas_get_corename"));
        const auto sgemm = reinterpret_cast<Sgemm>(GetProcAddress(library, "scipy_cblas_sgemm"));
        if (!set_threads || !get_threads || !config || !core || !sgemm)
            throw std::runtime_error("OpenBLAS DLL is missing required symbols");
        set_threads(8);
        if (get_threads() != 8 || omp_get_max_threads() != 8)
            throw std::runtime_error("Both libraries must use eight threads");
        std::printf("# OpenBLAS: %s; core=%s; threads=%d\n", config(), core(), get_threads());
        std::printf("# OpenMP threads=%d; mode=%s; FP32 column-major NN; effective GFLOP/s = 2*N^3 / time\n",
                    omp_get_max_threads(), mode_name(mode));
        if (mode != ParallelMode::Library)
            std::puts("# SW matrices of size 256 are always run serially");
        std::puts("size,method,depth,batches,repeats,median_ms,min_ms,max_ms,effective_gflops,speedup_vs_openblas,max_sample_abs_error,status");
        for (int size = start_size; size <= max_size; size *= 2)
            benchmark_size(size, sgemm, only_depth, mode);
        FreeLibrary(library);
        return 0;
    } catch (const std::exception& error) {
        std::printf("FAIL,setup,%s\n", error.what());
        return 1;
    }
}
