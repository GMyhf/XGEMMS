#include "benchmark_support.hpp"
#include "strassen_winograd.hpp"

#include <omp.h>

using Sgemm = void (*)(int, int, int, int, int, int, float, const float*, int,
                       const float*, int, float, float*, int);

enum class ParallelMode { Leaf, Outer, Dag, FusedDag };

static const char* mode_name(ParallelMode mode) {
    switch (mode) {
    case ParallelMode::Leaf: return "winograd_leaf";
    case ParallelMode::Outer: return "winograd_outer";
    case ParallelMode::Dag: return "winograd_dag";
    case ParallelMode::FusedDag: return "winograd_fused_dag";
    }
    return "unknown";
}

template <int Depth>
static void run_winograd(int size, const float* a, const float* b, float* c) {
    strassen_winograd<Depth>(size, size, size, a, size, b, size, c, size);
}

template <int Depth>
static void run_winograd_outer(int size, const float* a, const float* b, float* c) {
    constexpr int minimum = 32 << Depth;
    const int row_parts = size / 2 >= minimum ? 2 : 1;
    const int column_parts = size / 4 >= minimum ? 4 : (size / 2 >= minimum ? 2 : 1);
    const int rows = size / row_parts, columns = size / column_parts;
#pragma omp parallel for collapse(2) schedule(static)
    for (int row_tile = 0; row_tile < row_parts; ++row_tile) {
        for (int column_tile = 0; column_tile < column_parts; ++column_tile) {
            const int row = row_tile * rows, column = column_tile * columns;
            strassen_winograd<Depth>(rows, columns, size, a + row, size,
                                      b + static_cast<size_t>(column) * size, size,
                                      c + static_cast<size_t>(column) * size + row, size);
        }
    }
}

struct ProductTask {
    std::array<const float*, 4> a{};
    std::array<const float*, 4> b{};
    std::array<float*, 4> outputs{};
    std::array<float, 8> scales{};
    int a_count = 0, b_count = 0, output_count = 0;
    float beta = 0.0f;
    std::unique_ptr<float[]> storage;
    float* product = nullptr;
    int product_ld = 0;
};

static void merge_products(int half, int ldc, const std::array<ProductTask, 7>& jobs,
                           int begin, int end) {
    // Products are in schedule() order: P1, P2, P6, P7, P5, P3, -P4.
    for (int col = begin; col < end; ++col) {
        const size_t dst = static_cast<size_t>(col) * ldc;
        auto* c11 = jobs[0].outputs[0] + dst;
        auto* c12 = jobs[0].outputs[1] + dst;
        auto* c21 = jobs[0].outputs[2] + dst;
        auto* c22 = jobs[0].outputs[3] + dst;
        const auto* p1 = jobs[0].product + static_cast<size_t>(col) * jobs[0].product_ld;
        // Four products are already in their destination quadrants. Read
        // them before overwriting that element with the recombined result.
        const auto* p2 = c11;
        const auto* p3 = c12;
        const auto* neg_p4 = c21;
        const auto* p7 = c22;
        const auto* p6 = jobs[2].product + static_cast<size_t>(col) * jobs[2].product_ld;
        const auto* p5 = jobs[4].product + static_cast<size_t>(col) * jobs[4].product_ld;
#pragma omp simd
        for (int row = 0; row < half; ++row) {
            const float u2 = p1[row] + p6[row];
            const float u3 = u2 + p7[row];
            c11[row] = p1[row] + p2[row];
            c12[row] = (u2 + p5[row]) + p3[row];
            c21[row] = u3 + neg_p4[row];
            c22[row] = u3 + p5[row];
        }
    }
}

template <int Depth, bool Fused>
static void run_winograd_dag_node(int size, const float* a, int lda,
                                  const float* b, int ldb, float* c, int ldc, int task_levels,
                                  bool root) {
    if constexpr (Depth == 1) {
        strassen_winograd<1>(size, size, size, a, lda, b, ldb, c, ldc);
    } else {
        if (task_levels == 0) {
            strassen_winograd<Depth>(size, size, size, a, lda, b, ldb, c, ldc);
            return;
        }
        const int half = size / 2;
        std::array<ProductTask, 7> jobs;
        int count = 0;
        winograd_detail::schedule(size, size, size, a, lda, b, ldb, c, ldc,
                                  [&](const auto& ap, const auto& bp, const auto& outputs,
                                      const auto& scales, float beta) {
            auto& job = jobs[count++];
            job.a_count = static_cast<int>(ap.size());
            job.b_count = static_cast<int>(bp.size());
            job.output_count = static_cast<int>(outputs.size());
            job.beta = beta;
            std::copy(ap.begin(), ap.end(), job.a.begin());
            std::copy(bp.begin(), bp.end(), job.b.begin());
            std::copy(outputs.begin(), outputs.end(), job.outputs.begin());
            std::copy(scales.begin(), scales.end(), job.scales.begin());
        });
        if constexpr (Fused) {
            // P2, P3, -P4 and P7 can use C11, C12, C21 and C22 as storage.
            constexpr std::array indices{1, 5, 6, 3};
            for (size_t q = 0; q < indices.size(); ++q) {
                jobs[indices[q]].product = jobs[0].outputs[q];
                jobs[indices[q]].product_ld = ldc;
            }
        }
#pragma omp taskgroup
        {
            for (int index = 0; index < 7; ++index) {
#pragma omp task firstprivate(index) shared(jobs)
                {
                    auto& job = jobs[index];
                    std::unique_ptr<float[]> sum_a, sum_b;
                    const float* lhs = job.a[0];
                    const float* rhs = job.b[0];
                    int left_stride = lda, right_stride = ldb;
                    if (job.a_count > 1) {
                        sum_a.reset(new float[static_cast<size_t>(half) * half]);
                        winograd_detail::combine(half, half, job.a.data(), job.a_count,
                                                 lda, job.scales.data(), sum_a.get());
                        lhs = sum_a.get();
                        left_stride = half;
                    }
                    if (job.b_count > 1) {
                        sum_b.reset(new float[static_cast<size_t>(half) * half]);
                        winograd_detail::combine(half, half, job.b.data(), job.b_count,
                                                 ldb, job.scales.data() + job.a_count, sum_b.get());
                        rhs = sum_b.get();
                        right_stride = half;
                    }
                    if (!job.product) {
                        job.storage.reset(new float[static_cast<size_t>(half) * half]);
                        job.product = job.storage.get();
                        job.product_ld = half;
                    }
                    run_winograd_dag_node<Depth - 1, Fused>(half, lhs, left_stride, rhs, right_stride,
                                                            job.product, job.product_ld, task_levels - 1, false);
                }
            }
        }
        if constexpr (Fused) {
            if (root) {
                const int grain = std::max(1, half / (2 * omp_get_num_threads()));
#pragma omp taskloop grainsize(1) shared(jobs)
                for (int col = 0; col < half; col += grain)
                    merge_products(half, ldc, jobs, col, std::min(col + grain, half));
            } else {
                merge_products(half, ldc, jobs, 0, half);
            }
        } else {
            for (auto& job : jobs)
                winograd_detail::writeback(half, half, job.product, job.outputs.data(),
                                           job.output_count, ldc, job.beta);
        }
    }
}

template <int Depth, bool Fused = false>
static void run_winograd_dag(int size, const float* a, const float* b, float* c) {
    if constexpr (Depth == 1 && Fused) {
        // No recursive products can become tasks at this depth.
        run_winograd_outer<1>(size, a, b, c);
        return;
    }
    // A second task level materializes 49 products. Keep the largest case bounded.
    const int task_levels = size >= 16384 ? 1 : 2;
#pragma omp parallel num_threads(8)
#pragma omp single
    run_winograd_dag_node<Depth, Fused>(size, a, size, b, size, c, size, task_levels, true);
}

static void run_method(int depth, int size, Sgemm openblas, ParallelMode mode,
                       const float* a, const float* b, float* c) {
    switch (depth) {
    case 0: openblas(102, 111, 111, size, size, size, 1.0f, a, size, b, size, 0.0f, c, size); break;
#define RUN_DEPTH(D) case D: if (size <= 256) run_winograd<D>(size, a, b, c); \
                         else if (mode == ParallelMode::Outer) run_winograd_outer<D>(size, a, b, c); \
                         else if (mode == ParallelMode::Dag) run_winograd_dag<D>(size, a, b, c); \
                         else if (mode == ParallelMode::FusedDag) run_winograd_dag<D, true>(size, a, b, c); \
                         else run_winograd<D>(size, a, b, c); break
    RUN_DEPTH(1);
    RUN_DEPTH(2);
    RUN_DEPTH(3);
    RUN_DEPTH(4);
    RUN_DEPTH(5);
    RUN_DEPTH(6);
    RUN_DEPTH(7);
    RUN_DEPTH(8);
#undef RUN_DEPTH
    default: throw std::runtime_error("Unsupported Winograd depth");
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
            throw std::runtime_error("Usage: benchmark_sw8 DLL [max_size [start_size [only_depth [leaf|outer|dag|fused-dag]]]]");
        int max_size = 16384;
        int start_size = 256;
        int only_depth = -1;
        ParallelMode mode = ParallelMode::FusedDag;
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
            if (std::wcscmp(argv[5], L"outer") == 0)
                mode = ParallelMode::Outer;
            else if (std::wcscmp(argv[5], L"dag") == 0)
                mode = ParallelMode::Dag;
            else if (std::wcscmp(argv[5], L"fused-dag") == 0)
                mode = ParallelMode::FusedDag;
            else if (std::wcscmp(argv[5], L"leaf") == 0)
                mode = ParallelMode::Leaf;
            else
                throw std::runtime_error("mode must be leaf, outer, dag, or fused-dag");
        }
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
