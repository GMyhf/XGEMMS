#include "benchmark_support.hpp"
#include "xgemms.hpp"

#include <cwchar>
#ifdef _OPENMP
#include <omp.h>
#endif

template <typename T>
using BlasFn = void (*)(int, int, int, int, int, int, T, const T*, int, const T*, int, T, T*, int);
using Blas = BlasFn<double>;
using Inputs = std::array<const double*, 4>;
using Outputs = std::array<double*, 4>;
template <typename T>
using LeafFn = void (*)(int, int, int, const std::array<const T*, 4>&, int,
                        const std::array<const T*, 4>&, int, const std::array<T*, 4>&, int);
template <typename T>
using ProductFn = void (*)(int, int, int, const T*, int, const T*, int, T*, int);
using Scheduled = decltype(&dgemms<1>);
template <typename T>
struct TimedMethod { const char* name; LeafFn<T> leaf; ProductFn<T> scheduled = nullptr; };
using Method = TimedMethod<double>;

// Compensate both the product rounding and the dot-product summation. On MSVC
// long double has the same precision as double.
struct Reference {
    double hi = 0, lo = 0, magnitude = 0;
    void add(double a, double b) {
        const double p = a * b, sum = hi + p, t = sum - hi;
        lo += ((hi - (sum - t)) + (p - t)) + std::fma(a, b, -p);
        hi = sum;
        magnitude += std::abs(p);
    }
    template <typename T = double>
    double check(T actual, int epsilon_limit = 32) const {
        const double error = std::abs((actual - hi) - lo);
        const double scaled = error / std::max(1.0, magnitude);
        if (!(scaled <= epsilon_limit * std::numeric_limits<T>::epsilon()))
            throw std::runtime_error("GEMM reference check failed");
        return scaled;
    }
};

static void check_independent_blocks(int m, int n, int k) {
    const int lda = m + 3, ldb = k + 5, ldc = m + 7;
    constexpr double guard = -123456789;
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    std::array<std::vector<double>, 4> a, b, c;
    Inputs ap{}, bp{};
    Outputs cp{};
    for (int q = 0; q < 4; ++q) {
        // End each allocation at its last active element to expose SIMD overreads.
        a[q].assign(1 + (k ? std::size_t(lda) * (k - 1) + m : 0), nan);
        b[q].assign(1 + (n ? std::size_t(ldb) * (n - 1) + k : 0), nan);
        c[q].assign(2 + std::size_t(ldc) * n, guard);
        ap[q] = k ? a[q].data() + 1 : nullptr;
        bp[q] = k ? b[q].data() + 1 : nullptr;
        cp[q] = c[q].data() + 1;
        for (int p = 0; p < k; ++p)
            for (int i = 0; i < m; ++i)
                a[q][1 + i + std::size_t(p) * lda] = 1 + std::ldexp((7 * q + 5 * i + p) % 31 - 15, -32);
        for (int j = 0; j < n; ++j) {
            for (int p = 0; p < k; ++p)
                b[q][1 + p + std::size_t(j) * ldb] = (q < 2 ? 1 : -1) + std::ldexp((q + 3 * j + p) % 19 - 9, -32);
            std::fill_n(cp[q] + std::size_t(j) * ldc, m, nan);
        }
    }
    strassen_detail::dgemm_multi_io(m, n, k, ap, lda, bp, ldb, cp, ldc);
    for (int q = 0; q < 4; ++q) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                Reference ref;
                for (int side = 0; side < 2; ++side)
                    for (int p = 0; p < k; ++p)
                        ref.add(ap[(q / 2) * 2 + side][i + std::size_t(p) * lda],
                                bp[2 * side + q % 2][p + std::size_t(j) * ldb]);
                double& value = cp[q][i + std::size_t(j) * ldc];
                ref.check(value);
                if (k == 0 && value != 0.0) throw std::runtime_error("Empty dot product must be zero");
                value = guard;
            }
        if (!std::all_of(c[q].begin(), c[q].end(), [](double x) { return x == guard; }))
            throw std::runtime_error("Modified output padding");
    }
}

static void check_edges() {
    const Inputs empty_inputs{};
    const Outputs empty_outputs{};
    strassen_detail::dgemm_multi_io(0, 3, 5, empty_inputs, 0, empty_inputs, 0, empty_outputs, 0);
    strassen_detail::dgemm_multi_io(3, 0, 5, empty_inputs, 0, empty_inputs, 0, empty_outputs, 0);
    for (int m = 1; m <= 17; ++m)
        for (int n = 1; n <= 13; ++n)
            check_independent_blocks(m, n, (m + n) % 3 == 0 ? 0 : 31 + n);
    for (Shape s : {Shape{0, 9, 5}, {7, 0, 11}, {65, 97, 129}, {129, 131, 67}, {9, 3, 513}})
        check_independent_blocks(s.m, s.n, s.k);
    std::puts("# PASS independent quadrants, cancellation below FP32 precision, overwritten NaNs, zero K and untouched padding");
}

template <typename T>
static void check_schedule(Shape shape, bool row_major, ProductFn<T> multiply) {
    const auto [m, n, k] = shape;
    const int lda = (row_major ? k : m) + 3, ldb = (row_major ? n : k) + 5, ldc = (row_major ? n : m) + 7;
    const auto offset = [row_major](int i, int j, int ld) {
        return row_major ? std::size_t(i) * ld + j : std::size_t(j) * ld + i;
    };
    constexpr T guard = -1234567;
    std::vector<T> a(std::size_t(lda) * (row_major ? m : k));
    std::vector<T> b(std::size_t(ldb) * (row_major ? k : n));
    std::vector<T> c(std::size_t(ldc) * (row_major ? m : n) + 2, guard);
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p) a[offset(i, p, lda)] = (11 * i + 7 * p + i * p) % 23 - 11;
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j) b[offset(p, j, ldb)] = (p * j + 13 * p + 3 * j) % 19 - 9;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) c[1 + offset(i, j, ldc)] = std::numeric_limits<T>::quiet_NaN();
    multiply(m, n, k, k ? a.data() : nullptr, lda, k ? b.data() : nullptr, ldb, c.data() + 1, ldc);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            double expected = 0;
            for (int p = 0; p < k; ++p) expected += a[offset(i, p, lda)] * b[offset(p, j, ldb)];
            T& value = c[1 + offset(i, j, ldc)];
            if (value != expected) throw std::runtime_error("GEMM schedule exact-integer check failed");
            value = guard;
        }
    if (!std::all_of(c.begin(), c.end(), [](T x) { return x == guard; }))
        throw std::runtime_error("GEMM schedule modified padding");
}

// All tuned depths share one caller-owned workspace, just as they share the input matrices.
static dgemms_workspace& benchmark_workspace() {
    static dgemms_workspace workspace;
    return workspace;
}

template <int D>
static void reused_dgemms(int m, int n, int k, const double* a, int lda, const double* b, int ldb,
                          double* c, int ldc) {
    benchmark_workspace().multiply<D>(m, n, k, a, lda, b, ldb, c, ldc);
}

static void check_schedules() {
    // M7's last K panel reconstructs four strided quadrants, including a short column tile.
    check_schedule<float>({256, 188, 304}, false, strassen_detail::leaf);
    for (Shape shape : {Shape{0,7,5}, {3,0,4}, {7,9,0}, {1,13,517}, {57,1,37},
                        {65,67,63}, {99,89,97}, {289,293,287}}) {
        check_schedule<double>(shape, false, dgemms<5>);
        check_schedule<double>(shape, true, dgemms_row_major<5>);
        check_schedule<double>(shape, false, reused_dgemms<4>);
        check_schedule<double>(shape, true, [](int m, int n, int k, const double* a, int lda,
                                               const double* b, int ldb, double* c, int ldc) {
            benchmark_workspace().multiply_row_major<3>(m, n, k, a, lda, b, ldb, c, ldc);
        });
    }
    // Partial microtiles on both axes, a short final K panel and a padded C stride.
    for (Shape shape : {Shape{257,131,31}, {1031,137,64}, {301,199,19}, {133,257,17}}) {
        check_schedule<float>(shape, false, sgemms<>);
        check_schedule<float>(shape, true, sgemms_row_major<>);
        check_schedule<double>(shape, false, dgemms<>);
        check_schedule<double>(shape, true, dgemms_row_major<>);
    }
    for (Shape shape : {Shape{127,11,256}, {129,11,255}}) {
        check_schedule<float>(shape, false, strassen_detail::skinny_product);
        check_schedule<double>(shape, false, strassen_detail::skinny_product);
    }
    check_schedule<float>({259,265,271}, false, sgemms<3, xgemms_schedule::task_graph>);
    check_schedule<float>({259,265,271}, true, sgemms_row_major<3, xgemms_schedule::task_graph>);
    // Unequal packed panel widths, a partial final K panel, and offset output.
    constexpr auto packed = xgemms_schedule::packed_tiles;
    for (Shape shape : {Shape{385,273,579}, {121,131,19}, {9,13,0}}) {
        check_schedule<float>(shape, false, sgemms<2, packed>);
        check_schedule<float>(shape, true, sgemms_row_major<2, packed>);
        check_schedule<double>(shape, false, dgemms<2, packed>);
        check_schedule<double>(shape, true, dgemms_row_major<2, packed>);
    }
    constexpr auto graph = xgemms_schedule::task_graph;
    constexpr auto classical = xgemms_schedule::classical;
    // Cross each side of a padded row tile, odd columns and the final K panel.
    for (Shape shape : {Shape{255,263,275}, {257,261,273}, {289,263,257}, {321,131,513}, {65,3,15}}) {
        check_schedule<float>(shape, false, sgemms<1, graph>);
        check_schedule<float>(shape, true, sgemms_row_major<1, graph>);
        check_schedule<double>(shape, false, dgemms<1, graph>);
        check_schedule<double>(shape, true, dgemms_row_major<1, graph>);
        check_schedule<float>(shape, false, sgemms<0, classical>);
        check_schedule<double>(shape, true, dgemms_row_major<0, classical>);
    }
    std::puts("# PASS public FP32/FP64 in both layouts, independent padded strides, odd M/N/K, K-fringe accumulation and empty products");
}

template <typename T>
static void measure(Shape shape, int ld, const std::vector<TimedMethod<T>>& methods, BlasFn<T> blas, int batches,
                    bool whole = false, bool report_p90 = false, int offset = 0) {
    const int M = whole ? shape.m : 2 * shape.m, N = whole ? shape.n : 2 * shape.n, K = whole ? shape.k : 2 * shape.k;
    const int m = M / 2, n = N / 2, k = K / 2;
    const int lda = ld ? ld : M, ldb = ld ? ld : K, ldc = ld ? ld : M;
    if (lda < M || ldb < K || ldc < M) throw std::invalid_argument("Stride too small for parent matrices");
    auto a_storage = allocate_matrix<T>(lda, K + (offset != 0));
    auto b_storage = allocate_matrix<T>(ldb, N + (offset != 0));
    auto c_storage = allocate_matrix<T>(ldc, N + (offset != 0));
    T* a = a_storage.get() + offset;
    T* b = b_storage.get() + offset;
    T* c = c_storage.get() + offset;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> random(-1, 1);
    for (int p = 0; p < K; ++p)
        for (int i = 0; i < M; ++i) a[i + std::size_t(p) * lda] = random(rng);
    for (int j = 0; j < N; ++j)
        for (int p = 0; p < K; ++p) b[p + std::size_t(j) * ldb] = random(rng);
    using strassen_detail::quadrants;
    const auto qa = quadrants<const T>(a, m, k, lda), qb = quadrants<const T>(b, k, n, ldb);
    const auto qc = quadrants(c, m, n, ldc);
    struct Point { int i, j; Reference ref{}; };
    std::vector<Point> refs;
    for (int i : {0, (std::max)(0, m - 1), m, M - 1})
        for (int j : {0, (std::max)(0, n - 1), n, N - 1}) refs.push_back({i, j});
    while (refs.size() < 256) refs.push_back({static_cast<int>(rng() % M), static_cast<int>(rng() % N)});
    for (auto& point : refs)
        for (int p = 0; p < K; ++p)
            point.ref.add(a[point.i + std::size_t(p) * lda], b[p + std::size_t(point.j) * ldb]);

    const auto time = [&](TimedMethod<T> method, int repeats) {
        const auto start = Clock::now();
        for (int i = 0; i < repeats; ++i) {
            if (method.leaf) method.leaf(m, n, k, qa, lda, qb, ldb, qc, ldc);
            else if (method.scheduled) method.scheduled(M, N, K, a, lda, b, ldb, c, ldc);
            else blas(102, 111, 111, M, N, K, 1, a, lda, b, ldb, 0, c, ldc);
        }
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
    };
    const std::size_t count = methods.size();
    std::vector<double> errors(count);
    std::vector<std::vector<double>> times(count);
    int repeats = 1;
    if (batches == 1) {
        // Exclude first-touch allocation of C from single-shot large sweeps.
        for (int j = 0; j < N; ++j) std::fill_n(c + std::size_t(j) * ldc, M, 0.0);
    } else {
        double fastest = std::numeric_limits<double>::max();
        for (std::size_t i = 0; i < count; ++i) fastest = std::min(fastest, time(methods[i], 1));
        repeats = static_cast<int>(std::clamp(6.0 / fastest, 1.0, 256.0));
    }
    for (int round = 0; round < batches; ++round)
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto id = (slot + round) % count;
            for (const auto& p : refs)
                c[p.i + std::size_t(p.j) * ldc] = std::numeric_limits<T>::quiet_NaN();
            times[id].push_back(time(methods[id], repeats));
            for (const auto& p : refs)
                errors[id] = std::max(errors[id], p.ref.check(c[p.i + std::size_t(p.j) * ldc], methods[id].scheduled ? 512 : 32));
        }
    for (std::size_t i = 0; i < count; ++i) {
        auto& t = times[i];
        std::sort(t.begin(), t.end());
        std::printf("%d,%d,%d,%d,%d,%d,%s,%d,%d,%.6f,%.6f,%.6f,%.3g",
                    shape.m, shape.n, shape.k, lda, ldb, ldc, methods[i].name, batches, repeats,
                    (t[(batches - 1) / 2] + t[batches / 2]) * 0.5, t.front(), t.back(), errors[i]);
        if (report_p90) std::printf(",%.6f", t[t.size() - 1 - t.size() / 10]);
        std::putchar('\n');
    }
    std::fflush(stdout);
}

static void measure_schedule(Shape shape, Blas blas, int batches, bool sweep) {
    const std::array<Scheduled, 8> kernels{dgemms<1>, dgemms<2>, dgemms<3>, dgemms<4>,
                                           dgemms<5>, dgemms<6>, dgemms<7>, dgemms<8>};
    const char* labels[] = {"depth1", "depth2", "depth3", "depth4", "depth5", "depth6", "depth7", "depth8"};
    std::vector<Method> methods{{"openblas", nullptr}, {"auto", nullptr, dgemms<>}};
    const int shortest = std::min({shape.m, shape.n, shape.k});
    for (int i = 0; sweep && i < 8 && (i == 0 || shortest / (2 << i) >= 32); ++i)
        methods.push_back({labels[i], nullptr, kernels[i]});
    measure(shape, 0, methods, blas, batches, true);
}

static int argument(const wchar_t* text, bool stride = false) {
    wchar_t* end;
    const auto value = std::wcstoll(text, &end, 10);
    if (end == text || *end || value < (stride ? 0 : 1) || value > std::numeric_limits<int>::max() / 2)
        throw std::invalid_argument("Invalid dimension or stride");
    return static_cast<int>(value);
}

template <int D, typename T>
static void add_tuning_methods(std::vector<TimedMethod<T>>& methods, Shape shape, int threads, int requested) {
    if (requested >= 0 && requested != D) return;
    static constexpr const char* caps[] = {"cap1","cap2","cap3","cap4","cap5","cap6"};
    static constexpr const char* packed[] = {"packed1","packed2","packed3","packed4","packed5","packed6"};
    static constexpr const char* graphs[] = {"graph1","graph2","graph3","graph4","graph5","graph6"};
    constexpr bool single = std::is_same_v<T, float>;
    if constexpr (single) methods.push_back({caps[D-1], nullptr, sgemms<D>});
    else {
        static constexpr const char* reused[] = {"reuse1","reuse2","reuse3","reuse4","reuse5","reuse6"};
        methods.push_back({caps[D-1], nullptr, dgemms<D>});
        methods.push_back({reused[D-1], nullptr, reused_dgemms<D>});
    }
    if (strassen_detail::fits_packed_tile<T>(D, shape.m, shape.n, shape.k)) {
        constexpr auto policy = xgemms_schedule::packed_tiles;
        if constexpr (single) methods.push_back({packed[D-1], nullptr, sgemms<D, policy>});
        else methods.push_back({packed[D-1], nullptr, dgemms<D, policy>});
    }
    if constexpr (D == 1) {
        if (shape.m >= (single ? 33 : 2) && shape.n >= (single ? 4 : 2) && shape.k >= (single ? 16 : 2)) {
            if constexpr (single) methods.push_back({graphs[0], nullptr, sgemms<1, xgemms_schedule::task_graph>});
            else methods.push_back({graphs[0], nullptr, dgemms<1, xgemms_schedule::task_graph>});
        }
    }
    if constexpr (single && D >= 2) {
        if (threads > 1 && std::min({shape.m, shape.n, shape.k}) >= (32 << D) &&
            strassen_detail::workers_for(double(shape.m) * shape.n * shape.k) > 1)
            methods.push_back({graphs[D-1], nullptr, sgemms<D, xgemms_schedule::task_graph>});
    }
}

template <typename T>
static void measure_stability(int argc, wchar_t** argv, HMODULE dll, ProductFn<T> product, const char* symbol, bool tune) {
    const auto blas = reinterpret_cast<BlasFn<T>>(GetProcAddress(dll, symbol));
    if (!blas) throw std::runtime_error("Cannot resolve OpenBLAS GEMM");
    const Shape shape{argument(argv[3]), argument(argv[4]), argument(argv[5])};
    const int rounds = argc > 6 ? argument(argv[6]) : 11;
    const int ld = argc > 7 ? argument(argv[7], true) : 0;
    const int offset = argc > 8 ? argument(argv[8], true) : 0;
    if (offset > 1) throw std::invalid_argument("offset is 0 or 1 element");
    std::vector<TimedMethod<T>> methods{{"openblas", nullptr}};
    if (tune) {
        const int threads = argc >= 10 ? argument(argv[9]) : 1;
        const int depth = argc == 11 ? argument(argv[10], true) : -1;
        if (depth > 6) throw std::invalid_argument("Depth must be in [0,6]");
        if (depth <= 0) {
            if constexpr (std::is_same_v<T,float>)
                methods.push_back({"classical", nullptr, sgemms<0, xgemms_schedule::classical>});
            else
                methods.push_back({"classical", nullptr, dgemms<0, xgemms_schedule::classical>});
        }
        add_tuning_methods<1>(methods, shape, threads, depth);
        add_tuning_methods<2>(methods, shape, threads, depth);
        add_tuning_methods<3>(methods, shape, threads, depth);
        add_tuning_methods<4>(methods, shape, threads, depth);
        add_tuning_methods<5>(methods, shape, threads, depth);
        add_tuning_methods<6>(methods, shape, threads, depth);
    } else {
        methods.push_back({"auto", nullptr, product});
    }
    std::puts("m,n,k,lda,ldb,ldc,method,batches,repeats,median_ms,min_ms,max_ms,max_scaled_error,p90_ms");
    measure(shape, ld, methods, blas, rounds, true, true, offset);
}

template <int Depth>
static void tile_product(int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc) {
    const int workers = strassen_detail::workers_for(double(m) * n * k);
    if (workers > 1 && strassen_detail::multiply_parallel(m, n, k, a, lda, b, ldb, c, ldc, Depth, workers,
                                                          strassen_detail::multiply_tile<Depth, false>)) return;
    strassen_detail::multiply_tile<Depth>(m, n, k, a, lda, b, ldb, c, ldc);
}

int wmain(int argc, wchar_t** argv) {
    try {
        const bool sweep = argc >= 3 && std::wcscmp(argv[2], L"--schedule") == 0;
        const bool scheduled = sweep || (argc >= 3 && std::wcscmp(argv[2], L"--auto") == 0);
        const bool tune_s = argc >= 3 && std::wcscmp(argv[2], L"--tune-s") == 0;
        const bool tune = tune_s || (argc >= 3 && std::wcscmp(argv[2], L"--tune-d") == 0);
        const bool single = tune_s || (argc >= 3 && std::wcscmp(argv[2], L"--stable-s") == 0);
        const bool graph = argc >= 3 && std::wcscmp(argv[2], L"--graph-s") == 0;
        const bool stable = tune || single || graph || (argc >= 3 && std::wcscmp(argv[2], L"--stable-d") == 0);
        if ((stable && (argc < 6 || argc > (tune ? 11 : 10))) || (scheduled && argc != 3 && argc != 6 && argc != 7) ||
            (!stable && !scheduled && argc != 2 && argc != 5 && argc != 6))
            throw std::invalid_argument("Usage: benchmark_dgemm_leaf DLL [quadrant_M N K [ld]] or DLL --schedule|--auto [M N K [rounds]] or DLL --stable-s|--stable-d|--graph-s|--tune-s|--tune-d M N K [rounds [ld [offset [threads [tuning_depth]]]]] or --check");
        check_edges();
        if (argc == 2 && std::wcscmp(argv[1], L"--check") == 0) {
            check_schedules();
            return 0;
        }
        const int threads = stable && argc >= 10 ? argument(argv[9]) : 1;
        const auto mask = fastest_core_mask(threads);
        if (!SetProcessAffinityMask(GetCurrentProcess(), mask)) throw std::runtime_error("Cannot set benchmark affinity");
#ifdef _OPENMP
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        int actual = 0;
#pragma omp parallel
        {
#pragma omp single
            actual = omp_get_num_threads();
        }
        if (actual != threads) throw std::runtime_error("OpenMP team size differs from request");
#else
        if (threads != 1) throw std::invalid_argument("Multiple workers require an OpenMP build");
#endif
        SetEnvironmentVariableW(L"OPENBLAS_NUM_THREADS", argc >= 10 ? argv[9] : L"1");
        const auto dll = LoadLibraryW(argv[1]);
        if (!dll) throw std::runtime_error("Cannot load OpenBLAS DLL");
        const auto set = reinterpret_cast<void (*)(int)>(GetProcAddress(dll, "scipy_openblas_set_num_threads"));
        const auto get = reinterpret_cast<int (*)()>(GetProcAddress(dll, "scipy_openblas_get_num_threads"));
        const auto config = reinterpret_cast<const char* (*)()>(GetProcAddress(dll, "scipy_openblas_get_config"));
        const auto blas = reinterpret_cast<Blas>(GetProcAddress(dll, "scipy_cblas_dgemm"));
        if (!set || !get || !blas) throw std::runtime_error("Expected SciPy LP64 DGEMM symbols");
        set(threads);
        if (get() != threads) throw std::runtime_error("OpenBLAS team size differs from request");
        std::printf("# threads=%d affinity=0x%llx %s\n", get(), static_cast<unsigned long long>(mask), config ? config() : "OpenBLAS");
        if (graph) {
            const Shape shape{argument(argv[3]), argument(argv[4]), argument(argv[5])};
            const auto sblas = reinterpret_cast<BlasFn<float>>(GetProcAddress(dll, "scipy_cblas_sgemm"));
            if (!sblas) throw std::runtime_error("Cannot resolve OpenBLAS SGEMM");
            std::vector<TimedMethod<float>> methods{{"openblas", nullptr}, {"auto", nullptr, sgemms<>},
                                                    {"tiles5", nullptr, tile_product<5>}, {"tiles6", nullptr, tile_product<6>}};
            if (shape.m >= 33 && shape.n >= 4 && shape.k >= 16)
                methods.push_back({"graph1", nullptr, sgemms<1, xgemms_schedule::task_graph>});
            if (threads > 1) {
                constexpr auto policy = xgemms_schedule::task_graph;
                methods.push_back({"graph2", nullptr, sgemms<2, policy>});
                methods.push_back({"graph3", nullptr, sgemms<3, policy>});
                methods.push_back({"graph4", nullptr, sgemms<4, policy>});
                methods.push_back({"graph5", nullptr, sgemms<5, policy>});
                methods.push_back({"graph6", nullptr, sgemms<6, policy>});
            }
            const int offset = argc > 8 ? argument(argv[8], true) : 0;
            if (offset > 1) throw std::invalid_argument("offset is 0 or 1 element");
            std::puts("m,n,k,lda,ldb,ldc,method,batches,repeats,median_ms,min_ms,max_ms,max_scaled_error,p90_ms");
            measure(shape, argc > 7 ? argument(argv[7], true) : 0, methods, sblas,
                    argc > 6 ? argument(argv[6]) : 5, true, true, offset);
            FreeLibrary(dll);
            return 0;
        }
        if (stable) {
            if (single) measure_stability<float>(argc, argv, dll, sgemms<>, "scipy_cblas_sgemm", tune);
            else measure_stability<double>(argc, argv, dll, dgemms<>, "scipy_cblas_dgemm", tune);
            FreeLibrary(dll);
            return 0;
        }
        const std::vector<Method> methods{{"openblas", nullptr}, {"leaf", strassen_detail::dgemm_multi_io}};
        if (scheduled) {
            std::puts("m,n,k,lda,ldb,ldc,method,batches,repeats,median_ms,min_ms,max_ms,max_scaled_error");
            if (argc >= 6) {
                measure_schedule({argument(argv[3]), argument(argv[4]), argument(argv[5])}, blas, argc == 7 ? argument(argv[6]) : 3, sweep);
            } else {
                for (Shape shape : {Shape{256,256,256}, {512,512,512}, {1024,1024,1024}, {1024,1024,32}, {1024,1024,64},
                                    {258,190,130}, {2048,2048,2048}, {2049,2049,2049}, {4096,4096,4096}})
                    measure_schedule(shape, blas, 3, sweep);
            }
            FreeLibrary(dll);
            return 0;
        }
        std::puts("# OpenBLAS multiplies the full 2m x 2n x 2k parent in one call; leaf includes packing and four-output merge.");
        std::puts("quadrant_m,quadrant_n,quadrant_k,lda,ldb,ldc,method,batches,repeats,median_ms,min_ms,max_ms,max_scaled_error");
        if (argc >= 5)
            measure({argument(argv[2]), argument(argv[3]), argument(argv[4])},
                    argc == 6 ? argument(argv[5], true) : 0, methods, blas, 9);
        else {
            for (int side : {32, 64, 128, 256, 512}) measure({side, side, side}, 0, methods, blas, 9);
            for (auto shape : {Shape{256, 128, 16}, {128, 96, 32}, {256, 128, 64},
                               {512, 512, 16}, {512, 512, 32}, {129, 95, 65}})
                measure(shape, 0, methods, blas, 9);
            for (int side : {128, 256, 512}) measure({side, side, side}, 8192, methods, blas, 9);
            measure({256, 256, 256}, 16384, methods, blas, 9);
        }
        FreeLibrary(dll);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
