#include "benchmark_support.hpp"
#include "xgemms.hpp"

#include <cwchar>

using Blas = void (*)(int, int, int, int, int, int, double, const double*, int, const double*, int,
                      double, double*, int);
using Inputs = std::array<const double*, 4>;
using Outputs = std::array<double*, 4>;
using Leaf = decltype(&strassen_detail::dgemm_multi_io);
using Scheduled = decltype(&dgemms<1>);
struct Method { const char* name; Leaf leaf; Scheduled scheduled = nullptr; };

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
    double check(double actual, int epsilon_limit = 32) const {
        const double error = std::abs((actual - hi) - lo);
        const double scaled = error / std::max(1.0, magnitude);
        if (!(scaled <= epsilon_limit * std::numeric_limits<double>::epsilon()))
            throw std::runtime_error("FP64 leaf reference check failed");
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

static void check_schedule(Shape shape, bool row_major, Scheduled multiply) {
    const auto [m, n, k] = shape;
    const int lda = (row_major ? k : m) + 3, ldb = (row_major ? n : k) + 5, ldc = (row_major ? n : m) + 7;
    const auto offset = [row_major](int i, int j, int ld) {
        return row_major ? std::size_t(i) * ld + j : std::size_t(j) * ld + i;
    };
    constexpr double guard = -987654321;
    std::vector<double> a(std::size_t(lda) * (row_major ? m : k));
    std::vector<double> b(std::size_t(ldb) * (row_major ? k : n));
    std::vector<double> c(std::size_t(ldc) * (row_major ? m : n) + 2, guard);
    for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p) a[offset(i, p, lda)] = (11 * i + 7 * p + i * p) % 23 - 11;
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j) b[offset(p, j, ldb)] = (p * j + 13 * p + 3 * j) % 19 - 9;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) c[1 + offset(i, j, ldc)] = std::numeric_limits<double>::quiet_NaN();
    multiply(m, n, k, k ? a.data() : nullptr, lda, k ? b.data() : nullptr, ldb, c.data() + 1, ldc);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            double expected = 0;
            for (int p = 0; p < k; ++p) expected += a[offset(i, p, lda)] * b[offset(p, j, ldb)];
            double& value = c[1 + offset(i, j, ldc)];
            if (value != expected) throw std::runtime_error("DGEMM schedule exact-integer check failed");
            value = guard;
        }
    if (!std::all_of(c.begin(), c.end(), [](double x) { return x == guard; }))
        throw std::runtime_error("DGEMM schedule modified padding");
}

static void check_schedules() {
    for (Shape shape : {Shape{0,7,5}, {3,0,4}, {7,9,0}, {1,13,517}, {57,1,37},
                        {65,67,63}, {99,89,97}, {289,293,287}}) {
        check_schedule(shape, false, dgemms<5>);
        check_schedule(shape, true, dgemms_row_major<5>);
    }
    check_schedule({257,131,32}, false, dgemms<>);
    std::puts("# PASS public DGEMM in both layouts, independent padded strides, odd M/N/K, K-fringe accumulation and empty products");
}

static void measure(Shape shape, int ld, const std::vector<Method>& methods, Blas blas, int batches, bool whole = false) {
    const int M = whole ? shape.m : 2 * shape.m, N = whole ? shape.n : 2 * shape.n, K = whole ? shape.k : 2 * shape.k;
    const int m = M / 2, n = N / 2, k = K / 2;
    const int lda = ld ? ld : M, ldb = ld ? ld : K, ldc = ld ? ld : M;
    if (lda < M || ldb < K || ldc < M) throw std::invalid_argument("Stride too small for parent matrices");
    auto a = allocate_matrix<double>(lda, K), b = allocate_matrix<double>(ldb, N), c = allocate_matrix<double>(ldc, N);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> random(-1, 1);
    for (int p = 0; p < K; ++p)
        for (int i = 0; i < M; ++i) a.get()[i + std::size_t(p) * lda] = random(rng);
    for (int j = 0; j < N; ++j)
        for (int p = 0; p < K; ++p) b.get()[p + std::size_t(j) * ldb] = random(rng);
    using strassen_detail::quadrants;
    const auto qa = quadrants<const double>(a.get(), m, k, lda), qb = quadrants<const double>(b.get(), k, n, ldb);
    const auto qc = quadrants(c.get(), m, n, ldc);
    struct Point { int i, j; Reference ref{}; };
    std::vector<Point> refs;
    for (int i : {0, (std::max)(0, m - 1), m, M - 1})
        for (int j : {0, (std::max)(0, n - 1), n, N - 1}) refs.push_back({i, j});
    while (refs.size() < 256) refs.push_back({static_cast<int>(rng() % M), static_cast<int>(rng() % N)});
    for (auto& point : refs)
        for (int p = 0; p < K; ++p)
            point.ref.add(a.get()[point.i + std::size_t(p) * lda], b.get()[p + std::size_t(point.j) * ldb]);

    const auto time = [&](Method method, int repeats) {
        const auto start = Clock::now();
        for (int i = 0; i < repeats; ++i) {
            if (method.leaf) method.leaf(m, n, k, qa, lda, qb, ldb, qc, ldc);
            else if (method.scheduled) method.scheduled(M, N, K, a.get(), lda, b.get(), ldb, c.get(), ldc);
            else blas(102, 111, 111, M, N, K, 1, a.get(), lda, b.get(), ldb, 0, c.get(), ldc);
        }
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
    };
    const std::size_t count = methods.size();
    std::vector<double> errors(count);
    std::vector<std::vector<double>> times(count);
    int repeats = 1;
    if (batches == 1) {
        // Exclude first-touch allocation of C from single-shot large sweeps.
        for (int j = 0; j < N; ++j) std::fill_n(c.get() + std::size_t(j) * ldc, M, 0.0);
    } else {
        double fastest = std::numeric_limits<double>::max();
        for (std::size_t i = 0; i < count; ++i) fastest = std::min(fastest, time(methods[i], 1));
        repeats = static_cast<int>(std::clamp(6.0 / fastest, 1.0, 256.0));
    }
    for (int round = 0; round < batches; ++round)
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto id = (slot + round) % count;
            for (const auto& p : refs)
                c.get()[p.i + std::size_t(p.j) * ldc] = std::numeric_limits<double>::quiet_NaN();
            times[id].push_back(time(methods[id], repeats));
            for (const auto& p : refs)
                errors[id] = std::max(errors[id], p.ref.check(c.get()[p.i + std::size_t(p.j) * ldc], methods[id].scheduled ? 512 : 32));
        }
    for (std::size_t i = 0; i < count; ++i) {
        auto& t = times[i];
        std::sort(t.begin(), t.end());
        std::printf("%d,%d,%d,%d,%d,%d,%s,%d,%d,%.6f,%.6f,%.6f,%.3g\n",
                    shape.m, shape.n, shape.k, lda, ldb, ldc, methods[i].name, batches, repeats,
                    t[batches / 2], t.front(), t.back(), errors[i]);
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

int wmain(int argc, wchar_t** argv) {
    try {
        const bool sweep = argc >= 3 && std::wcscmp(argv[2], L"--schedule") == 0;
        const bool scheduled = sweep || (argc >= 3 && std::wcscmp(argv[2], L"--auto") == 0);
        if (scheduled ? (argc != 3 && argc != 6 && argc != 7) : (argc != 2 && argc != 5 && argc != 6))
            throw std::invalid_argument("Usage: benchmark_dgemm_leaf DLL [quadrant_M N K [ld]] or DLL --schedule|--auto [M N K [rounds]] or --check");
        check_edges();
        if (argc == 2 && std::wcscmp(argv[1], L"--check") == 0) {
            check_schedules();
            return 0;
        }
        pin_to_fastest_core();
        SetEnvironmentVariableW(L"OPENBLAS_NUM_THREADS", L"1");
        const auto dll = LoadLibraryW(argv[1]);
        if (!dll) throw std::runtime_error("Cannot load OpenBLAS DLL");
        const auto set = reinterpret_cast<void (*)(int)>(GetProcAddress(dll, "scipy_openblas_set_num_threads"));
        const auto get = reinterpret_cast<int (*)()>(GetProcAddress(dll, "scipy_openblas_get_num_threads"));
        const auto config = reinterpret_cast<const char* (*)()>(GetProcAddress(dll, "scipy_openblas_get_config"));
        const auto blas = reinterpret_cast<Blas>(GetProcAddress(dll, "scipy_cblas_dgemm"));
        if (!set || !get || !blas) throw std::runtime_error("Expected SciPy LP64 DGEMM symbols");
        set(1);
        if (get() != 1) throw std::runtime_error("OpenBLAS must use one thread");
        std::printf("# threads=%d %s\n", get(), config ? config() : "OpenBLAS");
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
