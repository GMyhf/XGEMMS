#include "benchmark_support.hpp"
#include "strassen.hpp"

#include <cwchar>

using Blas = void (*)(int, int, int, int, int, int, double, const double*, int, const double*, int,
                      double, double*, int);
using Inputs = std::array<const double*, 4>;
using Outputs = std::array<double*, 4>;
using Leaf = decltype(&strassen_detail::dgemm_multi_io);
struct Method { const char* name; Leaf leaf; };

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
    double check(double actual) const {
        const double error = std::abs((actual - hi) - lo);
        const double scaled = error / std::max(1.0, magnitude);
        if (!(scaled <= 32 * std::numeric_limits<double>::epsilon()))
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

static void measure(Shape shape, int ld, const std::vector<Method>& methods, Blas blas, int batches) {
    const int m = shape.m, n = shape.n, k = shape.k;
    const int M = 2 * m, N = 2 * n, K = 2 * k;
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
    for (int i : {0, m - 1, m, M - 1})
        for (int j : {0, n - 1, n, N - 1}) refs.push_back({i, j});
    while (refs.size() < 256) refs.push_back({static_cast<int>(rng() % M), static_cast<int>(rng() % N)});
    for (auto& point : refs)
        for (int p = 0; p < K; ++p)
            point.ref.add(a.get()[point.i + std::size_t(p) * lda], b.get()[p + std::size_t(point.j) * ldb]);

    const auto time = [&](Method method, int repeats) {
        const auto start = Clock::now();
        for (int i = 0; i < repeats; ++i) {
            if (method.leaf) method.leaf(m, n, k, qa, lda, qb, ldb, qc, ldc);
            else blas(102, 111, 111, M, N, K, 1, a.get(), lda, b.get(), ldb, 0, c.get(), ldc);
        }
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
    };
    const std::size_t count = methods.size();
    std::vector<double> errors(count);
    std::vector<std::vector<double>> times(count);
    double fastest = std::numeric_limits<double>::max();
    for (std::size_t i = 0; i < count; ++i) fastest = std::min(fastest, time(methods[i], 1));
    const int repeats = static_cast<int>(std::clamp(6.0 / fastest, 1.0, 256.0));
    for (int round = 0; round < batches; ++round)
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto id = (slot + round) % count;
            for (const auto& p : refs)
                c.get()[p.i + std::size_t(p.j) * ldc] = std::numeric_limits<double>::quiet_NaN();
            times[id].push_back(time(methods[id], repeats));
            for (const auto& p : refs)
                errors[id] = std::max(errors[id], p.ref.check(c.get()[p.i + std::size_t(p.j) * ldc]));
        }
    for (std::size_t i = 0; i < count; ++i) {
        auto& t = times[i];
        std::sort(t.begin(), t.end());
        std::printf("%d,%d,%d,%d,%d,%d,%s,%d,%d,%.6f,%.6f,%.6f,%.3g\n",
                    m, n, k, lda, ldb, ldc, methods[i].name, batches, repeats,
                    t[batches / 2], t.front(), t.back(), errors[i]);
    }
    std::fflush(stdout);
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
        if (argc != 2 && argc != 5 && argc != 6)
            throw std::invalid_argument("Usage: benchmark_dgemm_leaf OpenBLAS_DLL [quadrant_M N K [ld]] or --check");
        check_edges();
        if (argc == 2 && std::wcscmp(argv[1], L"--check") == 0) return 0;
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
