#include "benchmark_support.hpp"
#include "strassen.hpp"
#include <immintrin.h>
#include <omp.h>
#include <cstring>
#include <numeric>

// LU itself comes from hpcgame_prepare. The generated copy changes only its
// trailing-update call site so that all four variants pivot and solve identically.
#include "lu.cpp"
#include "driver.inc"
#undef A
#undef B
#undef C
namespace {
constexpr int block_size = 32;
#include "verify.inc"

using BlasDgemm = void (*)(int, int, int, int, int, int, double, const double *, int, const double *, int,
                           double, double *, int);

class FloatUpdate {
    static constexpr int tile_rows = 48;
    std::unique_ptr<float[]> right, product;

  public:
    explicit FloatUpdate(int n)
        : right(new float[size_t(32) * n]), product(new float[size_t(tile_rows) * n]) {}
    void operator()(int m, int n, int k, double, double *a, int lda, double *b, int ldb, double, double *c,
                    int ldc) const {
        for (int p = 0; p < k; ++p)
            for (int j = 0; j < n; ++j)
                right[size_t(p) * n + j] = static_cast<float>(b[size_t(p) * ldb + j]);
        alignas(64) float left[tile_rows * 32];
        for (int base = 0; base < m; base += tile_rows) {
            int rows = std::min(tile_rows, m - base);
            for (int i = 0; i < rows; ++i)
                for (int p = 0; p < k; ++p)
                    left[i * k + p] = static_cast<float>(a[size_t(base + i) * lda + p]);
            strassen_row_major<6>(rows, n, k, left, k, right.get(), n, product.get(), n);
            for (int i = 0; i < rows; ++i) {
                auto *dst = c + size_t(base + i) * ldc;
                auto *src = product.get() + size_t(i) * n;
                for (int j = 0; j < n; ++j)
                    dst[j] -= src[j];
            }
        }
    }
};

// FP64 counterpart to the library's two-vector / six-broadcast skinny kernel.
// Fuse the negative product with the existing C tile in K order.
template <int Rows>
inline void update_8cols(const double *a, int lda, const double *packed, double *c, int ldc) {
    __m256d lo[Rows], hi[Rows];
#pragma clang loop unroll(full)
    for (int i = 0; i < Rows; ++i) {
        lo[i] = _mm256_loadu_pd(c + size_t(i) * ldc);
        hi[i] = _mm256_loadu_pd(c + size_t(i) * ldc + 4);
    }
#pragma clang loop unroll_count(2)
    for (int p = 0; p < 32; ++p) {
        const auto b0 = _mm256_loadu_pd(packed + p * 8), b1 = _mm256_loadu_pd(packed + p * 8 + 4);
#pragma clang loop unroll(full)
        for (int i = 0; i < Rows; ++i) {
            const auto av = _mm256_broadcast_sd(a + size_t(i) * lda + p);
            lo[i] = _mm256_fnmadd_pd(av, b0, lo[i]);
            hi[i] = _mm256_fnmadd_pd(av, b1, hi[i]);
        }
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < Rows; ++i) {
        _mm256_storeu_pd(c + size_t(i) * ldc, lo[i]);
        _mm256_storeu_pd(c + size_t(i) * ldc + 4, hi[i]);
    }
}

class DoubleUpdate {
    std::unique_ptr<double[]> panel;

  public:
    explicit DoubleUpdate(int n) : panel(new double[size_t(32) * n]) {}
    void operator()(int m, int n, int, double, double *a, int lda, double *b, int ldb, double, double *c,
                    int ldc) const {
        for (int j = 0; j < n; j += 8)
            for (int p = 0; p < 32; ++p)
                std::memcpy(panel.get() + size_t(j) * 32 + p * 8, b + size_t(p) * ldb + j,
                            8 * sizeof(double));
        for (int first = 0; first < m; first += 48) {
            const int end = std::min(first + 48, m);
            for (int j = 0; j < n; j += 8) {
                const double *rhs = panel.get() + size_t(j) * 32;
                int i = first;
                for (; i + 6 <= end; i += 6)
                    update_8cols<6>(a + size_t(i) * lda, lda, rhs, c + size_t(i) * ldc + j, ldc);
                if (end - i == 4)
                    update_8cols<4>(a + size_t(i) * lda, lda, rhs, c + size_t(i) * ldc + j, ldc);
                if (end - i == 2)
                    update_8cols<2>(a + size_t(i) * lda, lda, rhs, c + size_t(i) * ldc + j, ldc);
            }
        }
    }
};

template <typename Update>
void timed_driver(double *a, int n, int *pivots, Update &&update, double &update_ms) {
    factor_with_update(a, n, pivots, [&](auto... args) {
        const auto start = Clock::now();
        update(args...);
        update_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    });
}

void measure(int n, int trials, BlasDgemm blas) {
    if (n < 32 || n % 32 || n > 46340 || trials < 1)
        throw std::runtime_error("unsupported LU size/trial count");
    std::vector<double> original(size_t(n) * n), f(original.size());
    std::vector<int> pivots(n);
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> random(-0.5, 0.5);
    for (double &x : original)
        x = random(rng);
    constexpr int methods = 4;
    const char *names[]{"original_fp64", "library_fp32", "packed_fp64", "openblas_dgemm"};
    std::vector<double> times[methods], updates[methods];
    double worst[methods]{};
    int pass[methods]{};
    for (int t = 0; t < trials; ++t)
        for (int s = 0; s < methods; ++s) {
            const int id = (s + t) % methods;
            std::copy(original.begin(), original.end(), f.begin());
            double update_ms = 0;
            const auto start = Clock::now();
            switch (id) {
            case 0:
                timed_driver(f.data(), n, pivots.data(), dgemm, update_ms);
                break;
            case 1:
                timed_driver(f.data(), n, pivots.data(), FloatUpdate(n), update_ms);
                break;
            case 2:
                timed_driver(f.data(), n, pivots.data(), DoubleUpdate(n), update_ms);
                break;
            case 3:
                timed_driver(
                    f.data(), n, pivots.data(),
                    [&](int m, int cols, int k, double alpha, double *a, int lda, double *b, int ldb,
                        double beta, double *c,
                        int ldc) { blas(101, 111, 111, m, cols, k, alpha, a, lda, b, ldb, beta, c, ldc); },
                    update_ms);
                break;
            }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            double error = 0;
            bool valid = verify(original, f, pivots, n, error);
            if (id != 1 && !valid)
                throw std::runtime_error("FP64 factorization failed the original LU verifier");
            if (n <= 256 && (id == 0 || id == 2)) {
                auto ref = original;
                std::vector<int> ref_p(n);
                lu<32>(ref.data(), n, ref_p.data());
                if (ref_p != pivots || std::memcmp(ref.data(), f.data(), f.size() * sizeof(double)) != 0)
                    throw std::runtime_error("FP64 changes factors or pivot selection");
            }
            std::printf("sample,%d,%d,%s,%.4f,%.4f,%.8e,%s\n", n, t + 1, names[id], ms, update_ms, error,
                        valid ? "PASS" : "FAIL");
            times[id].push_back(ms);
            updates[id].push_back(update_ms);
            worst[id] = std::max(worst[id], error);
            pass[id] += valid;
        }
    const auto median = [](std::vector<double> &values) {
        std::sort(values.begin(), values.end());
        return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * 0.5;
    };
    for (int i = 0; i < methods; ++i)
        std::printf("result,%d,%d,%s,%.4f,%.4f,%.8e,%d\n", n, trials, names[i], median(times[i]),
                    median(updates[i]), worst[i], pass[i]);
}
} // namespace

int wmain(int argc, wchar_t **argv) {
    try {
        if (argc < 4)
            throw std::runtime_error("compare.exe OpenBLAS_DLL trials N...");
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        pin_to_fastest_core();
        omp_set_dynamic(0);
        omp_set_num_threads(1);
        int threads = 0;
#pragma omp parallel
        {
#pragma omp single
            threads = omp_get_num_threads();
        }
        SetEnvironmentVariableW(L"OPENBLAS_NUM_THREADS", L"1");
        auto dll = LoadLibraryW(argv[1]);
        if (!dll)
            throw std::runtime_error("OpenBLAS DLL");
        auto set = reinterpret_cast<void (*)(int)>(GetProcAddress(dll, "scipy_openblas_set_num_threads"));
        auto get = reinterpret_cast<int (*)()>(GetProcAddress(dll, "scipy_openblas_get_num_threads"));
        auto blas = reinterpret_cast<BlasDgemm>(GetProcAddress(dll, "scipy_cblas_dgemm"));
        if (!set || !get || !blas)
            throw std::runtime_error("OpenBLAS symbols");
        set(1);
        if (get() != 1 || threads != 1)
            throw std::runtime_error("single thread required");
        std::puts("# LU panel=32, OpenMP=1, OpenBLAS=1, FP64 random seed=12345; max sampled |PA-LU| <= 1e-9");
        std::puts("# result,n,trials,method,median_factor_ms,median_update_ms,max_error,trials_passed");
        const int trials = _wtoi(argv[2]);
        for (int x = 3; x < argc; ++x)
            measure(_wtoi(argv[x]), trials, blas);
        FreeLibrary(dll);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
