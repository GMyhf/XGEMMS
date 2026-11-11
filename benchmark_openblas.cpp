#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;

struct Shape {
    int m, n, k;
};

template <typename T>
using Gemm = void (*)(int, int, int, int, int, int, T, const T*, int,
                      const T*, int, T, T*, int);

template <typename Function>
Function load_symbol(HMODULE library, const char* name) {
    const auto address = GetProcAddress(library, name);
    if (!address) {
        throw std::runtime_error(name);
    }
    return reinterpret_cast<Function>(address);
}

void pin_to_fastest_core() {
    ULONG bytes = 0;
    GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0);
    std::vector<unsigned char> buffer(bytes);
    DWORD_PTR process_mask, system_mask;
    if (GetActiveProcessorGroupCount() != 1 || bytes == 0 ||
        !GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) ||
        !GetSystemCpuSetInformation(
            reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()), bytes,
            &bytes, GetCurrentProcess(), 0)) {
        throw std::runtime_error("Cannot query single-group CPU topology");
    }

    int cpu = -1;
    int efficiency = -1;
    for (ULONG offset = 0; offset < bytes;) {
        const auto& entry = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(
            buffer.data() + offset);
        if (entry.Type == CpuSetInformation) {
            const auto& set = entry.CpuSet;
            if ((process_mask & (DWORD_PTR{1} << set.LogicalProcessorIndex)) &&
                (!set.Allocated || set.AllocatedToTargetProcess) &&
                set.EfficiencyClass > efficiency) {
                cpu = set.LogicalProcessorIndex;
                efficiency = set.EfficiencyClass;
            }
        }
        offset += entry.Size;
    }
    if (cpu < 0 || !SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu)) {
        throw std::runtime_error("Cannot pin benchmark thread");
    }
    std::printf("# logical_cpu=%d efficiency_class=%d\n", cpu, efficiency);
}

template <typename T>
auto allocate_matrix(int rows, int columns) {
    const size_t count = static_cast<size_t>(rows) * columns;
    if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
        throw std::bad_alloc();
    }
    std::unique_ptr<T[], decltype(&_aligned_free)> matrix(
        static_cast<T*>(_aligned_malloc(count * sizeof(T), 64)), &_aligned_free);
    if (!matrix) {
        throw std::bad_alloc();
    }
    return matrix;
}

template <typename T>
void benchmark(const char* name, Gemm<T> gemm, Shape shape) {
    const int m = shape.m;
    const int n = shape.n;
    const int k = shape.k;
    const size_t lda = m;
    const size_t ldb = k;
    auto a = allocate_matrix<T>(m, k);
    auto b = allocate_matrix<T>(k, n);
    auto c = allocate_matrix<T>(m, n);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<T> random(-1, 1);
    for (size_t i = 0; i < lda * k; ++i) {
        a[i] = random(rng);
    }
    for (size_t i = 0; i < ldb * n; ++i) {
        b[i] = random(rng);
    }
    std::fill_n(c.get(), lda * n, T{0});

    const auto multiply = [&] {
        constexpr int column_major = 102;
        constexpr int no_transpose = 111;
        gemm(column_major, no_transpose, no_transpose, m, n, k, T{1},
             a.get(), m, b.get(), k, T{0}, c.get(), m);
    };
    for (int i = 0; i < 3; ++i) {
        multiply();
    }

    double max_abs_error = 0;
    for (int sample = 0; sample < 16; ++sample) {
        const size_t row = rng() % m;
        const size_t column = rng() % n;
        double expected = 0;
        double magnitude = 0;
        for (size_t p = 0; p < ldb; ++p) {
            const double product = static_cast<double>(a[row + p * lda]) *
                                   b[p + column * ldb];
            expected += product;
            magnitude += std::abs(product);
        }
        const double error = std::abs(c[row + column * lda] - expected);
        if (!std::isfinite(error) ||
            error > 2.0 * k * std::numeric_limits<T>::epsilon() * magnitude) {
            throw std::runtime_error("GEMM failed sampled reference check");
        }
        max_abs_error = std::max(max_abs_error, error);
    }

    const auto measure = [&](int repeats) {
        const auto start = Clock::now();
        for (int i = 0; i < repeats; ++i) {
            multiply();
        }
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    // Calibrate toward 50 ms per batch, with one call for slower shapes.
    int repeats = 1;
    while (measure(repeats) < 0.025 && repeats < 65536) {
        repeats *= 2;
    }
    std::array<double, 7> seconds;
    for (auto& sample : seconds) {
        sample = measure(repeats) / repeats;
    }
    std::sort(seconds.begin(), seconds.end());
    const double median = seconds[seconds.size() / 2];
    std::printf("%s,%d,%d,%d,%d,%.6f,%.3f,%.3g\n", name, m, n, k, repeats,
                median * 1000, 2.0 * m * n * k / median / 1e9, max_abs_error);
    std::fflush(stdout);
}

int parse_dimension(const wchar_t* text) {
    wchar_t* end;
    const long long value = std::wcstoll(text, &end, 10);
    if (end == text || *end || value <= 0 || value % 32 ||
        value > std::numeric_limits<int>::max()) {
        throw std::runtime_error("M, N and K must be positive multiples of 32");
    }
    return static_cast<int>(value);
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 2 && argc != 5) {
        std::fprintf(stderr, "Usage: benchmark_openblas <SciPy OpenBLAS DLL> [M N K]\n");
        return 1;
    }
    try {
        std::vector<Shape> shapes{
            {32, 32, 32},       {128, 128, 128},    {256, 256, 256},
            {512, 512, 512},    {1024, 1024, 1024}, {2048, 2048, 2048},
            {4096, 4096, 4096}, {2048, 512, 1024},  {512, 2048, 1024},
            {1024, 1024, 256},
        };
        if (argc == 5) {
            shapes = {{parse_dimension(argv[2]), parse_dimension(argv[3]),
                       parse_dimension(argv[4])}};
        }
        pin_to_fastest_core();
        SetEnvironmentVariableW(L"OPENBLAS_NUM_THREADS", L"1");
        const auto library = LoadLibraryW(argv[1]);
        if (!library) {
            std::fprintf(stderr, "LoadLibraryW failed with error %lu\n", GetLastError());
            return 1;
        }
        const auto set_threads = load_symbol<void (*)(int)>(
            library, "scipy_openblas_set_num_threads");
        const auto get_threads = load_symbol<int (*)()>(
            library, "scipy_openblas_get_num_threads");
        set_threads(1);
        if (get_threads() != 1) {
            throw std::runtime_error("OpenBLAS did not enter single-thread mode");
        }
        const auto config = load_symbol<const char* (*)()>(
            library, "scipy_openblas_get_config");
        const auto core = load_symbol<const char* (*)()>(
            library, "scipy_openblas_get_corename");
        const auto sgemm = load_symbol<Gemm<float>>(library, "scipy_cblas_sgemm");
        const auto dgemm = load_symbol<Gemm<double>>(library, "scipy_cblas_dgemm");
        std::printf("# dll=%ls\n# %s\n# core=%s threads=%d\n", argv[1],
                    config(), core(), get_threads());
        std::puts("gemm,m,n,k,repeats_per_batch,median_ms,gflops,max_sample_abs_error");
        for (const auto shape : shapes) {
            benchmark("sgemm", sgemm, shape);
            benchmark("dgemm", dgemm, shape);
        }
        FreeLibrary(library);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
