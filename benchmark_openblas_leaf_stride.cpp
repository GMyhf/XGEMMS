#include "benchmark_support.hpp"

#include <cstring>

using Sgemm = void (*)(int, int, int, int, int, int, float, const float*, int,
                       const float*, int, float, float*, int);

void benchmark_openblas_leaf(Sgemm sgemm, int size, int ld) {
    auto a = allocate_matrix<float>(ld, size);
    auto b = allocate_matrix<float>(ld, size);
    auto c = allocate_matrix<float>(ld, size);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (int col = 0; col < size; ++col)
        for (int row = 0; row < size; ++row) {
            a[static_cast<size_t>(col) * ld + row] = random(rng);
            b[static_cast<size_t>(col) * ld + row] = random(rng);
        }

    const auto run = [&] {
        sgemm(102, 111, 111, size, size, size, 1.0f,
              a.get(), ld, b.get(), ld, 0.0f, c.get(), ld);
    };
    run();
    double max_error = 0.0;
    for (int col : {0, size / 4, size / 2, size - 1})
        for (int row : {0, size / 4, size / 2, size - 1}) {
            double expected = 0.0, magnitude = 0.0;
            for (int p = 0; p < size; ++p) {
                const double product = static_cast<double>(a[static_cast<size_t>(p) * ld + row]) *
                                       b[static_cast<size_t>(col) * ld + p];
                expected += product;
                magnitude += std::abs(product);
            }
            const double error = std::abs(c[static_cast<size_t>(col) * ld + row] - expected);
            if (!(error <= 2e-5 + 1e-5 * magnitude))
                throw std::runtime_error("OpenBLAS reference check failed");
            max_error = std::max(max_error, error);
        }

    const auto measure = [&](int repeats) {
        const auto start = Clock::now();
        for (int rep = 0; rep < repeats; ++rep)
            run();
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
    };
    const int repeats = std::clamp(static_cast<int>(60.0 / measure(1)), 3, 1000);
    constexpr int batches = 9;
    std::array<double, batches> times;
    for (double& time : times)
        time = measure(repeats);
    std::sort(times.begin(), times.end());
    const double median = times[batches / 2];
    std::printf("%d,%d,%d,%d,%.9f,%.9f,%.9f,%.3f,%.4g\n", size, ld, batches, repeats,
                median, times.front(), times.back(), 2.0 * size * size * size / 1e6 / median, max_error);
    std::fflush(stdout);
}

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc < 2 || argc > 3 || (argc == 3 && std::wcscmp(argv[2], L"reverse") != 0))
            throw std::runtime_error("Usage: benchmark_openblas_leaf_stride DLL [reverse]");
        pin_to_fastest_core();
        SetEnvironmentVariableW(L"OPENBLAS_NUM_THREADS", L"1");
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
        set_threads(1);
        if (get_threads() != 1)
            throw std::runtime_error("OpenBLAS did not enter single-thread mode");
        std::printf("# %s; core=%s; threads=%d\n", config(), core(), get_threads());
        std::puts("size,ld,batches,repeats,median_ms,min_ms,max_ms,gflops,max_sample_abs_error");
        for (int size : {256, 512}) {
            std::array<int, 3> strides{2 * size, 8192, 16384};
            if (argc == 3)
                std::reverse(strides.begin(), strides.end());
            for (int ld : strides)
                benchmark_openblas_leaf(sgemm, size, ld);
        }
        FreeLibrary(library);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
