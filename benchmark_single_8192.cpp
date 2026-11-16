#include "benchmark_support.hpp"
#include "strassen_winograd.hpp"

using Sgemm = void (*)(int, int, int, int, int, int, float, const float*, int,
                       const float*, int, float, float*, int);

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Usage: benchmark_single_8192 OpenBLAS_DLL");
        pin_to_fastest_core();
        SetEnvironmentVariableW(L"OPENBLAS_NUM_THREADS", L"1");
        const HMODULE library = LoadLibraryW(argv[1]);
        if (!library)
            throw std::runtime_error("Cannot load OpenBLAS DLL");
        const auto set_threads = reinterpret_cast<void (*)(int)>(GetProcAddress(library, "scipy_openblas_set_num_threads"));
        const auto get_threads = reinterpret_cast<int (*)()>(GetProcAddress(library, "scipy_openblas_get_num_threads"));
        const auto sgemm = reinterpret_cast<Sgemm>(GetProcAddress(library, "scipy_cblas_sgemm"));
        if (!set_threads || !get_threads || !sgemm)
            throw std::runtime_error("OpenBLAS DLL is missing required symbols");
        set_threads(1);
        if (get_threads() != 1)
            throw std::runtime_error("OpenBLAS is not single-threaded");

        constexpr int size = 8192;
        const size_t count = static_cast<size_t>(size) * size;
        auto a = allocate_matrix<float>(size, size);
        auto b = allocate_matrix<float>(size, size);
        auto c = allocate_matrix<float>(size, size);
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> random(-1.0f, 1.0f);
        for (size_t i = 0; i < count; ++i) {
            a[i] = random(rng);
            b[i] = random(rng);
        }
        const auto run = [&](int method) {
            if (method == 0)
                sgemm(102, 111, 111, size, size, size, 1.0f, a.get(), size,
                      b.get(), size, 0.0f, c.get(), size);
            else
                strassen_winograd<5>(size, size, size, a.get(), size, b.get(), size, c.get(), size);
        };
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
        std::printf("# 8192^3 FP32 NN; core pinned; OpenBLAS threads=%d; SW depth=5\n", get_threads());
        for (int method = 0; method < 2; ++method) {
            std::fill_n(c.get(), count, std::numeric_limits<float>::quiet_NaN());
            run(method);
            double max_error = 0.0;
            for (size_t i = 0; i < points.size(); ++i) {
                const auto [row, col] = points[i];
                const double error = std::abs(c[static_cast<size_t>(col) * size + row] - expected[i]);
                if (!(error <= tolerance[i]))
                    throw std::runtime_error("Reference check failed");
                max_error = std::max(max_error, error);
            }
            std::printf("# %s warm-up PASS max_error=%.6g\n", method == 0 ? "openblas" : "winograd", max_error);
            std::fflush(stdout);
        }
        std::array<double, 3> samples[2];
        for (int batch = 0; batch < 3; ++batch) {
            for (int order = 0; order < 2; ++order) {
                const int method = (batch + order) % 2;
                const auto start = Clock::now();
                run(method);
                samples[method][batch] = std::chrono::duration<double>(Clock::now() - start).count();
                std::printf("# batch %d %s %.6f s\n", batch + 1,
                            method == 0 ? "openblas" : "winograd", samples[method][batch]);
                std::fflush(stdout);
            }
        }
        for (int method = 0; method < 2; ++method) {
            auto values = samples[method];
            std::sort(values.begin(), values.end());
            std::printf("%s,%.6f,%.6f,%.6f\n", method == 0 ? "openblas" : "winograd",
                        values[1], values[0], values[2]);
        }
        FreeLibrary(library);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
