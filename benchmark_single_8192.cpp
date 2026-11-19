#include "benchmark_support.hpp"
#include "strassen.hpp"

#include <string_view>

using Sgemm = void (*)(int, int, int, int, int, int, float, const float*, int,
                       const float*, int, float, float*, int);

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc < 2 || argc > 3 || (argc == 3 && std::wstring_view(argv[2]) != L"imbalanced"))
            throw std::runtime_error("Usage: benchmark_single_8192 OpenBLAS_DLL [imbalanced]");
        const bool imbalanced = argc == 3;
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
        if (imbalanced) {
            // Reciprocal powers of two leave each exact dot-product term unchanged.
            for (int p = 0; p < size; ++p) {
                const float scale_a = p < size / 2 ? 16.0f : 0.0625f;
                for (int i = 0; i < size; ++i)
                    a[static_cast<size_t>(p) * size + i] *= scale_a;
            }
            for (int col = 0; col < size; ++col) {
                float* column = b.get() + static_cast<size_t>(col) * size;
                for (int p = 0; p < size; ++p)
                    column[p] *= p < size / 2 ? 0.0625f : 16.0f;
            }
        }
        constexpr const char* names[]{"openblas", "strassen"};
        constexpr int methods = static_cast<int>(std::size(names));
        const auto run = [&](int method) {
            if (method == 0)
                sgemm(102, 111, 111, size, size, size, 1.0f, a.get(), size,
                      b.get(), size, 0.0f, c.get(), size);
            else
                strassen<5>(size, size, size, a.get(), size, b.get(), size, c.get(), size);
        };
        std::vector<std::pair<int, int>> points;
        for (int row : {0, size / 2 - 1, size / 2, size - 1})
            for (int col : {0, size / 2 - 1, size / 2, size - 1})
                points.emplace_back(row, col);
        while (points.size() < 512)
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
        double reference_norm_squared = 0.0;
        for (double value : expected)
            reference_norm_squared += value * value;
        std::printf("# 8192^3 FP32 NN; core pinned; OpenBLAS threads=%d; Strassen depth=5; input=%s\n",
                    get_threads(), imbalanced ? "imbalanced" : "uniform");
        std::puts("method,samples,max_abs_error,relative_rms,max_error_over_tolerance,over_tolerance");
        bool passed = true;
        for (int method = 0; method < methods; ++method) {
            std::fill_n(c.get(), count, std::numeric_limits<float>::quiet_NaN());
            run(method);
            double max_error = 0.0, squared_error = 0.0, max_ratio = 0.0;
            int violations = 0;
            for (size_t i = 0; i < points.size(); ++i) {
                const auto [row, col] = points[i];
                const float value = c[static_cast<size_t>(col) * size + row];
                const double error = std::isfinite(value) ? std::abs(value - expected[i])
                                                          : std::numeric_limits<double>::infinity();
                if (error > tolerance[i])
                    ++violations;
                max_error = std::max(max_error, error);
                squared_error += error * error;
                max_ratio = std::max(max_ratio, error / tolerance[i]);
            }
            std::printf("%s,%zu,%.6g,%.6g,%.6g,%d\n", names[method], points.size(), max_error,
                        std::sqrt(squared_error / reference_norm_squared), max_ratio, violations);
            passed &= violations == 0;
            std::fflush(stdout);
        }
        if (imbalanced || !passed) {
            FreeLibrary(library);
            return passed ? 0 : 1;
        }
        constexpr int batches = 3;
        std::array<double, batches> samples[methods];
        for (int batch = 0; batch < batches; ++batch) {
            for (int order = 0; order < methods; ++order) {
                const int method = (batch + order) % methods;
                const auto start = Clock::now();
                run(method);
                samples[method][batch] = std::chrono::duration<double>(Clock::now() - start).count();
                std::printf("# batch %d %s %.6f s\n", batch + 1,
                            names[method], samples[method][batch]);
                std::fflush(stdout);
            }
        }
        std::puts("method,median_s,min_s,max_s");
        for (int method = 0; method < methods; ++method) {
            auto values = samples[method];
            std::sort(values.begin(), values.end());
            std::printf("%s,%.6f,%.6f,%.6f\n", names[method],
                        values[batches / 2], values.front(), values.back());
        }
        FreeLibrary(library);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
