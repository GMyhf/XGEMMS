#include "benchmark_support.hpp"
#include "strassen.hpp"

#include <omp.h>
#include <cwchar>
#include <string_view>

using Blas = void (*)(int, int, int, int, int, int, float, const float*, int, const float*, int,
                      float, float*, int);

static int positive(const wchar_t* arg) {
    wchar_t* end = nullptr;
    const auto value = std::wcstoll(arg, &end, 10);
    if (arg == end || *end || value < 1 || value > std::numeric_limits<int>::max())
        throw std::invalid_argument("Expected a positive integer");
    return static_cast<int>(value);
}

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc < 7 || argc > 9)
            throw std::invalid_argument("Usage: benchmark_parallel OpenBLAS_DLL threads depth M N K [samples [both|strassen|openblas]]");
        const int threads = positive(argv[2]), depth = positive(argv[3]);
        const int m = positive(argv[4]), n = positive(argv[5]), k = positive(argv[6]);
        const int samples = argc >= 8 ? positive(argv[7]) : 5;
        const std::wstring_view mode = argc == 9 ? argv[8] : L"both";
        if (mode != L"both" && mode != L"strassen" && mode != L"openblas")
            throw std::invalid_argument("Unknown benchmark method");
        const std::array multiply{&strassen<1>, &strassen<2>, &strassen<3>, &strassen<4>,
                                  &strassen<5>, &strassen<6>, &strassen<7>, &strassen<8>};
        if (depth > static_cast<int>(multiply.size())) throw std::invalid_argument("Depth must be 1..8");
        const auto mask = fastest_core_mask(threads);
        if (!SetProcessAffinityMask(GetCurrentProcess(), mask)) throw std::runtime_error("Cannot set affinity");
        if (mode != L"openblas") {
            omp_set_dynamic(0);
            omp_set_num_threads(threads);
            int team = 0;
#pragma omp parallel
            {
#pragma omp single
                team = omp_get_num_threads();
            }
            if (team != threads) throw std::runtime_error("OpenMP team size differs from request");
        }
        Blas blas = nullptr;
        if (mode != L"strassen") {
            const auto dll = LoadLibraryW(argv[1]);
            if (!dll) throw std::runtime_error("Cannot load OpenBLAS DLL");
            const auto set = reinterpret_cast<void (*)(int)>(GetProcAddress(dll, "scipy_openblas_set_num_threads"));
            const auto get = reinterpret_cast<int (*)()>(GetProcAddress(dll, "scipy_openblas_get_num_threads"));
            blas = reinterpret_cast<Blas>(GetProcAddress(dll, "scipy_cblas_sgemm"));
            if (!set || !get || !blas) throw std::runtime_error("Expected SciPy OpenBLAS LP64 symbols");
            set(threads);
            if (get() != threads) throw std::runtime_error("OpenBLAS thread count differs from request");
        }
        std::printf("# affinity=0x%llx threads=%d depth_cap=%d M=%d N=%d K=%d\n",
                    static_cast<unsigned long long>(mask), threads, depth, m, n, k);
        auto a = allocate_matrix<float>(m, k), b = allocate_matrix<float>(k, n), c = allocate_matrix<float>(m, n);
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> random(-1, 1);
        for (size_t i = 0; i < size_t(m) * k; ++i) a.get()[i] = random(rng);
        for (size_t i = 0; i < size_t(k) * n; ++i) b.get()[i] = random(rng);
        struct Sample { int row, col; double sum = 0, mag = 0; };
        std::vector<Sample> refs;
        for (int row : {0, (m - 1) / 2, m / 2, m - 1})
            for (int col : {0, (n - 1) / 2, n / 2, n - 1}) refs.push_back({row, col});
        while (refs.size() < 512)
            refs.push_back({static_cast<int>(rng() % m), static_cast<int>(rng() % n)});
        for (auto& ref : refs) {
            for (int p = 0; p < k; ++p) {
                const double term = double(a.get()[ref.row + size_t(p) * m]) * b.get()[p + size_t(ref.col) * k];
                ref.sum += term;
                ref.mag += std::abs(term);
            }
        }
        std::array<std::vector<double>, 2> times;
        const char* names[]{"openblas", "strassen"};
        // One sample means exactly one multiply per method, including for 16384^3.
        for (int round = samples == 1 ? 1 : 0; round <= samples; ++round) {
            for (int slot = 0; slot < 2; ++slot) {
                const int method = (round + slot) % 2;
                if ((!method && mode == L"strassen") || (method && mode == L"openblas")) continue;
                std::fill_n(c.get(), size_t(m) * n, std::numeric_limits<float>::quiet_NaN());
                const auto start = Clock::now();
                if (!method)
                    blas(102, 111, 111, m, n, k, 1, a.get(), m, b.get(), k, 0, c.get(), m);
                else
                    multiply[depth - 1](m, n, k, a.get(), m, b.get(), k, c.get(), m);
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                double max_error = 0;
                for (const auto& ref : refs) {
                    const double err = std::abs(c.get()[ref.row + size_t(ref.col) * m] - ref.sum);
                    if (!(err <= 2e-5 + 1e-5 * ref.mag)) throw std::runtime_error("FP64 reference check failed");
                    max_error = std::max(max_error, err);
                }
                if (round) times[method].push_back(ms);
                std::printf("sample,%s,%d,%.6f,%.7g\n", names[method], round, ms, max_error);
                std::fflush(stdout);
            }
        }
        for (int i = 0; i < 2; ++i) {
            auto& t = times[i];
            if (t.empty()) continue;
            std::sort(t.begin(), t.end());
            const double median = (t[(samples - 1) / 2] + t[samples / 2]) / 2;
            std::printf("median_ms,%s,%d,%d,%d,%d,%d,%d,%.6f\n", names[i], threads, m, n, k, depth, samples, median);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
