#include "benchmark_support.hpp"
#include "xgemms.hpp"

#include <omp.h>
#include <cwchar>
#include <string_view>
#include <type_traits>

template <typename T>
using Blas = void (*)(int, int, int, int, int, int, T, const T*, int, const T*, int, T, T*, int);

static int integer(const wchar_t* arg, int minimum = 1) {
    wchar_t* end = nullptr;
    const auto value = std::wcstoll(arg, &end, 10);
    if (arg == end || *end || value < minimum || value > std::numeric_limits<int>::max())
        throw std::invalid_argument("Integer argument out of range");
    return static_cast<int>(value);
}

template <typename T, std::size_t... I>
constexpr auto kernels(std::index_sequence<I...>) {
    if constexpr (std::is_same_v<T, float>) return std::array{&sgemms<static_cast<int>(I)>...};
    else return std::array{&dgemms<static_cast<int>(I)>...};
}

template <typename T>
static void measure(const wchar_t* dll_path, int threads, int depth, int m, int n, int k, int samples,
                    std::wstring_view mode, int padding) {
    constexpr bool fp32 = std::is_same_v<T, float>;
    constexpr auto multiply = kernels<T>(std::make_index_sequence<9>{});
    if (depth >= static_cast<int>(multiply.size())) throw std::invalid_argument("Depth must be 0..8");
    const bool compare_affinity = mode == L"affinity-workspace";
    const bool use_workspace = mode == L"both-workspace" || compare_affinity;
    if (use_workspace && depth != 0) throw std::invalid_argument("Workspace comparison uses automatic depth");
    const auto mask = fastest_core_mask(threads);
    if (!SetProcessAffinityMask(GetCurrentProcess(), mask)) throw std::runtime_error("Cannot set affinity");
    std::vector<DWORD_PTR> worker_mask;
    if (mode == L"strassen" || compare_affinity)
        for (DWORD_PTR bits = mask; bits; bits &= bits - 1)
            worker_mask.push_back(bits & (~bits + 1));
    const auto prepare_team = [&](bool pin, bool set_affinity) {
        int team = 0;
        int affinity_ok = 1;
#pragma omp parallel reduction(&:affinity_ok)
        {
            if (set_affinity) {
                const unsigned worker = omp_get_thread_num();
                affinity_ok = !pin || worker < worker_mask.size();
                if (affinity_ok)
                    affinity_ok = SetThreadAffinityMask(GetCurrentThread(), pin ? worker_mask[worker] : mask) != 0;
            }
#pragma omp single
            team = omp_get_num_threads();
        }
        if (team != threads) throw std::runtime_error("OpenMP team size differs from request");
        if (!affinity_ok) throw std::runtime_error("Cannot set Strassen worker affinity");
    };
    if (mode != L"openblas") {
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        prepare_team(mode == L"strassen", mode == L"strassen");
    }
    Blas<T> blas = nullptr;
    if (mode != L"strassen") {
        const auto dll = LoadLibraryW(dll_path);
        if (!dll) throw std::runtime_error("Cannot load OpenBLAS DLL");
        const auto set = reinterpret_cast<void (*)(int)>(GetProcAddress(dll, "scipy_openblas_set_num_threads"));
        const auto get = reinterpret_cast<int (*)()>(GetProcAddress(dll, "scipy_openblas_get_num_threads"));
        const auto config = reinterpret_cast<const char* (*)()>(GetProcAddress(dll, "scipy_openblas_get_config"));
        blas = reinterpret_cast<Blas<T>>(GetProcAddress(dll, fp32 ? "scipy_cblas_sgemm" : "scipy_cblas_dgemm"));
        if (!set || !get || !blas) throw std::runtime_error("Expected SciPy OpenBLAS LP64 symbols");
        set(threads);
        if (get() != threads) throw std::runtime_error("OpenBLAS thread count differs from request");
        if (config) std::printf("# %s\n", config());
    }
    const int lda = m + padding, ldb = k + padding, ldc = m + padding;
    std::printf("# affinity=0x%llx threads=%d depth_cap=%d M=%d N=%d K=%d precision=%s lda=%d ldb=%d ldc=%d\n",
                static_cast<unsigned long long>(mask), threads, depth, m, n, k, fp32 ? "fp32" : "fp64", lda, ldb, ldc);
    auto a = allocate_matrix<T>(lda, k), b = allocate_matrix<T>(ldb, n), c = allocate_matrix<T>(ldc, n);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<T> random(-1, 1);
    const T guard = std::numeric_limits<T>::quiet_NaN();
    const auto initialize = [&](T* matrix, int rows, int cols, int ld) {
        for (int col = 0; col < cols; ++col) {
            T* dst = matrix + size_t(col) * ld;
            for (int row = 0; row < rows; ++row) dst[row] = random(rng);
            std::fill(dst + rows, dst + ld, guard);
        }
    };
    initialize(a.get(), m, k, lda);
    initialize(b.get(), k, n, ldb);
    struct Sample { int row, col; Reference dot{}; };
    std::vector<Sample> refs;
    for (int row : {0, (m - 1) / 2, m / 2, m - 1})
        for (int col : {0, (n - 1) / 2, n / 2, n - 1}) refs.push_back({row, col});
    while (refs.size() < 512)
        refs.push_back({static_cast<int>(rng() % m), static_cast<int>(rng() % n)});
    for (auto& ref : refs)
        for (int p = 0; p < k; ++p)
            ref.dot.add(a.get()[ref.row + size_t(p) * lda], b.get()[p + size_t(ref.col) * ldb]);
    std::conditional_t<fp32, sgemms_workspace, dgemms_workspace> workspace;
    const int methods = compare_affinity ? 3 : 2;
    std::array<std::vector<double>, 3> times;
    const char* names[]{"openblas", use_workspace ? "strassen_workspace" : "strassen", "strassen_pinned"};
    // One sample means exactly one multiply per method, including for 16384^3.
    for (int round = samples == 1 ? 1 : 0; round <= samples; ++round) {
        for (int slot = 0; slot < methods; ++slot) {
            const int method = (round + slot) % methods;
            if ((!method && mode == L"strassen") || (method && mode == L"openblas")) continue;
            std::fill_n(c.get(), size_t(ldc) * n, guard);
            if (compare_affinity) {
                if (method) prepare_team(method == 2, true);
                else if (!SetThreadAffinityMask(GetCurrentThread(), mask))
                    throw std::runtime_error("Cannot restore process affinity mask before OpenBLAS");
            }
            const auto start = Clock::now();
            if (!method)
                blas(102, 111, 111, m, n, k, 1, a.get(), lda, b.get(), ldb, 0, c.get(), ldc);
            else if (use_workspace)
                workspace.multiply(m, n, k, a.get(), lda, b.get(), ldb, c.get(), ldc);
            else
                multiply[depth](m, n, k, a.get(), lda, b.get(), ldb, c.get(), ldc);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            double max_error = 0;
            for (const auto& ref : refs) {
                const T actual = c.get()[ref.row + size_t(ref.col) * ldc];
                const double err = ref.dot.error(actual);
                if constexpr (fp32) {
                    if (!(err <= 2e-5 + 1e-5 * ref.dot.magnitude))
                        throw std::runtime_error("SGEMM reference check failed");
                } else {
                    ref.dot.check(actual, 256);
                }
                max_error = std::max(max_error, err);
            }
            if (padding)
                for (int col = 0; col < n; ++col) {
                    const T* dst = c.get() + size_t(col) * ldc;
                    if (!std::all_of(dst + m, dst + ldc, [](T value) { return std::isnan(value); }))
                        throw std::runtime_error("GEMM modified output padding");
                }
            if (round) times[method].push_back(ms);
            std::printf("sample,%s,%d,%.6f,%.7g\n", names[method], round, ms, max_error);
            std::fflush(stdout);
        }
    }
    for (int i = 0; i < methods; ++i) {
        auto& t = times[i];
        if (t.empty()) continue;
        std::sort(t.begin(), t.end());
        const double median = (t[(samples - 1) / 2] + t[samples / 2]) / 2;
        std::printf("median_ms,%s,%d,%d,%d,%d,%d,%d,%.6f\n", names[i], threads, m, n, k, depth, samples, median);
    }
}

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc < 7 || argc > 11)
            throw std::invalid_argument("Usage: benchmark_parallel OpenBLAS_DLL threads depth M N K "
                "[samples [both|both-workspace|affinity-workspace|strassen|openblas [s|d [padding]]]]; depth 0 selects automatic");
        const int threads = integer(argv[2]), depth = integer(argv[3], 0);
        const int m = integer(argv[4]), n = integer(argv[5]), k = integer(argv[6]);
        const int samples = argc >= 8 ? integer(argv[7]) : 5;
        const std::wstring_view mode = argc >= 9 ? argv[8] : L"both";
        if (mode != L"both" && mode != L"both-workspace" && mode != L"affinity-workspace" &&
            mode != L"strassen" && mode != L"openblas")
            throw std::invalid_argument("Unknown benchmark method");
        const std::wstring_view precision = argc >= 10 ? argv[9] : L"s";
        const int padding = argc == 11 ? integer(argv[10], 0) : 0;
        if (padding > std::numeric_limits<int>::max() - std::max(m, k))
            throw std::invalid_argument("Leading dimension is too large");
        if (precision == L"s") measure<float>(argv[1], threads, depth, m, n, k, samples, mode, padding);
        else if (precision == L"d") measure<double>(argv[1], threads, depth, m, n, k, samples, mode, padding);
        else throw std::invalid_argument("Precision must be s or d");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
