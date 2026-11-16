#include "benchmark_support.hpp"
#include "strassen_winograd.hpp"

#include <cstring>

void benchmark_leaf(int leaf_size, int ld) {
    const int size = 2 * leaf_size;
    auto a = allocate_matrix<float>(ld, size);
    auto b = allocate_matrix<float>(ld, size);
    auto c = allocate_matrix<float>(ld, size);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (int col = 0; col < size; ++col) {
        for (int row = 0; row < size; ++row) {
            a[static_cast<size_t>(col) * ld + row] = random(rng);
            b[static_cast<size_t>(col) * ld + row] = random(rng);
        }
    }

    const auto run = [&] {
        winograd_detail::leaf(size, size, size, a.get(), ld, b.get(), ld, c.get(), ld);
    };
    run();
    double max_error = 0.0;
    for (int col : {0, size / 4, size / 2, size - 1}) {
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
                throw std::runtime_error("Fused leaf reference check failed");
            max_error = std::max(max_error, error);
        }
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
    std::printf("%d,%d,%d,%d,%d,%.9f,%.9f,%.9f,%.4g\n", leaf_size, size, ld,
                batches, repeats, times[batches / 2], times.front(), times.back(), max_error);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    try {
        if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "reverse") != 0))
            throw std::runtime_error("Usage: benchmark_fused_leaf_stride [reverse]");
        pin_to_fastest_core();
        std::puts("# One full Winograd leaf: seven fused multi-input/output products; FP32 column-major, single thread");
        std::puts("# KC=8/PackedC for 256^3 products; KC=64/PackedC for 512^3 products");
        std::puts("leaf_size,parent_size,ld,batches,repeats,median_ms,min_ms,max_ms,max_sample_abs_error");
        for (int leaf_size : {256, 512}) {
            std::array<int, 3> strides{2 * leaf_size, 8192, 16384};
            if (argc == 2)
                std::reverse(strides.begin(), strides.end());
            for (int ld : strides)
                benchmark_leaf(leaf_size, ld);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
