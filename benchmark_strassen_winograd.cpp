#include "benchmark_support.hpp"
#include "strassen_winograd.hpp"

#ifndef WINOGRAD_DEPTH
#define WINOGRAD_DEPTH 1
#endif

constexpr int winograd_depth = WINOGRAD_DEPTH;
constexpr int dimension_multiple = 32 << winograd_depth;

void sgemm(char transa, char transb, int m, int n, int k, float alpha, float* A, int lda, float* B, int ldb,
           float beta, float* C, int ldc);

void benchmark(Shape shape) {
    const int m = shape.m, n = shape.n, k = shape.k;
    const size_t output_count = static_cast<size_t>(m) * n;
    auto a = allocate_matrix<float>(m, k);
    auto b = allocate_matrix<float>(k, n);
    auto c = allocate_matrix<float>(m, n);
    const auto run = [&](int method) {
        if (method == 0)
            sgemm('N', 'N', m, n, k, 1.0f, a.get(), m, b.get(), k, 0.0f, c.get(), m);
        else
            strassen_winograd<winograd_depth>(m, n, k, a.get(), m, b.get(), k, c.get(), m);
    };

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (size_t i = 0; i < static_cast<size_t>(m) * k; ++i)
        a[i] = random(rng);
    for (size_t i = 0; i < static_cast<size_t>(k) * n; ++i)
        b[i] = random(rng);

    std::vector<size_t> samples;
    if (output_count <= 8192) {
        for (size_t i = 0; i < output_count; ++i)
            samples.push_back(i);
    } else {
        for (int col : {0, n / 2 - 1, n / 2, n - 1})
            for (int row : {0, m / 2 - 1, m / 2, m - 1})
                samples.push_back(static_cast<size_t>(col) * m + row);
        while (samples.size() < 128)
            samples.push_back(rng() % output_count);
    }
    std::vector<double> expected(samples.size()), tolerance(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        const size_t row = samples[i] % m, col = samples[i] / m;
        double magnitude = 0.0;
        for (int depth = 0; depth < k; ++depth) {
            const double product = static_cast<double>(a[row + static_cast<size_t>(depth) * m]) * b[depth + col * k];
            expected[i] += product;
            magnitude += std::abs(product);
        }
        tolerance[i] = 2e-5 + 1e-5 * magnitude;
    }

    constexpr const char* methods[] = {"sgemm", "winograd"};
    double errors[2]{};
    for (int i = 0; i < 2; ++i) {
        std::fill_n(c.get(), output_count, std::numeric_limits<float>::quiet_NaN());
        run(i);
        for (size_t j = 0; j < samples.size(); ++j) {
            const double error = std::abs(c[samples[j]] - expected[j]);
            if (!(error <= tolerance[j])) {
                std::fprintf(stderr, "%s failed %dx%dx%d at (%zu,%zu), error=%g\n",
                             methods[i], m, n, k, samples[j] % m, samples[j] / m, error);
                throw std::runtime_error("Double precision reference check failed");
            }
            errors[i] = std::max(errors[i], error);
        }
    }

    const auto measure = [&](int index, int repeats) {
        const auto start = Clock::now();
        for (int rep = 0; rep < repeats; ++rep)
            run(index);
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
    };
    const double fastest = std::min(measure(0, 1), measure(1, 1));
    const int repeats = static_cast<int>(std::clamp(15.0 / fastest, 1.0, 12000.0));
    const int batches = std::max({m, n, k}) >= 4096 ? 5 : 7;
    std::array<double, 7> times[2];
    for (int batch = 0; batch < batches; ++batch) {
        const int first = batch % 2;
        times[first][batch] = measure(first, repeats);
        times[1 - first][batch] = measure(1 - first, repeats);
    }

    double baseline_ms = 0.0;
    for (int i = 0; i < 2; ++i) {
        auto& values = times[i];
        std::printf("# batch,%dx%dx%d,%s", m, n, k, methods[i]);
        for (int batch = 0; batch < batches; ++batch)
            std::printf(",%.9f", values[batch]);
        std::puts("");
        std::sort(values.begin(), values.begin() + batches);
        const double median = values[batches / 2];
        if (i == 0)
            baseline_ms = median;
        std::printf("%d,%d,%d,%s,%d,%d,%.9f,%.9f,%.9f,%.3f,%.4f,%zu,%.4g\n",
                    m, n, k, methods[i], batches, repeats,
                    median, values.front(), values[batches - 1], 2.0 * m * n * k / 1e6 / median,
                    baseline_ms / median, samples.size(), errors[i]);
    }
    std::fflush(stdout);
}

int parse_dimension(const wchar_t* text) {
    wchar_t* end;
    const long long value = std::wcstoll(text, &end, 10);
    if (end == text || *end || value <= 0 || value % dimension_multiple || value > std::numeric_limits<int>::max())
        throw std::runtime_error("M, N and K must be positive multiples of 32 * 2^Depth");
    return static_cast<int>(value);
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 1 && argc != 4) {
        std::fputs("Usage: benchmark_strassen_winograd [M N K]\n", stderr);
        return 1;
    }
    try {
        std::vector<Shape> shapes{{64,64,64}, {128,128,128}, {256,256,256}, {512,512,512},
                                  {1024,1024,1024}, {2048,2048,2048}, {2048,1024,1024}, {4096,4096,4096}};
        if (argc == 4)
            shapes = {{parse_dimension(argv[1]), parse_dimension(argv[2]), parse_dimension(argv[3])}};
        shapes.erase(std::remove_if(shapes.begin(), shapes.end(), [](Shape s) {
            return s.m % dimension_multiple || s.n % dimension_multiple || s.k % dimension_multiple;
        }), shapes.end());
        if (shapes.empty())
            throw std::runtime_error("Supply M, N and K for this Winograd depth");
        pin_to_fastest_core();
        std::printf("# FP32 column-major C=A*B, single thread; Winograd depth=%d\n", winograd_depth);
        std::puts("# Leaves use the generic fused kernel. Workspace allocation, packing and writeback are timed.");
        std::puts("# GFLOPS use the equivalent full SGEMM operation count 2*M*N*K");
        std::puts("m,n,k,method,batches,repeats,median_ms,min_ms,max_ms,effective_gflops,speedup_vs_sgemm,reference_points,max_sample_abs_error");
        for (const Shape shape : shapes)
            benchmark(shape);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
