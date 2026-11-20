#pragma once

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

inline DWORD_PTR fastest_core_mask(int count) {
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

    struct Core { unsigned logical, physical, efficiency; };
    std::vector<Core> cores;
    for (ULONG offset = 0; offset < bytes;) {
        const auto& entry = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(
            buffer.data() + offset);
        if (entry.Type == CpuSetInformation) {
            const auto& set = entry.CpuSet;
            if ((process_mask & (DWORD_PTR{1} << set.LogicalProcessorIndex)) &&
                (!set.Allocated || set.AllocatedToTargetProcess))
                cores.push_back({set.LogicalProcessorIndex, set.CoreIndex, set.EfficiencyClass});
        }
        offset += entry.Size;
    }
    std::stable_sort(cores.begin(), cores.end(), [](Core a, Core b) { return a.efficiency > b.efficiency; });
    DWORD_PTR selected = 0;
    int remaining = count;
    std::array<bool, 256> used{};
    for (const auto core : cores) {
        if (used[core.physical]) continue;
        used[core.physical] = true;
        selected |= DWORD_PTR{1} << core.logical;
        if (count == 1)
            std::printf("# logical_cpu=%u efficiency_class=%u\n", core.logical, core.efficiency);
        if (--remaining == 0) return selected;
    }
    throw std::runtime_error("Insufficient physical cores in process affinity");
}

inline void pin_to_fastest_core() {
    if (!SetThreadAffinityMask(GetCurrentThread(), fastest_core_mask(1)))
        throw std::runtime_error("Cannot pin benchmark thread");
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

