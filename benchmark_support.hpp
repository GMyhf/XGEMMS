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

inline void pin_to_fastest_core() {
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

