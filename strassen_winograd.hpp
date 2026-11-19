#pragma once

#include "strassen.hpp"

// Compatibility entry point for callers using the original header and function name.
template <int Depth = 1>
void strassen_winograd(int m, int n, int k, const float* a, int lda, const float* b, int ldb,
                      float* c, int ldc) {
    strassen<Depth>(m, n, k, a, lda, b, ldb, c, ldc);
}
