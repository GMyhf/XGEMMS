# xgemms

**xgemms = x GEMM Strassen**。前缀 `x` 表示单精度（`s`）或双精度（`d`），`GEMM` 指通用矩阵乘法，末尾的 `s` 代表 Strassen。

支持任意矩形和多线程，大型近方阵自动使用 Strassen。只需将 `xgemms.hpp` 和 `xgemms.cpp` 加入项目，使用 C++17、AVX2 和 FMA 编译，无需外部 BLAS。

## 用法

计算列主序的 `C = A × B`。A 为 M×K，B 为 K×N，C 为 M×N。主维度以元素为单位，C 不能与输入重叠。

```cpp
#include "xgemms.hpp"

int main() {
    constexpr int m = 2, n = 2, k = 3;
    float a[] = {1, 4, 2, 5, 3, 6};
    float b[] = {7, 9, 11, 8, 10, 12};
    float c[m * n];

    auto plan = xgemms::compile(xgemms::Shape<>{m, n, k}, 2);
    xgemms::RectWorkspace<float> ws;
    plan.execute(a, m, b, k, c, m, ws);

    return !(c[0] == 58 && c[1] == 139 && c[2] == 64 && c[3] == 154);
}
```

将示例保存为 `main.cpp`，在支持 AVX2 和 FMA 的平台上编译。

```sh
clang++ -O3 -std=c++17 -mavx2 -mfma -pthread main.cpp xgemms.cpp -o demo.exe
```

`compile` 的第二个参数是线程数，默认值为 1。相同尺寸可复用计划和工作区，每个并发调用需独立工作区。双精度时将数组和工作区的 `float` 换成 `double`。

方阵可用 `xgemms::compile(n, depth, workers)` 配合 `xgemms::WorkspaceFor<T>` 手动指定深度，要求 `n` 是 `2^depth` 的整数倍。递归越深，舍入误差可能越大。

## FP32 方阵性能

Intel Core Ultra 9 275HX，Windows，Clang 22.1.6。与相同核心、线程数的 OpenBLAS 0.3.30 交替运行，复用执行计划和工作区。8192 测四轮，其余测两轮，取耗时中位数。D 表示递归深度。

| 边长 | 核心 | 深度 | 相对 OpenBLAS | 等效 GFLOP/s | FMA 理论峰值 GFLOP/s | 等效吞吐 / 峰值 |
|---:|---|---|---:|---:|---:|---:|
| 8192 | 8P | D6 | 1.38× | 1,377 | 1,382.4 | 99.6% |
| 16384 | 1P | D7 | 1.82× | 267 | 172.8 | 154.5% |
| 16384 | 8P | D6 | 1.53× | 1,392 | 1,382.4 | 100.7% |
| 32768 | 8P | D8 | **1.85×** | 1,662 | 1,382.4 | 120.2% |
| 32768 | 8P+8E | D7 | 1.63× | **1,935** | 2,560.0 | 75.6% |

等效吞吐按经典 GEMM 的 `2N³ / 耗时` 折算。Strassen 每层用 7 次子矩阵乘法替代 8 次，因此等效吞吐可以高于硬件峰值，实际 FMA 吞吐仍受硬件限制。

理论峰值按每核每周期 [2 条 256 位 FMA](https://uops.info/html-instr/VFMADD231PS_YMM_YMM_YMM.html)（32 FLOP）和 [Intel 标称最高睿频](https://www.intel.com/content/www/us/en/products/sku/242293/intel-core-ultra-9-processor-275hx-36m-cache-up-to-5-40-ghz/specifications.html)（P 核 5.4 GHz，E 核 4.6 GHz）估算。多核同时持续运行时的频率通常更低。

## 许可证

xgemms 采用 [GNU LGPL v3.0](COPYING.LESSER)（`LGPL-3.0-only`）。其引用的 GPL v3.0 全文见 [COPYING](COPYING)。
