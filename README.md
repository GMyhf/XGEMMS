# xgemms

用 C++17、AVX2 和 FMA 实现的单精度与双精度矩阵乘法。支持任意矩形，大型近方阵自动使用多线程 Strassen。只需将 `xgemms.hpp` 和 `xgemms.cpp` 加入项目，无需外部 BLAS。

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
