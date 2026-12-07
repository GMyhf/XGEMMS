# OpenBLAS 0.3.30 单线程 SGEMM 流水线

范围是本机 SciPy DLL 的 FP32 列主序 NN 路径，`alpha=1, beta=0`。下面把这一条路径的驱动、打包和微内核展成伪代码。矩阵坐标用 `A[行, 列]` 表示。

## 实测分派

Intel Core Ultra 9 275HX，固定到逻辑核 0，OpenBLAS 限制为一个线程。DLL 自报 `OpenBLAS 0.3.30 DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24`，`OPENBLAS_VERBOSE=2` 打印 `Core: Haswell`。上游同版本的 [Haswell 映射](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/kernel/x86_64/KERNEL.HASWELL#L32-L42) 将 SGEMM 指向 `sgemm_kernel_8x4_haswell_2.c`。

对 DLL 中执行 SGEMM 的线程采样，1024³ 和 4096³ 都命中 RVA `0x6b2f17`，1024³ 还命中 `0x6b36ff`。反汇编分别对上源码 16×6 的右半组和左半组：相同的 B 广播偏移、成对 FMA 和 `ymm4–ymm15` 累加器。32³ 也采到了同一片计算区。采样用于确认执行路径，下面的耗时来自另跑的 benchmark。

| 1024³，单线程 | 中位耗时 | GFLOP/s（按 2MNK） |
|---|---:|---:|
| OpenBLAS SGEMM | 14.759 ms | 145.502 |
| 本地 SGEMM | 23.590 ms | 91.036 |
| 本地一层 Winograd | 15.673 ms | 137.017 |

现有两个 benchmark 分别运行，输入生成和批内重复次数各自设定。这里的性能数字用来定位量级。Winograd 的 GFLOP/s 是等效值。

从仓库根目录用 PowerShell 复现采样，`$dll` 指向 benchmark 加载的 SciPy OpenBLAS DLL：

```powershell
clang++ -std=c++17 -O2 .openblas-reference/probe.cpp -o .openblas-reference/probe.exe
& ./.openblas-reference/probe.exe $dll
```

采样地址随运行变化。用 PE 的首选映像基址加上 `sample` 字段的 RVA，即可传给 `llvm-objdump -d --start-address=...` 查看附近指令。对于没有展开表记录的汇编，探针按 4 KiB 代码页归组。

## 展开的调用链

入口确定列主序 NN 和单线程，取得工作区，再进入 NN 驱动。工作区分成 A 和 B 面板，B 的起点按构建设置对齐。驱动先按 `beta` 处理 C 一次，再循环累加 K 段。

```text
C[:] = 0                                  # 此次 beta=0

对每个 N 宏块（宽度上限 R）：
  对每个 K 段（深度上限 Q，邻近尾部时把剩余量分得更均匀）：
    打包首个 A 行面板（高度由 P 和 M 尾部决定）：
      对每组 8 行，再对 K 段中的每个 p：
        依次存下 A 的这 8 个行元素

    对 N 宏块中的每个窄条（完整条宽 12，余下按 4 列或更窄切）：
      对窄条中的每组 4 列，再对 K 段中的每个 p：
        把 B[p, j+0..j+3] 交织存进缓冲
      用刚打包的 B 窄条计算首个 A 行面板，直接累加到对应的 C
      如果还有 A 行面板，保留这个 B 窄条，否则下一条覆盖它

    对剩余的 A 行面板：
      同样按 8 行一组打包 A
      遍历已打包的全部 B 窄条，直接累加到对应的 C
```

其中每次 12 列计算可按下面的等价分块理解。实际汇编在左右两个 6 列组之间交替，沿 M 每次推进 8 行，以 8 行的首尾计算闭合覆盖。这里把交错顺序归一化，保留了完整块的运算和数据布局。

```text
对 12 列里的两个 6 列组以及覆盖该组的各个行块：
  每个完整 16×6 块将 12 个 YMM 累加器清零
  对 K 段逐项累加（实际热循环按 8 个 K 位置展开）：
    从两个 8 行 A 微面板各加载一个向量
    从交织后的 B 面板取出该组的 6 个标量
    每广播一个 B 标量，就与两个 A 向量各做一次 FMA
  每列用两条向量把累加结果乘 alpha 加到 C
```

打包尾块按实际宽度保存，计算入口也有 8/4/2/1 列及窄行路径。汇编在 K 热循环中预取 A、B 和 C。上游 x86-64 Haswell 的 SGEMM 默认 P/Q 均为 320，R 按工作区预算计算。这里的 P/Q 是源码默认值，未读取 DLL 运行时的分块参数。

来源：[CBLAS 入口](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/interface/gemm.c#L625-L687) · [单线程驱动](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/driver/level3/level3.c#L213-L375) · [Haswell 参数](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/param.h#L1427-L1518) · [A 打包](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/kernel/generic/gemm_tcopy_8.c) · [B 打包](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/kernel/x86_64/sgemm_ncopy_4_skylakex.c#L53-L85) · [汇编微内核](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/kernel/x86_64/sgemm_kernel_8x4_haswell_2.c#L285-L413)。

## 和本地流水线的差异

| 阶段 | OpenBLAS Haswell | 本地 SGEMM | 本地多入多出 |
|---|---|---|---|
| 面板生命周期 | 首个 A 面板就绪后，B 按窄条边打包边算，后续 A 面板复用 B | `j → i → p`，B 直接从原矩阵读，A 在特定步长才打包 | 每个输出块按 K 段打包 B，同一段供多个 32 行 A 块复用 |
| B 布局 | 4 列一组，同一 K 位置的元素相邻 | 原列主序 | `packed_b[col * KC + p]`，每列的 K 连续 |
| K 热循环 | 16×6 主块，显式 K 展开及预取，alpha 放在写回 | 16×6 主块，源代码逐 K 迭代，alpha 在循环内 | 同一 16×6 算子，打包时完成 Strassen 输入块的加减 |
| 写回 | 入口处理 beta，随后各 K 段直接加到 C | 首段处理 beta，其余段累加 | M1、M4、M5 放在块内工作区。M7 的每个微块算完最后一段 K，就合成并写回对应的四个输出象限 |

本地实现见[普通 SGEMM](xgemms.cpp#L86)、[带输入和输出 GEAM 的 GEMM](xgemms.cpp#L338)、[Strassen 乘积的输入与写回公式](xgemms.cpp#L402)和 [16×6 微内核](xgemms.cpp#L17)。FP64 共用这套乘积循环，M7 完成后按列合成四个象限。

第一项值得独立实现和测量的是让**打包输出直接匹配微内核的消费顺序**。本地 B 可以先用 AVX 合成同一小段的若干列，再交织存入微面板，让 K 热循环从近邻地址读 B。随后再比较首个 A 行面板边打包 B 边计算的启动方式，以及增大 K 段是否能摊薄多输出写回。两者都可以用现有的 16×6 形状测试。
