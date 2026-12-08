// Copyright (C) 2026 Qianyv-Li8262
// SPDX-License-Identifier: LGPL-3.0-only

#pragma once

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xgemms {

enum class Op { copy, add, sub };

// A sigma is a non-owning, ordered sum of signed column-major views.
enum class Sign { plus, minus };

template<class T>
struct Term {
    const T* data;
    std::size_t ld;
    Sign sign = Sign::plus;
};

template<class T>
struct Cache {
    T* data;
    std::size_t ld;
    std::size_t prefix = 0;  // Zero saves the entire sum.
};

enum class Pack { direct, sum, cache };

// Keep the common X and X +/- Y operands inline, including in the DAG.
template<class T, Pack Mode = Pack::direct>
struct InputView {
    const T* x;
    std::size_t ldx;
    Op op = Op::copy;
    const T* y = nullptr;
    std::size_t ldy = 0;
};

template<class T>
struct InputView<T, Pack::sum> {
    const Term<T>* terms;
    std::size_t count;
};

template<class T>
struct InputView<T, Pack::cache> {
    const Term<T>* terms;
    std::size_t count;
    Cache<T> cache;
};

// The terms and matrices must outlive the call. A cache stores the sum of
// the first 'prefix' terms in ordinary column-major layout for later leaves.
template<class T>
inline auto sigma(const Term<T>* terms, std::size_t count) {
    if (!terms || !count) throw std::invalid_argument("empty sigma");
    return InputView<T, Pack::sum>{terms, count};
}

template<class T>
inline auto sigma(const Term<T>* terms, std::size_t count, Cache<T> cache) {
    if (!terms || !count) throw std::invalid_argument("empty sigma");
    return InputView<T, Pack::cache>{terms, count, cache};
}

template<class T, std::size_t K>
inline auto sigma(const Term<T> (&terms)[K]) {
    return sigma(terms, K);
}

template<class T, std::size_t K>
inline auto sigma(const Term<T> (&terms)[K], Cache<T> cache) {
    return sigma(terms, K, cache);
}

template<class T>
struct OutputView {
    T* data;
    std::size_t ld;
    Op op = Op::copy;
};

using Input = InputView<float>;
using Output = OutputView<float>;
using DInput = InputView<double>;
using DOutput = OutputView<double>;

// Shape<> carries runtime dimensions. Fixed squares have compile-time loop bounds.
template<int N = 0>
struct Shape {
    static_assert(N == 128 || N == 256 || N == 512 || N == 1024);
    static constexpr int m = N, n = N, k = N;
};

template<>
struct Shape<0> {
    int m, n, k;
};

template<int N>
inline constexpr Shape<N> square{};

// Column-major FP32 and FP64, strides in elements. Either input can be a sigma.
// A and B caches are M x K and K x N. All writable views must be disjoint
// from one another and from the inputs. Empty products do not write caches.
// Each disjoint output receives P, C+P or C-P for the same product P=A*B.
// Supply nonnegative sizes and valid views.
template<int N = 0, Pack A = Pack::direct, Pack B = Pack::direct>
void sgemms(Shape<N> size, InputView<float, A> a, InputView<float, B> b,
            std::initializer_list<Output> outputs);

template<int N = 0, Pack A = Pack::direct, Pack B = Pack::direct>
void dgemms(Shape<N> size, InputView<double, A> a, InputView<double, B> b,
            std::initializer_list<DOutput> outputs);

template<int N = 0, Pack A = Pack::direct, Pack B = Pack::direct>
inline void gemm(Shape<N> size, InputView<float, A> a, InputView<float, B> b,
                 std::initializer_list<Output> outputs) {
    sgemms(size, a, b, outputs);
}

template<int N = 0, Pack A = Pack::direct, Pack B = Pack::direct>
inline void gemm(Shape<N> size, InputView<double, A> a, InputView<double, B> b,
                 std::initializer_list<DOutput> outputs) {
    dgemms(size, a, b, outputs);
}

namespace dag {

constexpr int id(int value) { return value < 0 ? -value : value; }

// Signed quadrant numbers in row-major order (11, 12, 21, 22).
// M1 initializes C11/C22, M2 and M5 initialize C21 and C12.
struct Rule { int a, ax, b, bx, c, d; };
inline constexpr Rule rules[] = {
    {1,  4, 1,  4,  1,  4},  // M1
    {3,  4, 1,  0,  3, -4},  // M2
    {1,  2, 4,  0, -1,  2},  // M5
    {1,  0, 2, -4,  2,  4},  // M3
    {4,  0, 3, -1,  1,  3},  // M4
    {3, -1, 1,  2,  4,  0},  // M6
    {2, -4, 3,  4,  1,  0},  // M7
};

struct View {
    int base, stride;
    constexpr int at(int i, int j) const { return base + i * stride + j; }
    constexpr View quadrant(int q, int h) const {
        return {at((q - 1) / 2 * h, (q - 1) % 2 * h), stride};
    }
    constexpr int term(int q) const {
        if (!q) return 0;
        const int tile = quadrant(id(q), 1).base;
        return q < 0 ? -tile : tile;
    }
};

enum Kind { Sum, Gemm, Merge, Folded, WinA, WinB, WinFirst, WinMiddle, WinLast };
struct Task {
    Kind kind;
    int src[4], dst[2];
    int deps[6]{}, count = 0;
    bool init[2]{};
    int packing = 0;

    constexpr void depend(int task) {
        for (int i = 0; i < count; ++i)
            if (deps[i] == task) return;
        deps[count++] = task;
    }
};

// Time in abstract units. A tile transfer costs 1, a leaf GEMM costs 32
// including fused input and output. No shared bandwidth limit or queue cost.
constexpr int gemm_cost = 32;
constexpr int cost(const Task& op) {
    if (op.kind == Folded) return 0;
    if (op.kind == Gemm) return gemm_cost;
    if (op.kind == WinMiddle) return 6;
    return op.src[2] ? 5 : 3;
}

struct Program {
    int area;
    int pc = 0, next;
    std::vector<Task> code;
    std::vector<int> product_end, boundary, work;
    std::vector<std::pair<int, int>> groups;  // (first PC, product) just above the leaves.
    std::vector<int> writer;
    std::vector<bool> read;

    explicit Program(int grid, bool compact_order = false, int levels = 0) {
        if (levels < 0 || levels >= 31 || (1 << levels) > grid)
            throw std::invalid_argument("invalid Winograd depth");
        // Count from the leaves upwards. The outer 'levels' use Winograd.
        const int bottom = grid >> levels;
        std::int64_t tasks = grid == 1 ? 1 : bottom == 1 ? 11 : 7;
        std::int64_t temps = grid > 1 && bottom == 1 ? 10 : 0;
        for (int h = 2; h < grid; h *= 2) {
            tasks = 7 * tasks + (h >= bottom ? 9LL : 14LL) * h * h;
            temps = 7 * temps + 17LL * h * h;
            if (tasks * gemm_cost > std::numeric_limits<int>::max())
                throw std::length_error("DAG cost exceeds the instruction index range");
        }
        area = grid * grid;
        next = 3 * area + 1;
        code.resize(tasks);
        product_end.resize(tasks);
        boundary.resize(tasks);
        work.resize(tasks + 1);
        writer.resize(next + temps);
        read.resize(next + temps);

        // M1 M2 M6 M3 finish C22. M5 closes C12, then M7 M4 close C11/C21.
        // The reduction loop still reads products in the original arithmetic order.
        constexpr int standard[] = {0, 1, 2, 3, 4, 5, 6};
        constexpr int compact[]  = {0, 1, 5, 3, 2, 6, 4};
        winograd({1,grid}, {area+1,grid}, {2*area+1,grid}, grid, levels, compact_order ? compact : standard);
        if (pc != tasks || next != static_cast<int>(writer.size()))
            throw std::logic_error("invalid DAG size");
        for (int i = 0; i < pc; ++i) work[i+1] = work[i] + cost(code[i]);
    }

    View allocate(int h) {
        next += h * h;
        return {next - h * h, h};
    }

    void emit(Task op) {
        for (int input : op.src) {
            const int t = id(input);
            if (!t || t <= 2 * area) continue;
            if (!writer[t]) throw std::logic_error("read before initialization");
            op.depend(writer[t] - 1);
            read[t] = true;
        }
        for (int i = 0; i < 2 && op.dst[i]; ++i) {
            const int t = id(op.dst[i]);
            if (t <= 2 * area || read[t]) throw std::logic_error("write after publication");
            op.init[i] = !writer[t];
            if (writer[t]) op.depend(writer[t] - 1);
            else if (op.dst[i] < 0) throw std::logic_error("negative first write");
            writer[t] = pc + 1;
        }
        code[pc++] = op;
    }

    View operand(View input, int x, int y, int h) {
        const View left = input.quadrant(x, h);
        if (!y) return left;
        const View right = input.quadrant(id(y), h);
        const View result = allocate(h);
        for (int i = 0; i < h; ++i)
            for (int j = 0; j < h; ++j)
                emit({Sum, {left.at(i,j), (y < 0 ? -1 : 1) * right.at(i,j)}, {result.at(i,j)}});
        return result;
    }

    // Strassen-Winograd uses eight input sums and seven output sums.
    // Each paired instruction produces two tiles while its common input is hot.
    void winograd(View a, View b, View c, int n, int levels, const int (&order)[7]) {
        if (!levels) {
            expand(a, b, c, n, order);
            return;
        }
        const int h = n / 2;
        const View a11 = a.quadrant(1,h), a12 = a.quadrant(2,h);
        const View a21 = a.quadrant(3,h), a22 = a.quadrant(4,h);
        const View b11 = b.quadrant(1,h), b12 = b.quadrant(2,h);
        const View b21 = b.quadrant(3,h), b22 = b.quadrant(4,h);
        const View c11 = c.quadrant(1,h), c12 = c.quadrant(2,h);
        const View c21 = c.quadrant(3,h), c22 = c.quadrant(4,h);

        auto pair = [&](Kind kind, View dst, View other, View x, View y, View z, View w = {}) {
            for (int i = 0; i < h; ++i)
                for (int j = 0; j < h; ++j)
                    emit({kind, {x.at(i,j), y.at(i,j), z.at(i,j), w.base ? w.at(i,j) : 0},
                                {dst.at(i,j), other.at(i,j)}});
        };
        const View s1 = allocate(h), s2 = allocate(h), t1 = allocate(h), t2 = allocate(h);
        pair(WinA, s1, s2, a21, a22, a11);  // S1 = A21+A22, S2 = S1-A11
        pair(WinB, t1, t2, b12, b11, b22);  // T1 = B12-B11, T2 = B22-T1

        const View u2 = allocate(h), u3 = allocate(h);
        const View p3 = allocate(h), p4 = allocate(h), p5 = allocate(h), p7 = allocate(h);
        if (h == 1) {
            // P1 initializes C11 and U2. Fold P2, P6 and the four private
            // input differences into the leaf calls, keeping S1/S2/T1/T2 shared.
            emit({Gemm, {a11.base, 0, b11.base, 0}, {c11.base, u2.base}});
            emit({Gemm, {a12.base, 0, b21.base, 0}, {c11.base}});
            emit({Gemm, {s1.base, 0, t1.base, 0}, {p5.base}});
            emit({Gemm, {s2.base, 0, t2.base, 0}, {u2.base}});
            emit({Gemm, {a12.base, -s2.base, b22.base, 0}, {p3.base}});
            emit({Gemm, {a11.base, -a21.base, b22.base, -b12.base}, {p7.base}});
            emit({Gemm, {a22.base, 0, t2.base, -b21.base}, {p4.base}});
        } else {
            auto sub = [&](View x, View y) {
                const View dst = allocate(h);
                for (int i = 0; i < h; ++i)
                    for (int j = 0; j < h; ++j)
                        emit({Sum, {x.at(i,j), -y.at(i,j)}, {dst.at(i,j)}});
                return dst;
            };
            const View p1 = allocate(h), p2 = allocate(h), p6 = allocate(h);
            winograd(a11, b11, p1, h, levels-1, order);
            winograd(a12, b21, p2, h, levels-1, order);
            winograd(s1, t1, p5, h, levels-1, order);
            winograd(s2, t2, p6, h, levels-1, order);
            pair(WinFirst, c11, u2, p1, p2, p6);    // C11 = P1+P2, U2 = P1+P6
            winograd(sub(a12,s2), b22, p3, h, levels-1, order);
            const View s3 = sub(a11,a21), t3 = sub(b22,b12);
            winograd(s3, t3, p7, h, levels-1, order);
            winograd(a22, sub(t2,b21), p4, h, levels-1, order);
        }
        pair(WinMiddle, u3, c12, u2, p7, p5, p3);  // U3 = U2+P7, C12 = (U2+P5)+P3
        pair(WinLast, c21, c22, u3, p4, p5);       // C21 = U3-P4, C22 = U3+P5
    }

    void expand(View a, View b, View c, int n, const int (&order)[7]) {
        if (n == 1) {
            emit({Gemm, {a.base, 0, b.base, 0}, {c.base}});
            return;
        }
        if (n == 2) {
            for (auto r : rules)
                emit({Gemm, {a.term(r.a), a.term(r.ax), b.term(r.b), b.term(r.bx)},
                            {c.term(r.c), c.term(r.d)}});
            return;
        }
        const int h = n / 2;
        View products[7]{};
        for (int p : order) {
            const auto r = rules[p];
            const int start = pc;
            boundary[start] = h;
            if (h == 2) groups.emplace_back(start, p);
            const auto lhs = operand(a, r.a, r.ax, h);
            const auto rhs = operand(b, r.b, r.bx, h);
            products[p] = allocate(h);
            expand(lhs, rhs, products[p], h, order);
            product_end[start] = pc;
        }
        boundary[pc] = -h;
        // Derive every reduction from the same signed output list as the leaves.
        for (int q = 1; q <= 4; ++q) {
            const View dst = c.quadrant(q, h);
            for (int i = 0; i < h; ++i) {
                for (int j = 0; j < h; ++j) {
                    Task op{Merge, {}, {dst.at(i,j)}};
                    int count = 0;
                    for (int p = 0; p < 7; ++p) {
                        const auto r = rules[p];
                        if (id(r.c) != q && id(r.d) != q) continue;
                        const int sign = r.c == -q || r.d == -q ? -1 : 1;
                        op.src[count++] = sign * products[p].at(i,j);
                    }
                    emit(op);
                }
            }
        }
    }
};

// A 343-leaf subtree plus its preparations and reductions fits this cap.
// The wave budget and tail rule below can still split it for load balance.
constexpr int serial_limit = 600 * gemm_cost;
using Partition = std::vector<int>;

inline Partition contract(const Program& graph, int workers, int cap = serial_limit) {
    const auto& work = graph.work;
    const int tasks = graph.pc;
    // Keep several waves available. Near the DFS tail expose smaller forks.
    // The floor fits one fused leaf group even when little work remains.
    constexpr int waves = 6;
    constexpr int min_work = 8 * gemm_cost;
    constexpr int min_batch = gemm_cost / 4; // Average MERGE costs four units.
    constexpr int max_batch = min_work / 4;
    const int limit = std::min(cap, work[tasks] / workers / waves);
    Partition result;
    for (int i = 0; i < tasks;) {
        const int left = work[tasks] - work[i];
        const auto budget = std::max<std::int64_t>(min_work, std::min<std::int64_t>(limit, 2LL * left / workers));
        const int end = graph.product_end[i];
        if (end && work[end] - work[i] <= budget) {
            i = end; // Serialize every nested branch through its join.
        } else {
            // A large fork stays open. Batch only its preparation or reduction
            // tiles, keeping the last reductions small enough to share.
            int batch = max_batch;
            if (graph.code[i].kind == Merge) {
                batch = min_batch;
                while (2 * batch <= max_batch && 2LL * batch * 4 * waves * workers <= left)
                    batch *= 2;
            }
            const int stop = std::min(tasks, i + batch);
            ++i;
            while (i < stop && !graph.boundary[i]) ++i;
        }
        result.push_back(i);
    }
    return result;
}

struct Stream {
    int first = 0, end = 0;
    std::vector<int> deps, users;
    std::vector<int> acquire, release;
    int work = 0, level = 0, finish = 0;
};

struct Streams {
    std::vector<Stream> list;
    std::vector<int> owner;
    int span = 0, edges = 0;

    Streams(const Program& graph, const Partition& cuts) : list(cuts.size()), owner(graph.pc) {
        // A contiguous topological interval cannot introduce a cycle.
        // Collapse all edges between a pair of streams into one notification.
        std::vector<int> seen(cuts.size(), -1);
        for (int s = 0; s < static_cast<int>(cuts.size()); ++s) {
            auto& stream = list[s];
            stream.first = s ? cuts[s-1] : 0;
            stream.end = cuts[s];
            for (int i = stream.first; i < stream.end; ++i) {
                owner[i] = s;
                const auto& op = graph.code[i];
                stream.work += cost(op);
                for (int j = 0; j < op.count; ++j) {
                    const int parent = owner[op.deps[j]];
                    if (parent == s || seen[parent] == s) continue;
                    seen[parent] = s;
                    auto& pred = list[parent];
                    pred.users.push_back(s);
                    stream.deps.push_back(parent);
                    stream.level = std::max(stream.level, pred.level + 1);
                    stream.finish = std::max(stream.finish, pred.finish);
                    ++edges;
                }
            }
            stream.finish += stream.work;
            span = std::max(span, stream.finish);
        }
    }
};

// One bit per preparation SUM in emission order (four A tiles, then
// four B tiles, omitting the side which has no SUM). A zero bit keeps it.
struct Choice {
    unsigned expand = 0, cache = 0;
};

using Schedule = std::array<Choice, 7>;

inline void validate(const Schedule& schedule) {
    for (int p = 0; p < 7; ++p) {
        const auto [expand, cache] = schedule[p];
        const unsigned valid = rules[p].ax && rules[p].bx ? 0xffu : 0x0fu;
        if (((expand | cache) & ~valid) || (expand & cache))
            throw std::invalid_argument("invalid fusion mask");
        // M1 is the first reader of both diagonal tiles on each side.
        if ((cache & 0x09u) == 0x09u || (cache & 0x90u) == 0x90u)
            throw std::invalid_argument("conflicting cache prefixes");
    }
}

// First two terms stay in Task::src. A cached prefix is an extra output
// of the first GEMM that consumes the corresponding SUM.
struct Packing {
    int tail[4]{}, save[2]{};
};

inline void fuse(Program& graph, const Streams& streams, const Schedule& schedule,
                 std::vector<Packing>& packing) {
    validate(schedule);
    for (auto [first, product] : graph.groups) {
        const auto [expand, cache] = schedule[product];
        if (!(expand | cache)) continue;

        const int end = graph.product_end[first], begin = end - 7;
        // Never move a read or write across a stream boundary. Keep the
        // original PC numbering, so cuts and inter-stream edges stay valid.
        if (streams.owner[first] != streams.owner[end - 1]) continue;

        unsigned pending = cache;
        for (int pc = begin; pc < end; ++pc) {
            auto& op = graph.code[pc];
            Packing extra;
            for (int side = 0; side < 2; ++side) {
                int* input = op.src + 2 * side;
                int terms[4]{}, count = 0;
                for (int t : {input[0], input[1]}) {
                    if (!t) continue;
                    const int from = graph.writer[id(t)] - 1;
                    const unsigned bit = from >= first && from < begin ? 1u << (from - first) : 0;
                    if (!((expand | pending) & bit)) {
                        terms[count++] = t;
                        continue;
                    }

                    auto& sum = graph.code[from];
                    sum.kind = Folded;
                    if (pending & bit) {
                        // Only one positive prefix can be published per side.
                        pending &= ~bit;
                        extra.save[side] = t;
                        std::copy_backward(terms, terms + count, terms + count + 2);
                        terms[0] = sum.src[0];
                        terms[1] = sum.src[1];
                        count += 2;
                    } else {
                        terms[count++] = t < 0 ? -sum.src[0] : sum.src[0];
                        terms[count++] = t < 0 ? -sum.src[1] : sum.src[1];
                    }
                }
                input[0] = terms[0];
                input[1] = terms[1];
                extra.tail[2 * side] = terms[2];
                extra.tail[2 * side + 1] = terms[3];
            }
            if (extra.tail[0] || extra.tail[2] || extra.save[0] || extra.save[1]) {
                packing.push_back(extra);
                op.packing = static_cast<int>(packing.size());
            }
        }
    }
}

// Keep the leaf order. Reduce each output as soon as its last input is ready,
// then work backwards to put each input sum just before its first use.
// Clamp anchors to the owning stream so cross-stream edges stay valid.
// Folded SUMs keep their original dependency edges through this pass.
inline void localize(std::vector<Task>& code, const std::vector<Stream>& streams) {
    const int n = static_cast<int>(code.size());
    const auto input_sum = [](Kind k) {
        return k == Sum || k == Folded || k == WinA || k == WinB;
    };
    std::vector<int> anchor(n);
    for (const auto& stream : streams) {
        for (int pc = stream.first; pc < stream.end; ++pc) {
            const auto& op = code[pc];
            // Shared sum chains may be sunk past another reader with a higher
            // original PC. Compare scheduled positions, not the original PCs.
            anchor[pc] = input_sum(op.kind) ? stream.end - 1 : pc;
            if (op.kind != Merge && op.kind != WinFirst && op.kind != WinMiddle && op.kind != WinLast) continue;
            anchor[pc] = stream.first;
            for (int i = 0; i < op.count; ++i)
                anchor[pc] = std::max(anchor[pc], anchor[op.deps[i]]);
        }
    }
    for (int pc = n - 1; pc >= 0; --pc) {
        const auto& op = code[pc];
        for (int i = 0; i < op.count; ++i) {
            const int from = op.deps[i];
            if (input_sum(code[from].kind))
                anchor[from] = std::min(anchor[from], anchor[pc]);
        }
    }

    // A stable counting sort keeps producers before consumers at equal times.
    std::vector<int> pos(n + 1);
    for (int t : anchor) ++pos[t + 1];
    for (int i = 0; i < n; ++i) pos[i+1] += pos[i];
    for (int& t : anchor) t = pos[t]++;
    std::vector<Task> ordered(n);
    for (int pc = 0; pc < n; ++pc) {
        auto& op = ordered[anchor[pc]];
        op = code[pc];
        for (int i = 0; i < op.count; ++i) op.deps[i] = anchor[op.deps[i]];
    }
    code.swap(ordered);
}

template<class T>
struct Tile {
    const T* src = nullptr;
    T* dst = nullptr;
    std::size_t ld = 0;
};

template<int N, class T>
void geam(Shape<N> shape, const Task& op, const Tile<T>* tiles);

} // namespace dag

// Keep one workspace per concurrent execution. Its buffers survive repeated calls.
template<class T>
struct WorkspaceFor {
    int leaf = 0;
    std::vector<std::unique_ptr<T[]>> blocks;
};

using Workspace = WorkspaceFor<float>;
using DWorkspace = WorkspaceFor<double>;

struct Plan {
    int n, leaf, workers;
    std::vector<dag::Task> code;
    std::vector<dag::Stream> streams;
    std::vector<int> uses;
    std::vector<dag::Packing> packing;

    // Column-major C = A * B. C must be disjoint from both inputs.
    template<class T>
    void execute(const T* a, std::size_t lda, const T* b, std::size_t ldb,
                 T* c, std::size_t ldc, WorkspaceFor<T>& scratch) const;

    // The offline tuner replays one stream against its own tile bindings.
    template<int N, class T>
    void run_stream(Shape<N> shape, const dag::Stream& stream,
                    const std::vector<dag::Tile<T>>& tiles) const;
};

// Compile once for a square of side n. Matrix addresses and strides are bound
// by execute(). Depth zero is a single GEMM, depth one is seven fused GEMMs.
// An offline optimizer can supply exclusive stream ends in DFS instruction order.
inline Plan compile(int n, int depth, int workers = 1, dag::Partition cuts = {},
                    const dag::Schedule& schedule = {}, int winograd_levels = 0) {
    if (n <= 0 || workers <= 0 || depth < 0 || depth >= 31 || n % (1 << depth))
        throw std::invalid_argument("expected positive workers and n divisible by 2^depth");

    const int grid = 1 << depth;
    const bool automatic = cuts.empty() && depth >= 2;
    if (winograd_levels && (workers != 1 || !cuts.empty()))
        throw std::invalid_argument("Winograd requires automatic single-thread scheduling");
    dag::Program graph(grid, automatic, winograd_levels);
    if ((automatic && workers == 1) || winograd_levels) cuts.push_back(graph.pc);
    else if (cuts.empty()) cuts = dag::contract(graph, workers);
    int first = 0;
    for (int end : cuts) {
        if (end <= first || end > graph.pc) throw std::invalid_argument("invalid stream boundary");
        first = end;
    }
    if (first != graph.pc) throw std::invalid_argument("incomplete stream partition");
    dag::Streams streams(graph, cuts);
    std::vector<dag::Packing> packing;
    dag::fuse(graph, streams, schedule, packing);
    Plan plan{n, n / grid, workers, std::move(graph.code), std::move(streams.list),
              std::vector<int>(graph.next), std::move(packing)};

    if (automatic) dag::localize(plan.code, plan.streams);

    // Within one stream, reuse a tile after its final read. A tile shared
    // by streams stays live until all of them have actually finished.
    const int temporary = 3 * graph.area + 1;
    std::vector<int> last(graph.next, -1), slot(graph.next), seen(graph.next, -1);
    for (int pc = 0; pc < graph.pc; ++pc) {
        const auto& op = plan.code[pc];
        if (op.kind == dag::Folded) continue;
        for (int t : op.src) last[dag::id(t)] = pc;
        if (op.packing)
            for (int t : plan.packing[op.packing - 1].tail) last[dag::id(t)] = pc;
    }

    std::vector<int> available;
    for (int s = 0; s < static_cast<int>(plan.streams.size()); ++s) {
        auto& stream = plan.streams[s];
        available.clear();
        auto bind = [&](int& operand) {
            const int t = dag::id(operand);
            if (t < temporary) return;
            if (!slot[t]) {
                if (available.empty()) {
                    slot[t] = t;
                    stream.acquire.push_back(t);
                } else {
                    slot[t] = available.back();
                    available.pop_back();
                }
            }
            const int r = slot[t];
            operand = operand < 0 ? -r : r;
            if (seen[r] != s) {
                seen[r] = s;
                ++plan.uses[r];
                stream.release.push_back(r);
            }
        };

        for (int pc = stream.first; pc < stream.end; ++pc) {
            auto& op = plan.code[pc];
            if (op.kind == dag::Folded) continue;
            // Reserve destinations before retiring inputs of this instruction.
            for (int& t : op.dst) bind(t);
            auto* extra = op.packing ? &plan.packing[op.packing - 1] : nullptr;
            if (extra)
                for (int& t : extra->save) bind(t);
            auto use = [&](int& input) {
                const int t = dag::id(input);
                bind(input);
                if (t >= temporary && last[t] == pc && plan.uses[slot[t]] == 1) {
                    available.push_back(slot[t]);
                    last[t] = -1;
                }
            };
            for (int& t : op.src) use(t);
            if (extra)
                for (int& t : extra->tail) use(t);
        }
    }
    return plan;
}

// Use Winograd for the outer levels and fused classical Strassen below.
inline Plan compile_winograd(int n, int depth, int levels) {
    return compile(n, depth, 1, {}, {}, levels);
}

inline Plan compile_winograd(int n, int depth) {
    return compile_winograd(n, depth, depth);
}

template<int N, class T>
inline void Plan::run_stream(Shape<N> shape, const dag::Stream& stream,
                             const std::vector<dag::Tile<T>>& tiles) const {
    auto input = [&](int x, int y) {
        const auto& a = tiles[x];
        const auto& b = tiles[dag::id(y)];
        const Op op = y == 0 ? Op::copy : (y > 0 ? Op::add : Op::sub);
        return InputView<T>{a.src, a.ld, op, b.src, b.ld};
    };
    auto output = [&](int t, bool init) {
        const auto& c = tiles[dag::id(t)];
        const Op op = init ? Op::copy : (t > 0 ? Op::add : Op::sub);
        return OutputView<T>{c.dst, c.ld, op};
    };

    for (int pc = stream.first; pc < stream.end; ++pc) {
        const auto& op = code[pc];
        if (op.kind != dag::Gemm) {
            if (op.kind != dag::Folded) dag::geam(shape, op, tiles.data());
            continue;
        }

        const auto a = input(op.src[0], op.src[1]);
        const auto b = input(op.src[2], op.src[3]);
        const auto c = output(op.dst[0], op.init[0]);
        auto run = [&](auto lhs, auto rhs) {
            if (op.dst[1]) gemm(shape, lhs, rhs, {c, output(op.dst[1], op.init[1])});
            else gemm(shape, lhs, rhs, {c});
        };
        if (!op.packing) {
            run(a, b);
            continue;
        }

        const auto& extra = packing[op.packing - 1];
        Term<T> terms[2][4];
        int count[2]{};
        for (int side = 0; side < 2; ++side) {
            const int i = 2 * side;
            if (!extra.tail[i] && !extra.save[side]) continue;
            for (int t : {op.src[i], op.src[i + 1], extra.tail[i], extra.tail[i + 1]}) {
                if (!t) continue;
                const auto& tile = tiles[dag::id(t)];
                terms[side][count[side]++] = {tile.src, tile.ld, t < 0 ? Sign::minus : Sign::plus};
            }
        }
        auto cached = [&](int side) {
            const auto& tile = tiles[extra.save[side]];
            return sigma(terms[side], count[side], {tile.dst, tile.ld, 2});
        };
        auto with_b = [&](auto lhs) {
            if (extra.save[1]) run(lhs, cached(1));
            else if (count[1]) run(lhs, sigma(terms[1], count[1]));
            else run(lhs, b);
        };
        if (extra.save[0]) with_b(cached(0));
        else if (count[0]) with_b(sigma(terms[0], count[0]));
        else with_b(a);
    }
}

template<class T>
inline void Plan::execute(const T* a, std::size_t lda, const T* b, std::size_t ldb,
                          T* c, std::size_t ldc, WorkspaceFor<T>& scratch) const {
    if (!a || !b || !c || std::min({lda, ldb, ldc}) < static_cast<std::size_t>(n))
        throw std::invalid_argument("invalid matrix pointer or leading dimension");

    const int grid = n / leaf, area = grid * grid;
    std::vector<dag::Tile<T>> tiles(uses.size());
    for (int i = 0; i < grid; ++i) {
        for (int j = 0; j < grid; ++j) {
            // Logical tile IDs are row-major. Each physical matrix is column-major.
            const int t = 1 + i * grid + j;
            tiles[t] = {a + (i + j * lda) * leaf, nullptr, lda};
            tiles[area + t] = {b + (i + j * ldb) * leaf, nullptr, ldb};
            T* out = c + (i + j * ldc) * leaf;
            tiles[2 * area + t] = {out, out, ldc};
        }
    }

    if (scratch.leaf != leaf) {
        scratch.blocks.clear();
        scratch.leaf = leaf;
    }
    std::vector<T*> free;
    for (const auto& block : scratch.blocks) free.push_back(block.get());
    auto remaining = uses;
    int unfinished = static_cast<int>(streams.size());
    std::vector<int> pending(unfinished);
    std::priority_queue<int, std::vector<int>, std::greater<int>> ready;
    for (int s = 0; s < unfinished; ++s) {
        pending[s] = static_cast<int>(streams[s].deps.size());
        if (!pending[s]) ready.push(s);
    }

    std::mutex mutex;
    std::condition_variable changed;
    std::exception_ptr failure;
    auto worker = [&] {
        try {
            std::unique_lock<std::mutex> lock(mutex);
            while (true) {
                changed.wait(lock, [&] { return failure || !unfinished || !ready.empty(); });
                if (failure || !unfinished) return;
                const auto& stream = streams[ready.top()];
                ready.pop();
                for (int t : stream.acquire) {
                    if (free.empty()) {
                        // Leave room to align the first element to a cache line.
                        std::unique_ptr<T[]> block(new T[std::size_t(leaf) * leaf + 63 / sizeof(T)]);
                        scratch.blocks.push_back(std::move(block));
                        free.push_back(scratch.blocks.back().get());
                    }
                    T* p = free.back();
                    free.pop_back();
                    const auto offset = -reinterpret_cast<std::uintptr_t>(p) & 63u;
                    p += offset / sizeof(T);
                    tiles[t] = {p, p, std::size_t(leaf)};
                }

                lock.unlock();
                switch (leaf) {
                    case 128:  run_stream(square<128>, stream, tiles); break;
                    case 256:  run_stream(square<256>, stream, tiles); break;
                    case 512:  run_stream(square<512>, stream, tiles); break;
                    case 1024: run_stream(square<1024>, stream, tiles); break;
                    default:   run_stream(Shape<>{leaf, leaf, leaf}, stream, tiles);
                }
                lock.lock();

                for (int t : stream.release)
                    if (--remaining[t] == 0) free.push_back(tiles[t].dst);
                for (int user : stream.users)
                    if (--pending[user] == 0) ready.push(user);
                --unfinished;
                changed.notify_all();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            if (!failure) failure = std::current_exception();
            changed.notify_all();
        }
    };

    // The caller also executes streams. Join every started thread on failure.
    const int count = std::min(workers, unfinished);
    std::vector<std::thread> threads;
    threads.reserve(count - 1);
    try {
        for (int i = 1; i < count; ++i) threads.emplace_back(worker);
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex);
        failure = std::current_exception();
        changed.notify_all();
    }
    worker();
    for (auto& thread : threads) thread.join();
    if (failure) std::rethrow_exception(failure);
}

// Keep a small team for repeated rectangular calls. The caller owns lane 0.
// As with WorkspaceFor, use one workspace per concurrent execution.
template<class T>
struct RectWorkspace {
    WorkspaceFor<T> core;
    RectWorkspace() = default;
    RectWorkspace(const RectWorkspace&) = delete;
    RectWorkspace& operator=(const RectWorkspace&) = delete;

    ~RectWorkspace() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        ready.notify_all();
        for (auto& thread : threads) thread.join();
    }

private:
    friend struct RectPlan;

    template<class F>
    void run(int count, const F& work) {
        if (count == 1) return work(0);
        std::unique_lock<std::mutex> lock(mutex);
        while (int(threads.size()) < count-1) {
            const int lane = int(threads.size())+1;
            threads.emplace_back([this,lane,seen=epoch]() mutable {
                std::unique_lock<std::mutex> guard(mutex);
                for (;;) {
                    ready.wait(guard,[&]{ return stop || seen != epoch; });
                    if (stop) return;
                    seen = epoch;
                    if (lane >= active) continue;
                    guard.unlock();
                    task(lane);
                    guard.lock();
                    if (!--pending) done.notify_one();
                }
            });
        }
        task = std::cref(work);
        active = count;
        pending = count-1;
        ++epoch;
        lock.unlock();
        ready.notify_all();
        work(0);
        lock.lock();
        done.wait(lock,[&]{ return pending == 0; });
        task = {};
    }

    std::mutex mutex;
    std::condition_variable ready, done;
    std::vector<std::thread> threads;
    std::function<void(int)> task;
    unsigned epoch = 0;
    int active = 0, pending = 0;
    bool stop = false;
};

struct RectPlan {
    struct Job {
        int i, j, p;
        Shape<> size;
        Op output;
    };
    Shape<> size;
    Plan core{};
    std::vector<std::vector<Job>> lanes;

    // Column-major NN, C = A*B, disjoint output. No padding or transposition.
    template<class T>
    void execute(const T* a, std::size_t lda, const T* b, std::size_t ldb,
                 T* c, std::size_t ldc, RectWorkspace<T>& ws) const {
        const auto [m,n,k] = size;
        if (!m || !n) return;
        if (!c || ldc < std::size_t(m) ||
            (k && (!a || !b || lda < std::size_t(m) || ldb < std::size_t(k))))
            throw std::invalid_argument("invalid matrix pointer or leading dimension");
        if (!k) {
            for (int j = 0; j < n; ++j) std::fill_n(c+j*ldc,m,T{});
            return;
        }
        if (core.n) core.execute(a,lda,b,ldb,c,ldc,ws.core);
        if (lanes.empty()) return;
        ws.run(int(lanes.size()),[&](int lane) {
            for (const auto& job : lanes[lane]) {
                const auto [i,j,p,shape,op] = job;
                gemm(shape, InputView<T>{a+i+p*lda,lda}, InputView<T>{b+p+j*ldb,ldb},
                     {{c+i+j*ldc,ldc,op}});
            }
        });
    }
};

// Compile the largest aligned square only for near-square problems.
// Other shapes go straight to independent rectangular leaf calls.
inline RectPlan compile(Shape<> size, int workers = 1) {
    const auto [m,n,k] = size;
    if (workers < 1 || std::min({m,n,k}) < 0)
        throw std::invalid_argument("expected nonnegative dimensions and positive workers");
    RectPlan plan{size,{},{}};
    const int side = std::min({m,n,k});
    if (!side) return plan;
    int q = 0;
    if (side >= (workers == 1 ? 768 : 2048) && std::max({m,n,k})-side <= side/4) {
        int depth = 1;
        while (depth < 7 && (side >> (depth+1)) >= 192) ++depth;
        q = (side >> depth) << depth;
        plan.core = compile(q,depth,workers);
    }

    // Each lane owns a disjoint part of C. Keep K intact and avoid creating
    // a partial microtile at every cut along M (16 rows) or N (6 columns).
    auto split = [&](int i, int j, int p, int rows, int cols, int inner, Op op) {
        if (!rows || !cols || !inner) return;
        const bool by_rows = rows > cols;
        const int length = by_rows ? rows : cols;
        const int block = by_rows ? 16 : 6;
        const int blocks = 1+(length-1)/block;
        const int count = std::min(workers,blocks);
        if (int(plan.lanes.size()) < count) plan.lanes.resize(count);
        for (int lane = 0; lane < count; ++lane) {
            const int first = int(std::int64_t(blocks)*lane/count)*block;
            const int end = lane+1 == count ? length : int(std::int64_t(blocks)*(lane+1)/count)*block;
            const int r = by_rows ? first : 0, s = by_rows ? 0 : first;
            plan.lanes[lane].push_back({i+r,j+s,p,
                {by_rows ? end-first : rows,by_rows ? cols : end-first,inner},op});
        }
    };
    if (q) {
        split(0,0,q,q,q,k-q,Op::add);
        split(0,q,0,q,n-q,k,Op::copy);
    }
    split(q,0,0,m-q,n,k,Op::copy);
    return plan;
}

// Profiles are machine-specific. Load one file once, then reuse it across plans.
struct Tuning {
    int leaf = 0, bytes = 0;
    dag::Schedule schedule{};

    static Tuning load(const std::string& path) {
        std::ifstream in(path);
        std::string tag;
        Tuning result;
        if (!(in >> tag >> result.bytes >> result.leaf) || tag != "xgemms-v1" ||
            (result.bytes != 4 && result.bytes != 8) || result.leaf <= 0)
            throw std::runtime_error("invalid xgemms tuning header");
        for (auto& choice : result.schedule)
            if (!(in >> choice.expand >> choice.cache))
                throw std::runtime_error("incomplete xgemms tuning schedule");
        if (in >> tag) throw std::runtime_error("trailing xgemms tuning data");
        dag::validate(result.schedule);
        return result;
    }

    void save(const std::string& path) const {
        dag::validate(schedule);
        std::ofstream out(path);
        out << "xgemms-v1 " << bytes << ' ' << leaf << '\n';
        for (auto choice : schedule) out << choice.expand << ' ' << choice.cache << '\n';
        out.close();
        if (!out) throw std::runtime_error("cannot write xgemms tuning file");
    }
};

// A profile describes one precision, leaf size and single-core execution.
// Preserve the original compiler as the fallback for every other shape.
template<class T>
inline Plan compile(int n, int depth, const Tuning& profile) {
    if (profile.bytes == sizeof(T) && depth >= 2 && depth < 31 && n / (1 << depth) == profile.leaf)
        return compile(n, depth, 1, {}, profile.schedule);
    return compile(n, depth);
}

} // namespace xgemms
