#include "../benchmark_support.hpp"
#include <atomic>
#include <map>
#include <thread>

int wmain(int argc, wchar_t** argv) {
    if (argc != 2) return 1;
    pin_to_fastest_core();
    SetEnvironmentVariableW(L"OPENBLAS_NUM_THREADS", L"1");
    HMODULE dll = LoadLibraryW(argv[1]);
    if (!dll) return 2;
    using Gemm = void (*)(int, int, int, int, int, int, float, const float*, int,
                          const float*, int, float, float*, int);
    auto gemm = reinterpret_cast<Gemm>(GetProcAddress(dll, "scipy_cblas_sgemm"));
    if (!gemm) return 3;
    HANDLE worker = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, GetCurrentThreadId());
    if (!worker) return 4;
    const auto base = reinterpret_cast<uintptr_t>(dll);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* pe = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    const auto end = base + pe->OptionalHeader.SizeOfImage;
    const auto& directory = pe->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    const auto* functions = reinterpret_cast<const RUNTIME_FUNCTION*>(base + directory.VirtualAddress);
    const auto* functions_end = functions + directory.Size / sizeof(*functions);
    for (int n : {32, 1024, 4096}) {
        auto a = allocate_matrix<float>(n, n);
        auto b = allocate_matrix<float>(n, n);
        auto c = allocate_matrix<float>(n, n);
        std::fill_n(a.get(), size_t(n) * n, 0.25f);
        std::fill_n(b.get(), size_t(n) * n, 0.5f);
        const auto multiply = [&] {
            gemm(102, 111, 111, n, n, n, 1.0f, a.get(), n, b.get(), n, 0.0f, c.get(), n);
        };
        multiply();
        std::atomic<bool> done{false};
        std::map<DWORD, std::pair<int, DWORD>> counts;
        std::thread sampler([&] {
            while (!done.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                CONTEXT ctx{};
                ctx.ContextFlags = CONTEXT_CONTROL;
                if (SuspendThread(worker) == DWORD(-1)) continue;
                const bool got_context = GetThreadContext(worker, &ctx);
                ResumeThread(worker);
                if (!got_context || ctx.Rip < base || ctx.Rip >= end) continue;
                const DWORD rva = static_cast<DWORD>(ctx.Rip - base);
                const auto* f = std::upper_bound(functions, functions_end, rva,
                    [](DWORD addr, const RUNTIME_FUNCTION& entry) { return addr < entry.BeginAddress; });
                const auto start = f != functions && rva < (--f)->EndAddress
                    ? f->BeginAddress : rva & ~DWORD(0xfff);
                auto& [count, example] = counts[start];
                ++count;
                example = rva;
            }
        });
        const auto until = Clock::now() + std::chrono::seconds(1);
        do { multiply(); } while (Clock::now() < until);
        done.store(true);
        sampler.join();
        for (const auto& [entry, record] : counts)
            std::printf("%d entry=%08lx count=%d sample=%08lx\n", n, entry, record.first, record.second);
    }
    CloseHandle(worker);
}
