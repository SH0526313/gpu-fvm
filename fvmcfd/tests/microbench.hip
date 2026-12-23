// HIP launch/sync latency microbenchmark for fvmcfd performance work
#include <hip/hip_runtime.h>
#include <cstdio>
#include <chrono>
#include <vector>

__global__ void k_touch(float* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = p[i] * 1.000001f + 1e-7f;
}
__global__ void k_touch2(const float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] + 1.0f;
}

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

int main() {
    const int n = 1 << 20;
    float *a, *b, *c;
    hipMalloc(&a, n * sizeof(float)); hipMalloc(&b, n * sizeof(float)); hipMalloc(&c, sizeof(float));
    hipMemset(a, 0, n * sizeof(float));
    hipMemset(b, 0, n * sizeof(float));
    int threads = 256, blocks = (n + threads - 1) / threads;
    auto t0 = Clock::now();
    k_touch<<<blocks, threads>>>(a, n); hipDeviceSynchronize();
    printf("warmup %.3f ms\n", ms(t0, Clock::now()));

    // A: 1000 back-to-back launches, one sync at end
    t0 = Clock::now();
    for (int i = 0; i < 1000; ++i) k_touch<<<blocks, threads>>>(a, n);
    hipDeviceSynchronize();
    double A = ms(t0, Clock::now());
    // B: launch + 4-byte D2H copy (synchronising) each iteration
    float h = 0;
    t0 = Clock::now();
    for (int i = 0; i < 1000; ++i) { k_touch<<<blocks, threads>>>(a, n); hipMemcpy(&h, c, 4, hipMemcpyDeviceToHost); }
    double B = ms(t0, Clock::now());
    // C: only 4-byte D2H sync copies
    t0 = Clock::now();
    for (int i = 0; i < 1000; ++i) hipMemcpy(&h, c, 4, hipMemcpyDeviceToHost);
    double C = ms(t0, Clock::now());
    // D: launch + async D2H + stream sync
    t0 = Clock::now();
    for (int i = 0; i < 1000; ++i) { k_touch<<<blocks, threads>>>(a, n); hipMemcpyAsync(&h, c, 4, hipMemcpyDeviceToHost); hipStreamSynchronize(0); }
    double D = ms(t0, Clock::now());
    // E: 5 kernels + one 4-byte sync per outer iteration (typical V-cycle-ish launch count)
    t0 = Clock::now();
    for (int i = 0; i < 200; ++i) { for (int k = 0; k < 5; ++k) k_touch<<<blocks, threads>>>(a, n); hipMemcpy(&h, c, 4, hipMemcpyDeviceToHost); }
    double E = ms(t0, Clock::now());
    // F: event-timed single kernel duration
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0); k_touch<<<blocks, threads>>>(a, n); hipEventRecord(e1); hipEventSynchronize(e1);
    float kms = 0; hipEventElapsedTime(&kms, e0, e1);
    printf("A 1000 launches (no sync)   : %.3f ms total, %.2f us/launch\n", A, A * 1000.0 / 1000.0 / 1000.0 * 1000.0 / 1000.0);
    printf("B launch+4B sync copy       : %.3f ms total, %.2f us/iter\n", B, B);
    printf("C 4B sync copy only         : %.3f ms total, %.2f us/iter\n", C, C);
    printf("D launch+async copy+sync    : %.3f ms total, %.2f us/iter\n", D, D);
    printf("E 5 launches+1 sync (200x)  : %.3f ms total, %.2f us/iter\n", E, E / 200.0 * 1000.0);
    printf("F single kernel event time  : %.3f ms (n=%d)\n", kms, n);
    printf("A per-launch = %.2f us; C per-copy = %.2f us; B per-launch+sync = %.2f us\n", A, C, B);
    {
        const int ns = 18872, ts = 256, bs = (ns + ts - 1) / ts;
        t0 = Clock::now();
        for (int i = 0; i < 1000; ++i) k_touch<<<bs, ts>>>(a, ns);
        hipDeviceSynchronize();
        double G1 = ms(t0, Clock::now());
        t0 = Clock::now();
        for (int i = 0; i < 200; ++i) { for (int q = 0; q < 5; ++q) k_touch<<<bs, ts>>>(a, ns); }
        hipDeviceSynchronize();
        double G2 = ms(t0, Clock::now());
        printf("G 1000 tiny launches (n=18872) = %.3f ms -> %.2f us/launch\n", G1, G1);
        printf("H 200 x 5 tiny kernels = %.3f ms -> %.2f us per 5-kernel block (%.2f us/kernel)\n", G2, G2/200.0*1000.0, G2/200.0*1000.0/5.0);
    }
    {
        const int ns = 18872, ts = 256, bs = (ns + ts - 1) / ts;
        // graph capture test on the default stream
        hipGraph_t graph = nullptr;
        hipGraphExec_t gexec = nullptr;
        const int reps = 200;
        hipError_t ce1 = hipStreamBeginCapture(0, hipStreamCaptureModeThreadLocal);
        if (ce1 != hipSuccess) {
            printf("graph capture on default stream not supported: %s\n", hipGetErrorString(ce1));
        } else {
            for (int q = 0; q < 5; ++q) k_touch<<<bs, ts>>>(a, ns);
            hipError_t ce2 = hipStreamEndCapture(0, &graph);
            if (ce2 != hipSuccess) {
                printf("end capture failed: %s\n", hipGetErrorString(ce2));
            } else {
                hipError_t ce3 = hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0);
                if (ce3 != hipSuccess) {
                    printf("graph instantiate failed: %s\n", hipGetErrorString(ce3));
                } else {
                    t0 = Clock::now();
                    for (int i = 0; i < reps; ++i) hipGraphLaunch(gexec, 0);
                    hipDeviceSynchronize();
                    double gms = ms(t0, Clock::now());
                    printf("GRAPH: %d replays of 5 tiny kernels = %.3f ms -> %.2f us per 5-kernel block\n", reps, gms, gms / reps * 1000.0);
                    hipGraphExecDestroy(gexec);
                }
                hipGraphDestroy(graph);
            }
        }
    }
    return 0;
}
