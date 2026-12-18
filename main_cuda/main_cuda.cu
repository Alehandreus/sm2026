#include <chrono>
#include <mpi.h>
#include <cuda_runtime.h>
#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

typedef double real;
#define PI 3.141592653589793

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

struct Grid {
    int N, local[3], start[3];
    real Lx, Ly, Lz;
};

__global__ void init(real *u, Grid g) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= g.local[0] + 2 || j >= g.local[1] + 2 || k >= g.local[2] + 2) {
        return;
    }

    size_t index = ((size_t)i * (g.local[1] + 2) + j) * (g.local[2] + 2) + k;
    int gi = g.start[0] + i - 1;
    int gj = g.start[1] + j - 1;
    int gk = g.start[2] + k - 1;
    if (gi <= 0 || gi >= g.N || gj <= 0 || gj >= g.N) {
        u[index] = 0;
        return;
    }
    if (gk < 0) {
        gk = g.N - 1;
    }
    if (gk == g.N) {
        gk = 0;
    }

    u[index] = sin(PI * gi / g.N) * sin(PI * gj / g.N) * sin(2 * PI * gk / g.N);
}

__device__ real laplacian(const real *u, size_t p, const Grid &g) {
    size_t dy = g.local[2] + 2;
    size_t dx = (g.local[1] + 2) * dy;
    real hx = g.Lx / g.N, hy = g.Ly / g.N, hz = g.Lz / g.N;
    real center = u[p];
    return (u[p - dx] - 2 * center + u[p + dx]) / (hx * hx) +
           (u[p - dy] - 2 * center + u[p + dy]) / (hy * hy) + (u[p - 1] - 2 * center + u[p + 1]) / (hz * hz);
}

__global__ void step(const real *prev, const real *curr, real *next, Grid g, real tau) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > g.local[0] || j > g.local[1] || k > g.local[2]) {
        return;
    }

    int gi = g.start[0] + i - 1;
    int gj = g.start[1] + j - 1;
    if (gi == 0 || gi == g.N || gj == 0 || gj == g.N) {
        return;
    }

    size_t p = ((size_t)i * (g.local[1] + 2) + j) * (g.local[2] + 2) + k;
    real lap = laplacian(curr, p, g);
    if (prev == NULL) {
        next[p] = curr[p] + 0.5 * tau * tau * lap;
    } else {
        next[p] = 2 * curr[p] - prev[p] + tau * tau * lap;
    }
}

__global__ void measure_error(const real *u, Grid g, real time_factor, unsigned long long *maximum) {
    size_t count = (size_t)g.local[0] * g.local[1] * g.local[2];
    real worst = 0;
    for (size_t q = blockIdx.x * blockDim.x + threadIdx.x; q < count; q += gridDim.x * blockDim.x) {
        int k = q % g.local[2];
        size_t row = q / g.local[2];
        int j = row % g.local[1];
        int i = row / g.local[1];
        int gi = g.start[0] + i, gj = g.start[1] + j, gk = g.start[2] + k;
        real exact = sin(PI * gi / g.N) * sin(PI * gj / g.N) * sin(2 * PI * gk / g.N) * time_factor;
        size_t p = (((size_t)i + 1) * (g.local[1] + 2) + j + 1) * (g.local[2] + 2) + k + 1;
        real error = fabs(u[p] - exact);
        worst = isfinite(error) ? fmax(worst, error) : INFINITY;
    }

    if (worst > 0) {
        atomicMax(maximum, (unsigned long long)__double_as_longlong(worst));
    }
}

__global__ void copy_face(real *u, real *buffer, Grid g, int axis, int plane, int count, bool unpack) {
    unsigned int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (unsigned int)count) {
        return;
    }

    int width = axis == 2 ? g.local[1] : g.local[2];
    int row = q / width + 1;
    int col = q % width + 1;
    int i = axis == 0 ? plane : row;
    int j = axis == 1 ? plane : (axis == 0 ? row : col);
    int k = axis == 2 ? plane : col;
    size_t p = ((size_t)i * (g.local[1] + 2) + j) * (g.local[2] + 2) + k;
    if (unpack) {
        u[p] = buffer[q];
    } else {
        buffer[q] = u[p];
    }
}

using WallClock = std::chrono::steady_clock;

struct GpuTimer {
    cudaEvent_t begin[128], end[128];
    int count = 0;
    void start() {
        check(cudaEventCreate(&begin[count]));
        check(cudaEventCreate(&end[count]));
        check(cudaEventRecord(begin[count]));
    }
    void stop() {
        check(cudaEventRecord(end[count++]));
    }
    double seconds() {
        double total = 0;
        for (int i = 0; i < count; ++i) {
            float ms;
            check(cudaEventElapsedTime(&ms, begin[i], end[i]));
            total += ms / 1000.0;
            check(cudaEventDestroy(begin[i]));
            check(cudaEventDestroy(end[i]));
        }
        return total;
    }
};

void exchange_faces(real *u, const Grid &g, MPI_Comm cart, real *send, real *recv, GpuTimer &pack,
                    GpuTimer &unpack, double &communication) {
    for (int axis = 0; axis < 3; ++axis) {
        int neighbor[2];
        MPI_Cart_shift(cart, axis, 1, &neighbor[0], &neighbor[1]);
        if (neighbor[0] == MPI_PROC_NULL && neighbor[1] == MPI_PROC_NULL) {
            continue;
        }

        int count = g.local[(axis + 1) % 3] * g.local[(axis + 2) % 3];
        int blocks = 1 + (count - 1) / 256;
        for (int side = 0; side < 2; ++side) {
            int face = side == 0 ? 1 : g.local[axis];
            int halo = side == 0 ? g.local[axis] + 1 : 0;
            int tag = 2 * axis + side;

            pack.start();
            copy_face<<<blocks, 256>>>(u, send, g, axis, face, count, false);
            check(cudaGetLastError());
            pack.stop();

            check(cudaDeviceSynchronize());
            double start = MPI_Wtime();
            MPI_Sendrecv(send, count, MPI_DOUBLE, neighbor[side], tag, recv, count, MPI_DOUBLE,
                         neighbor[1 - side], tag, cart, MPI_STATUS_IGNORE);
            communication += MPI_Wtime() - start;

            if (neighbor[1 - side] != MPI_PROC_NULL) {
                unpack.start();
                copy_face<<<blocks, 256>>>(u, recv, g, axis, halo, count, true);
                check(cudaGetLastError());
                unpack.stop();
            }
        }
    }
}

int main(int argc, char **argv) {
    auto program_start = WallClock::now();
    MPI_Init(&argc, &argv);
    double setup_start = MPI_Wtime();
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Grid g = {};
    if (argc != 5 || (g.N = atoi(argv[1])) < 2 ||
        !((g.Lx = atof(argv[2])) > 0 && (g.Ly = atof(argv[3])) > 0 && (g.Lz = atof(argv[4])) > 0)) {
        if (rank == 0) {
            fprintf(stderr, "Usage: %s N Lx Ly Lz\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int local_rank, devices;
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_free(&node);
    check(cudaGetDeviceCount(&devices));
    if (devices == 0) {
        fprintf(stderr, "Rank %d has no visible GPU\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    int gpu = local_rank % devices;
    check(cudaSetDevice(gpu));

    int dims[3] = {0, 0, 0};
    int periods[3] = {0, 0, 1};
    int coords[3];
    MPI_Comm cart;
    MPI_Dims_create(size, 3, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);
    MPI_Cart_coords(cart, rank, 3, coords);

    size_t bytes = sizeof(real);
    for (int axis = 0; axis < 3; ++axis) {
        int points = g.N + !periods[axis];
        int base = points / dims[axis];
        int extra = points % dims[axis];
        int c = coords[axis];
        g.local[axis] = base + (c < extra);
        g.start[axis] = c * base + (c < extra ? c : extra);
        if (base == 0 || bytes > (size_t)-1 / (g.local[axis] + 2u)) {
            fprintf(stderr, "Invalid grid size for this decomposition\n");
            MPI_Abort(cart, 1);
        }
        bytes *= g.local[axis] + 2u;
    }

    real *u_prev, *u, *u_next;
    check(cudaMalloc(&u_prev, bytes));
    check(cudaMalloc(&u, bytes));
    check(cudaMalloc(&u_next, bytes));
    check(cudaMemset(u, 0, bytes));
    check(cudaMemset(u_next, 0, bytes));

    size_t capacity = 0;
    for (int axis = 0; axis < 3; ++axis) {
        size_t count = (size_t)g.local[(axis + 1) % 3] * g.local[(axis + 2) % 3];
        if (count > capacity) {
            capacity = count;
        }
    }
    if (capacity > INT_MAX) {
        fprintf(stderr, "Face too large for MPI_Sendrecv\n");
        MPI_Abort(cart, 1);
    }
    real *send, *recv;
    check(cudaMalloc(&send, capacity * sizeof(real)));
    check(cudaMalloc(&recv, capacity * sizeof(real)));

    dim3 block(32, 4, 2);
    dim3 grid((g.local[2] + 2 + block.x - 1) / block.x, (g.local[1] + 2 + block.y - 1) / block.y,
              (g.local[0] + 2 + block.z - 1) / block.z);
    unsigned long long *d_error;
    check(cudaMalloc(&d_error, sizeof(*d_error)));
    size_t points = (size_t)g.local[0] * g.local[1] * g.local[2];
    int error_blocks = points > 256 * 256 ? 256 : (points + 255) / 256;
    const int K = 20;
    const real tau = 0.01 / K;
    const real omega = PI * sqrt(1 / (g.Lx * g.Lx) + 1 / (g.Ly * g.Ly) + 4 / (g.Lz * g.Lz));
    real max_error = 0;

    cudaEvent_t error_start, error_end;
    check(cudaEventCreate(&error_start));
    check(cudaEventCreate(&error_end));
    check(cudaDeviceSynchronize());
    double timings[11] = {MPI_Wtime() - setup_start};
    GpuTimer initialization, stencil, pack, unpack, download, error_kernel;
    MPI_Barrier(cart);
    double start_time = MPI_Wtime();
    initialization.start();
    init<<<grid, block>>>(u_prev, g);
    check(cudaGetLastError());

    initialization.stop();

    for (int n = 1; n <= K; ++n) {
        if (n == 1) {
            stencil.start();
            step<<<grid, block>>>(NULL, u_prev, u, g, tau);
        } else {
            double exchange_start = MPI_Wtime();
            exchange_faces(u, g, cart, send, recv, pack, unpack, timings[8]);
            timings[1] += MPI_Wtime() - exchange_start;
            stencil.start();
            step<<<grid, block>>>(u_prev, u, u_next, g, tau);
            real *tmp = u_prev;
            u_prev = u;
            u = u_next;
            u_next = tmp;
        }
        check(cudaGetLastError());

        stencil.stop();
        check(cudaEventRecord(error_start));
        real t = n * tau;
        check(cudaMemset(d_error, 0, sizeof(*d_error)));
        error_kernel.start();
        measure_error<<<error_blocks, 256>>>(u, g, cos(omega * t), d_error);
        check(cudaGetLastError());
        error_kernel.stop();

        real local_error;
        download.start();
        check(cudaMemcpy(&local_error, d_error, sizeof(real), cudaMemcpyDeviceToHost));
        download.stop();
        check(cudaEventRecord(error_end));
        double reduction_start = MPI_Wtime();
        MPI_Reduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
        timings[2] += MPI_Wtime() - reduction_start;
        check(cudaEventSynchronize(error_end));
        float error_ms;
        check(cudaEventElapsedTime(&error_ms, error_start, error_end));
        timings[2] += error_ms / 1000.0;
#ifdef VERBOSE
        if (rank == 0) {
            printf("step = %d, t = %g, error = %g\n", n, t, max_error);
        }
#endif
    }

    timings[3] = MPI_Wtime() - start_time;
    timings[4] = initialization.seconds();
    timings[5] = stencil.seconds();
    timings[6] = pack.seconds();
    timings[7] = unpack.seconds();
    timings[9] = download.seconds();
    timings[10] = error_kernel.seconds();
    double longest[11];
    MPI_Reduce(timings, longest, 11, MPI_DOUBLE, MPI_MAX, 0, cart);
    if (rank == 0) {
#ifdef VERBOSE
        printf("time = %g s\nfinal error = %g\n", longest[3], max_error);
#else
        printf("%g %g\n", longest[3], max_error);
#endif
        fprintf(stderr, "setup = %.6f s, halo exchange = %.6f s, error checks = %.6f s\n", longest[0],
                longest[1], longest[2]);
        fprintf(stderr,
                "init stencil pack unpack mpi d2h error_kernel = %.6f %.6f %.6f %.6f %.6f %.6f %.6f s\n",
                longest[4], longest[5], longest[6], longest[7], longest[8], longest[9], longest[10]);
    }

    auto shutdown_start = WallClock::now();
    check(cudaEventDestroy(error_start));
    check(cudaEventDestroy(error_end));
    check(cudaFree(d_error));
    check(cudaFree(send));
    check(cudaFree(recv));
    check(cudaFree(u_prev));
    check(cudaFree(u));
    check(cudaFree(u_next));
    MPI_Comm_free(&cart);
    MPI_Finalize();
    auto finish = WallClock::now();
    if (rank == 0) {
        fprintf(stderr, "shutdown process = %.6f %.6f s\n",
                std::chrono::duration<double>(finish - shutdown_start).count(),
                std::chrono::duration<double>(finish - program_start).count());
    }
    return 0;
}
