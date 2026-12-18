#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

typedef double real;

#define PI 3.141592653589793

#define IDX(i, j, k) (((size_t)(i) * (N + 1) + (j)) * (N + 1) + (k))

real get_exact(real Lx, real Ly, real Lz, real t, real x, real y, real z) {
    real a = PI * sqrt(1 / (Lx * Lx) + 1 / (Ly * Ly) + 4 / (Lz * Lz));
    return sin(PI * x / Lx) * sin(PI * y / Ly) * sin(2 * PI * z / Lz) * cos(a * t + 2 * PI);
}

real laplacian(
    const real *u, size_t N,
    size_t i, size_t j, size_t k,
    real hx, real hy, real hz
) {
    int km = (int) k - 1;
    if (km < 0) {
        km = N - 1;
    }

    int kp = (int) k + 1;
    if (kp > N - 1) {
        kp = 0;
    }

    real center = u[IDX(i, j, k)];
    return (
        + (u[IDX(i - 1, j, k)] - 2 * center + u[IDX(i + 1, j, k)]) / (hx * hx)
        + (u[IDX(i, j - 1, k)] - 2 * center + u[IDX(i, j + 1, k)]) / (hy * hy)
        + (u[IDX(i, j, km)]    - 2 * center + u[IDX(i, j, kp)]   ) / (hz * hz)
    );
}

static double wall_time(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec + now.tv_nsec / 1e9;
}

int main(int argc, char *argv[]) {
    double program_start = wall_time();
    if (argc != 5) {
        fprintf(stderr, "Usage: %s N Lx Ly Lz\n", argv[0]);
        return 1;
    }
    size_t N = atoi(argv[1]);
    real Lx = atof(argv[2]), Ly = atof(argv[3]), Lz = atof(argv[4]);
    real hx = Lx / N, hy = Ly / N, hz = Lz / N;
    int K = 20;
    real T = 0.01;
    real tau = T / K;

    size_t size = (N + 1) * (N + 1) * (N + 1);

    real *u_prev = calloc(size, sizeof(real));
    real *u = calloc(size, sizeof(real));
    real *u_next = calloc(size, sizeof(real));

    double start = wall_time();
    double allocation = start - program_start;

    // u^0 = sin(PI*x/Lx) * sin(PI*y/Ly) * sin(2*PI*z/Lz)
    for (int i = 0; i <= N; ++i) {
        for (int j = 0; j <= N; ++j) {
            for (int k = 0; k <= N; ++k) {
                real x = i * hx;
                real y = j * hy;
                real z = k * hz;
                // u_prev[IDX(i, j, k)] = sin(PI * x / Lx) * sin(PI * y / Ly) * sin(2 * PI * z / Lz);
                real exact = get_exact(Lx, Ly, Lz, 0.0, x, y, z);
                u_prev[IDX(i, j, k)] = exact;
            }
        }
    }

    double initialized = wall_time();

    // u^1 = u^0 + (tau^2 / 2) * lap u^0
#ifdef COMPUTE_ERROR
    real error = 0;
#endif
    for (int i = 1; i < N; ++i) {
        for (int j = 1; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                real center = u_prev[IDX(i, j, k)];
                real lap = laplacian(u_prev, N, i, j, k, hx, hy, hz);
                u[IDX(i, j, k)] = center + 0.5 * tau * tau * lap;
#ifdef COMPUTE_ERROR
                real exact = get_exact(Lx, Ly, Lz, tau, i * hx, j * hy, k * hz);
                error = fmax(error, fabs(u[IDX(i, j, k)] - exact));
#endif
            }
            u[IDX(i, j, N)] = u[IDX(i, j, 0)];
        }
    }

#ifdef COMPUTE_ERROR
    printf("step = %d, t = %g, error = %g\n", 1, tau, error);
#endif

    // u^(n+1) = 2*u^n - u^(n-1) + tau^2 * Laplacian_h u^n
    for (int n = 1; n < K; ++n) {
#ifdef COMPUTE_ERROR
        real t = (n + 1) * tau;
        error = 0;
#endif
        for (int i = 1; i < N; ++i) {
            for (int j = 1; j < N; ++j) {
                for (int k = 0; k < N; ++k) {
                    real lap = laplacian(u, N, i, j, k, hx, hy, hz);
                    u_next[IDX(i, j, k)] = 2 * u[IDX(i, j, k)] - u_prev[IDX(i, j, k)] + tau * tau * lap;
#ifdef COMPUTE_ERROR
                    real exact = get_exact(Lx, Ly, Lz, t, i * hx, j * hy, k * hz);
                    error = fmax(error, fabs(u_next[IDX(i, j, k)] - exact));
#endif
                }
                u_next[IDX(i, j, N)] = u_next[IDX(i, j, 0)];
            }
        }

        real *tmp = u_prev;
        u_prev = u;
        u = u_next;
        u_next = tmp;

#ifdef COMPUTE_ERROR
        printf("step = %d, t = %g, error = %g\n", n + 1, t, error);
#endif
    }

    double solved = wall_time();

    free(u_prev);
    free(u);
    free(u_next);

    double finished = wall_time();
    printf("allocation init steps solve shutdown program = %.6f %.6f %.6f %.6f %.6f %.6f s\n",
           allocation, initialized - start, solved - initialized,
           solved - start, finished - solved, finished - program_start);
    return 0;
}
