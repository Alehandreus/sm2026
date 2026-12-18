#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef double real;

#define PI 3.141592653589793

#define IDX(i, j, k) (((size_t)(i) * (local[1] + 2) + (j)) * (local[2] + 2) + (k))

static real get_exact(real Lx, real Ly, real Lz, real t, real x, real y, real z) {
    real a = PI * sqrt(1 / (Lx * Lx) + 1 / (Ly * Ly) + 4 / (Lz * Lz));
    return sin(PI * x / Lx) * sin(PI * y / Ly) * sin(2 * PI * z / Lz) * cos(a * t + 2 * PI);
}

static real laplacian(
    const real *u, const size_t local[3],
    size_t i, size_t j, size_t k,
    real hx, real hy, real hz
) {
    real center = u[IDX(i, j, k)];
    return (u[IDX(i - 1, j, k)] - 2 * center + u[IDX(i + 1, j, k)]) / (hx * hx)
         + (u[IDX(i, j - 1, k)] - 2 * center + u[IDX(i, j + 1, k)]) / (hy * hy)
         + (u[IDX(i, j, k - 1)] - 2 * center + u[IDX(i, j, k + 1)]) / (hz * hz);
}

static void exchange_faces(real *u, const size_t local[3], MPI_Comm cart) {
    for (int axis = 0; axis < 3; ++axis) {
        int neighbor[2];
        MPI_Cart_shift(cart, axis, 1, &neighbor[0], &neighbor[1]);
        if (neighbor[0] == MPI_PROC_NULL && neighbor[1] == MPI_PROC_NULL) {
            continue;
        }

        int a = (axis + 1) % 3;
        int b = (axis + 2) % 3;
        size_t face_size = local[a] * local[b];
        real *send = malloc(face_size * sizeof(real));
        real *recv = malloc(face_size * sizeof(real));
        if (!send || !recv) {
            fprintf(stderr, "Could not allocate MPI face buffers\n");
            MPI_Abort(cart, 1);
            return;
        }

        for (int side = 0; side < 2; ++side) {
            size_t point[3];
            point[axis] = (side == 0) ? 1 : local[axis];
            size_t offset = 0;
            for (point[a] = 1; point[a] < local[a] + 1; ++point[a]) {
                for (point[b] = 1; point[b] < local[b] + 1; ++point[b]) {
                    send[offset++] = u[IDX(point[0], point[1], point[2])];
                }
            }

            int tag = 2 * axis + side;
            MPI_Sendrecv(send, (int)face_size, MPI_DOUBLE, neighbor[side], tag,
                         recv, (int)face_size, MPI_DOUBLE, neighbor[1 - side], tag,
                         cart, MPI_STATUS_IGNORE);

            if (neighbor[1 - side] != MPI_PROC_NULL) {
                point[axis] = side == 0 ? local[axis] + 1 : 0;
                offset = 0;
                for (point[a] = 1; point[a] < local[a] + 1; ++point[a]) {
                    for (point[b] = 1; point[b] < local[b] + 1; ++point[b]) {
                        u[IDX(point[0], point[1], point[2])] = recv[offset++];
                    }
                }
            }
        }

        free(send);
        free(recv);
    }
}

int main(int argc, char* argv[]) {
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
        return 1;
    }

    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "Insufficient MPI thread support\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    int rank;
    int size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 5) {
        if (rank == 0) {
            printf("Usage: %s N Lx Ly Lz\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }
    size_t N = atoi(argv[1]);
    real Lx = atof(argv[2]), Ly = atof(argv[3]), Lz = atof(argv[4]);
    real hx = Lx / N, hy = Ly / N, hz = Lz / N;
    int K = 20;
    real T = 0.01;
    real tau = T / K;

    int dims[3] = {0, 0, 0};
    int periods[3] = {0, 0, 1};
    MPI_Dims_create(size, 3, dims);

    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);

    int coords[3];
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 3, coords);

    size_t local[3]; // local grid dimensions
    size_t start[3]; // global index of the first point on each axis
    for (int axis = 0; axis < 3; ++axis) {
        size_t points = N + (periods[axis] == 0);
        size_t parts = (size_t)dims[axis];
        if (parts > points) {
            if (rank == 0) {
                fprintf(stderr, "Too many process blocks for grid axis %d\n", axis);
            }
            MPI_Comm_free(&cart);
            MPI_Finalize();
            return 1;
        }
        size_t base = points / parts;
        size_t extra = points % parts;
        size_t coord = (size_t)coords[axis];
        local[axis] = base + (coord < extra);
        start[axis] = coord * base + (coord < extra ? coord : extra);
    }

    size_t array_size = (local[0] + 2) * (local[1] + 2) * (local[2] + 2);

    real *u_prev = calloc(array_size, sizeof(real));
    real *u = calloc(array_size, sizeof(real));
    real *u_next = calloc(array_size, sizeof(real));

    MPI_Barrier(cart);
    double start_time = MPI_Wtime();

    // u0 init
    #pragma omp parallel for
    for (size_t i = 0; i < local[0] + 2; ++i) {
        int gi = (int)start[0] - 1 + (int)i;
        if (gi <= 0 || gi >= (int)N) {
            continue;
        }
        real x = gi * hx;
        for (size_t j = 0; j < local[1] + 2; ++j) {
            int gj = (int)start[1] - 1 + (int)j;
            if (gj <= 0 || gj >= (int)N) {
                continue;
            }
            real y = gj * hy;
            for (size_t k = 0; k < local[2] + 2; ++k) {
                int gk = (int)start[2] - 1 + (int)k;
                if (gk < 0) {
                    gk = (int)N - 1;
                } else if (gk == (int)N) {
                    gk = 0;
                }
                real z = gk * hz;
                u_prev[IDX(i, j, k)] = get_exact(Lx, Ly, Lz, 0.0, x, y, z);
            }
        }
    }

    // u1 from u0
    #pragma omp parallel for
    for (size_t i = 1; i < local[0] + 1; ++i) {
        size_t gi = start[0] + i - 1;
        if (gi == 0 || gi == N) {
            continue;
        }
        for (size_t j = 1; j < local[1] + 1; ++j) {
            size_t gj = start[1] + j - 1;
            if (gj == 0 || gj == N) {
                continue;
            }
            for (size_t k = 1; k < local[2] + 1; ++k) {
                // size_t gk = start[2] + k - 1;
                // if (gk == 0 || gk == N) {
                //     continue;
                // }
                real center = u_prev[IDX(i, j, k)];
                real lap = laplacian(u_prev, local, i, j, k, hx, hy, hz);
                u[IDX(i, j, k)] = center + 0.5 * tau * tau * lap;
            }
        }
    }

    // send u1 boundaries to neighbors
    exchange_faces(u, local, cart);

    // u2 to uk
    real max_error = 0;
    real local_error = 0;
    for (int n = 1; n < K; ++n) {
        real t = (n + 1) * tau;
        local_error = 0;
        #pragma omp parallel for reduction(max:local_error)
        for (size_t i = 1; i < local[0] + 1; ++i) {
            size_t gi = start[0] + i - 1;
            if (gi == 0 || gi == N) {
                continue;
            }
            real x = gi * hx;
            for (size_t j = 1; j < local[1] + 1; ++j) {
                size_t gj = start[1] + j - 1;
                if (gj == 0 || gj == N) {
                    continue;
                }
                real y = gj * hy;
                for (size_t k = 1; k < local[2] + 1; ++k) {
                    size_t gk = start[2] + k - 1;
                    // if (gk == 0 || gk == N) {
                    //     continue;
                    // }
                    size_t index = IDX(i, j, k);
                    real lap = laplacian(u, local, i, j, k, hx, hy, hz);
                    u_next[index] = 2 * u[index] - u_prev[index] + tau * tau * lap;

                    real z = gk * hz;
                    real exact = get_exact(Lx, Ly, Lz, t, x, y, z);
                    local_error = fmax(local_error, fabs(u_next[index] - exact));
                }
            }
        }

        MPI_Reduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

        if (rank == 0) {
            printf("step = %d, t = %g, error = %g\n", n + 1, t, max_error);
        }


        exchange_faces(u_next, local, cart);

        real *tmp = u_prev;
        u_prev = u;
        u = u_next;
        u_next = tmp;
    }

    double local_elapsed = MPI_Wtime() - start_time;
    double elapsed;
    MPI_Reduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    if (rank == 0) {
        printf("time = %g s\n", elapsed);
        printf("final error = %g\n", max_error);
    }

#ifdef VERBOSE
    if (rank == 0) {
        printf("n=%zu lx=%.15g ly=%.15g lz=%.15g\n", N, Lx, Ly, Lz);
        printf("Process grid: %d x %d x %d\n", dims[0], dims[1], dims[2]);
    }
    // printf("Rank %d coordinates: (%d, %d, %d), local grid: %zu x %zu x %zu, array size: %zu\n",
    //        rank, coords[0], coords[1], coords[2], local[0], local[1], local[2], array_size);
#endif

    free(u_prev);
    free(u);
    free(u_next);
    MPI_Comm_free(&cart);
    return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
