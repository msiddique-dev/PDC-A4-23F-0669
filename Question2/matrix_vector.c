#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{
    enum { M = 8 };
    int rank;
    int size;
    int exit_status = EXIT_SUCCESS;

    /* Initialize MPI before accessing the communicator. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: could not initialize MPI.\n");
        return EXIT_FAILURE;
    }

    /* Identify rank 0, which initializes the inputs and checks the result. */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    /* Get the number of processes to calculate the rows per rank. */
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* MPI's default fatal error handler stops the job on collective errors. */
    if (M % size != 0) {
        if (rank == 0) {
            fprintf(stderr, "Error: %d processes cannot split %d matrix rows evenly.\n",
                    size, M);
        }
        exit_status = EXIT_FAILURE;
    } else {
        int rows_per_rank = M / size;
        int A[M][M];
        int x[M];
        int y[M];
        int local_rows[M][M];
        int local_y[M];

        if (rank == 0) {
            for (int i = 0; i < M; ++i) {
                x[i] = i + 1;
                for (int j = 0; j < M; ++j) {
                    A[i][j] = i + j;
                }
            }
        }

        /* Give every rank the complete vector it needs for its dot products. */
        MPI_Bcast(x, M, MPI_INT, 0, MPI_COMM_WORLD);
        /* Send each rank a contiguous block of complete matrix rows. */
        MPI_Scatter(A, rows_per_rank * M, MPI_INT,
                    local_rows, rows_per_rank * M, MPI_INT, 0, MPI_COMM_WORLD);

        for (int row = 0; row < rows_per_rank; ++row) {
            local_y[row] = 0;
            for (int col = 0; col < M; ++col) {
                local_y[row] += local_rows[row][col] * x[col];
            }
        }

        /* Combine the local results in rank order to restore the original row order. */
        MPI_Gather(local_y, rows_per_rank, MPI_INT,
                   y, rows_per_rank, MPI_INT, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            int passed = 1;

            /* Recompute every dot product directly from the original matrix. */
            for (int i = 0; i < M; ++i) {
                int serial_value = 0;
                for (int j = 0; j < M; ++j) {
                    serial_value += A[i][j] * x[j];
                }
                if (y[i] != serial_value) {
                    passed = 0;
                }
            }

            printf("Processes: %d\n", size);
            printf("Result vector y: [");
            for (int i = 0; i < M; ++i) {
                printf("%s%d", i == 0 ? "" : ", ", y[i]);
            }
            printf("]\n");
            printf("Serial verification: %s\n", passed ? "PASS" : "FAIL");
            exit_status = passed ? EXIT_SUCCESS : EXIT_FAILURE;
        }
    }

    /* Shut down MPI on every rank after verification or a process-count error. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Error: rank %d could not finalize MPI.\n", rank);
        return EXIT_FAILURE;
    }
    return exit_status;
}
