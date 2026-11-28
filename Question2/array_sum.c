#include <inttypes.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{
    enum { N = 1000000 };
    int rank;
    int size;
    int exit_status = EXIT_SUCCESS;

    /* Initialize MPI before accessing the communicator. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: could not initialize MPI.\n");
        return EXIT_FAILURE;
    }

    /* Identify rank 0, which owns the input and prints the result. */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    /* Get the process count to check whether the chunks can be equal. */
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* MPI's default fatal error handler stops the job on collective errors. */
    if (N % size != 0) {
        if (rank == 0) {
            fprintf(stderr, "Error: %d processes cannot split %d elements into equal chunks.\n",
                    size, N);
        }
        exit_status = EXIT_FAILURE;
    } else {
        int chunk_size = N / size;
        int *arr = NULL;
        int *chunk = malloc((size_t)chunk_size * sizeof *chunk);
        int64_t local_sum = 0;
        int64_t global_sum = 0;

        if (rank == 0) {
            arr = malloc((size_t)N * sizeof *arr);
        }
        if (chunk == NULL || (rank == 0 && arr == NULL)) {
            fprintf(stderr, "Error: rank %d could not allocate its array buffers.\n", rank);
            free(chunk);
            free(arr);
            /* Stop all ranks so none wait in a collective after allocation fails. */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            return EXIT_FAILURE;
        }

        if (rank == 0) {
            for (int i = 0; i < N; ++i) {
                arr[i] = i + 1;
            }
        }

        /* Let every rank finish setup before the timed section starts. */
        MPI_Barrier(MPI_COMM_WORLD);
        double start = 0.0;
        if (rank == 0) {
            /* Start the root's wall-clock timer just before scattering. */
            start = MPI_Wtime();
        }

        /* Send one equal-sized block from the root array to each rank. */
        MPI_Scatter(arr, chunk_size, MPI_INT, chunk, chunk_size, MPI_INT,
                    0, MPI_COMM_WORLD);

        for (int i = 0; i < chunk_size; ++i) {
            local_sum += chunk[i];
        }

        /* Add the 64-bit local sums and put the total on rank 0. */
        MPI_Reduce(&local_sum, &global_sum, 1, MPI_INT64_T, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            /* Stop the root's timer as soon as the global sum is available. */
            double elapsed = MPI_Wtime() - start;
            int64_t expected = (int64_t)N * (N + 1) / 2;
            int passed = global_sum == expected;

            printf("Processes: %d\n", size);
            printf("Calculated sum: %" PRId64 "\n", global_sum);
            printf("Expected sum: %" PRId64 "\n", expected);
            printf("Execution time: %.9f seconds\n", elapsed);
            printf("Verification: %s\n", passed ? "PASS" : "FAIL");
            exit_status = passed ? EXIT_SUCCESS : EXIT_FAILURE;
        }

        free(chunk);
        free(arr);
    }

    /* Shut down MPI on all ranks after the calculation or validation error. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Error: rank %d could not finalize MPI.\n", rank);
        return EXIT_FAILURE;
    }
    return exit_status;
}
