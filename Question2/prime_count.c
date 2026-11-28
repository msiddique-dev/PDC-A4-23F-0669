#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static int parse_int(const char *text, int *result)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE ||
        value < INT_MIN || value > INT_MAX) {
        return 0;
    }
    *result = (int)value;
    return 1;
}

static int is_prime(int64_t value)
{
    if (value < 2) {
        return 0;
    }
    if (value % 2 == 0) {
        return value == 2;
    }
    /* Test odd divisors up to the square root without squaring a divisor. */
    for (int64_t divisor = 3; divisor <= value / divisor; divisor += 2) {
        if (value % divisor == 0) {
            return 0;
        }
    }
    return 1;
}

int main(int argc, char *argv[])
{
    int rank;
    int size;
    int bounds[2];
    int exit_status = EXIT_SUCCESS;

    /* Initialize MPI before accessing the communicator. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: could not initialize MPI.\n");
        return EXIT_FAILURE;
    }

    /* Identify this rank so only rank 0 parses arguments and prints results. */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    /* Find how many ranks will share the range. */
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) {
        if (argc != 3 || !parse_int(argv[1], &bounds[0]) ||
            !parse_int(argv[2], &bounds[1]) || bounds[0] > bounds[1]) {
            fprintf(stderr, "Usage: %s <a> <b> (32-bit integers with a <= b)\n", argv[0]);
            /* A reversed range signals invalid input to every rank. */
            bounds[0] = 1;
            bounds[1] = 0;
        }
    }

    /* Send both bounds together so every rank takes the same input path. */
    MPI_Bcast(bounds, 2, MPI_INT, 0, MPI_COMM_WORLD);
    if (bounds[0] > bounds[1]) {
        exit_status = EXIT_FAILURE;
    } else {
        int64_t length = (int64_t)bounds[1] - bounds[0] + 1;
        int64_t chunk = length / size;
        int64_t remainder = length % size;
        /* Ranks before the remainder get one extra number each. */
        int64_t start = bounds[0] + rank * chunk + (rank < remainder ? rank : remainder);
        int64_t end = start + chunk + (rank < remainder);
        int64_t local_count = 0;
        int64_t *counts = NULL;

        /* The upper bound is exclusive, so an empty block has start == end. */
        for (int64_t value = start < 2 ? 2 : start; value < end; ++value) {
            local_count += is_prime(value);
        }

        if (rank == 0) {
            counts = calloc((size_t)size, sizeof *counts);
            if (counts == NULL) {
                fprintf(stderr, "Error: could not allocate the prime counts array.\n");
                /* Stop every rank so none wait in gather after allocation fails. */
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
                return EXIT_FAILURE;
            }
        }

        /* Collect one 64-bit count from each rank in rank order on rank 0. */
        MPI_Gather(&local_count, 1, MPI_INT64_T, counts, 1, MPI_INT64_T,
                   0, MPI_COMM_WORLD);
        if (rank == 0) {
            int64_t total = 0;
            for (int i = 0; i < size; ++i) {
                printf("Process %d: %" PRId64 " primes\n", i, counts[i]);
                total += counts[i];
            }
            printf("Total primes between %d and %d: %" PRId64 "\n",
                   bounds[0], bounds[1], total);
            free(counts);
        }
    }

    /* Shut down MPI on every rank, including when the bounds were invalid. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Error: rank %d could not finalize MPI.\n", rank);
        return EXIT_FAILURE;
    }
    return exit_status;
}
