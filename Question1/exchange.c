#include <limits.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{
    const int tag = 0;
    int rank;
    int size;
    int exit_status = EXIT_SUCCESS;

    /* Initialize MPI before accessing the communicator. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: could not initialize MPI.\n");
        return EXIT_FAILURE;
    }

    /* Identify this rank so it can initialize its values and order each exchange. */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    /* Get the number of ranks to size the arrays and visit every peer. */
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* The largest value is 11 * (size - 1). Check without multiplying. */
    if (size - 1 > INT_MAX / 11) {
        if (rank == 0) {
            fprintf(stderr, "Error: too many ranks to store exchange values as integers.\n");
        }
        exit_status = EXIT_FAILURE;
    } else {
        int *local_data = calloc((size_t)size, sizeof *local_data);
        int *recv_buf = calloc((size_t)size, sizeof *recv_buf);

        if (local_data == NULL || recv_buf == NULL) {
            fprintf(stderr, "Error: rank %d could not allocate its exchange buffers.\n", rank);
            free(local_data);
            free(recv_buf);
            /* Stop the whole job so peers cannot hang waiting for this rank. */
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            return EXIT_FAILURE;
        }

        for (int i = 0; i < size; ++i) {
            local_data[i] = rank * 10 + i;
        }
        recv_buf[rank] = local_data[rank];

        /*
         * Ascending peers visit each rank's pairs in the order (lower, higher).
         * In the first unfinished pair in that order, neither rank has an
         * earlier exchange left. The lower rank sends and the higher receives,
         * then they reverse roles. This guarantees progress without buffering.
         * MPI's default fatal error handler stops the job on communication errors.
         */
        for (int peer = 0; peer < size; ++peer) {
            if (peer == rank) {
                continue;
            }
            if (rank < peer) {
                /* The lower rank sends the value addressed to the higher rank. */
                MPI_Send(&local_data[peer], 1, MPI_INT, peer, tag, MPI_COMM_WORLD);
                /* Store the higher rank's response at its index. */
                MPI_Recv(&recv_buf[peer], 1, MPI_INT, peer, tag, MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);
            } else {
                /* The higher rank first receives from the lower rank. */
                MPI_Recv(&recv_buf[peer], 1, MPI_INT, peer, tag, MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);
                /* Send the value addressed to the lower rank to finish the pair. */
                MPI_Send(&local_data[peer], 1, MPI_INT, peer, tag, MPI_COMM_WORLD);
            }
        }

        printf("Rank %d: [", rank);
        for (int i = 0; i < size; ++i) {
            printf("%s%d", i == 0 ? "" : ", ", recv_buf[i]);
        }
        printf("]\n");

        free(recv_buf);
        free(local_data);
    }

    /* Shut down MPI after all exchanges or after a size validation failure. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Error: rank %d could not finalize MPI.\n", rank);
        return EXIT_FAILURE;
    }
    return exit_status;
}
