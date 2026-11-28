#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{
    enum { CHAIN_SIZE = 4, TAG_0_TO_1 = 1, TAG_1_TO_2, TAG_2_TO_3 };
    int rank;
    int size;
    int value;
    int received;
    int exit_status = EXIT_SUCCESS;

    /* Start MPI before using any communicator. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: could not initialize MPI.\n");
        return EXIT_FAILURE;
    }

    /* Find this process's rank in the group of all launched processes. */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    /* Count the processes so every rank can validate the launch. */
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* MPI's default fatal error handler stops the job on communication errors. */
    if (size != CHAIN_SIZE) {
        if (rank == 0) {
            fprintf(stderr, "Error: this program requires exactly %d MPI processes (got %d).\n",
                    CHAIN_SIZE, size);
        }
        exit_status = EXIT_FAILURE;
    } else {
        switch (rank) {
        case 0:
            value = 42;
            /* Send the starting value to rank 1 using the first hop's tag. */
            MPI_Send(&value, 1, MPI_INT, 1, TAG_0_TO_1, MPI_COMM_WORLD);
            printf("Process 0: initialized %d and sent it to P1\n", value);
            break;
        case 1:
            /* Receive the starting value specifically from rank 0. */
            MPI_Recv(&received, 1, MPI_INT, 0, TAG_0_TO_1, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            value = received * 2;
            /* Send the doubled value to rank 2 using the second hop's tag. */
            MPI_Send(&value, 1, MPI_INT, 2, TAG_1_TO_2, MPI_COMM_WORLD);
            printf("Process 1: received %d from P0, sent %d to P2\n", received, value);
            break;
        case 2:
            /* Receive the doubled value specifically from rank 1. */
            MPI_Recv(&received, 1, MPI_INT, 1, TAG_1_TO_2, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            value = received + 10;
            /* Send the increased value to rank 3 using the final hop's tag. */
            MPI_Send(&value, 1, MPI_INT, 3, TAG_2_TO_3, MPI_COMM_WORLD);
            printf("Process 2: received %d from P1, sent %d to P3\n", received, value);
            break;
        case 3:
            /* Receive the final value specifically from rank 2. */
            MPI_Recv(&value, 1, MPI_INT, 2, TAG_2_TO_3, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            printf("Process 3: received %d from P2, final value = %d\n", value, value);
            break;
        }
    }

    /* Shut down MPI on every rank, including when the launch size was invalid. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Error: rank %d could not finalize MPI.\n", rank);
        return EXIT_FAILURE;
    }
    return exit_status;
}
