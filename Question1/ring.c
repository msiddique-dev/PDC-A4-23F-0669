#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char *argv[])
{
    const int tag = 0;
    int rank;
    int size;
    int received;
    int exit_status = EXIT_SUCCESS;

    /* Start MPI before using the communicator. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "Error: could not initialize MPI.\n");
        return EXIT_FAILURE;
    }

    /* Get this process's rank so it can find its neighbors. */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    /* Get the ring size to validate the launch and wrap the neighbors. */
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int blocking = argc == 2 && strcmp(argv[1], "blocking") == 0;
    int nonblocking = argc == 2 && strcmp(argv[1], "nonblocking") == 0;

    /* The default MPI error handler aborts the job on communication errors. */
    if ((!blocking && !nonblocking) || size < 2 || (blocking && size % 2 != 0)) {
        if (rank == 0) {
            fprintf(stderr, "Usage: mpirun -np <processes> %s blocking|nonblocking\n",
                    argv[0]);
            fprintf(stderr, "Use at least two processes and an even count in blocking mode.\n");
        }
        exit_status = EXIT_FAILURE;
    } else {
        int next = (rank + 1) % size;
        int prev = rank == 0 ? size - 1 : rank - 1;

        if (blocking && rank % 2 == 0) {
            /* Even ranks send first while their odd next ranks are receiving. */
            MPI_Send(&rank, 1, MPI_INT, next, tag, MPI_COMM_WORLD);
            /* Receive the reply side of the ring from the odd previous rank. */
            MPI_Recv(&received, 1, MPI_INT, prev, tag, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
        } else if (blocking) {
            /* Odd ranks receive first so the even previous ranks can send. */
            MPI_Recv(&received, 1, MPI_INT, prev, tag, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            /* Send to the even next rank after accepting the incoming value. */
            MPI_Send(&rank, 1, MPI_INT, next, tag, MPI_COMM_WORLD);
        } else {
            MPI_Request requests[2];

            /* Post the receive from the previous rank without waiting for data. */
            MPI_Irecv(&received, 1, MPI_INT, prev, tag, MPI_COMM_WORLD, &requests[0]);
            /* Start sending this rank to the next process without blocking. */
            MPI_Isend(&rank, 1, MPI_INT, next, tag, MPI_COMM_WORLD, &requests[1]);
            /* Wait for both operations before using the received value. */
            MPI_Waitall(2, requests, MPI_STATUSES_IGNORE);
        }

        printf("Process %d: sent %d to P%d, received %d from P%d\n",
               rank, rank, next, received, prev);
    }

    /* Shut down MPI on all ranks, including after invalid arguments. */
    if (MPI_Finalize() != MPI_SUCCESS) {
        fprintf(stderr, "Error: rank %d could not finalize MPI.\n", rank);
        return EXIT_FAILURE;
    }
    return exit_status;
}
