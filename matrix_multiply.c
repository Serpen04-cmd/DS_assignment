
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 50

// Function to multiply assigned rows of A with B
void multiply_rows(int rows, int A[], int B[], int C[])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < N; j++)
        {
            C[i * N + j] = 0;

            for (int k = 0; k < N; k++)
            {
                C[i * N + j] +=
                    A[i * N + k] * B[k * N + j];
            }
        }
    }
}

// Function to display a matrix
void print_matrix(const char *name, int matrix[N][N])
{
    printf("\n%s (%d x %d):\n", name, N, N);

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            printf("%6d ", matrix[i][j]);
        }

        printf("\n");
    }
}

int main(int argc, char *argv[])
{
    int rank, size;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size > N)
    {
        if (rank == 0)
        {
            printf("Please use 50 or fewer MPI processes.\n");
        }

        MPI_Finalize();
        return 1;
    }

    int A[N][N];
    int B[N][N];
    int C[N][N];

    int rows_per_process = N / size;
    int remainder = N % size;

    int *sendcounts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));

    if (sendcounts == NULL || displs == NULL)
    {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Calculate rows and offsets for each process
    int offset = 0;

    for (int p = 0; p < size; p++)
    {
        int rows = rows_per_process + (p < remainder);

        sendcounts[p] = rows * N;
        displs[p] = offset;

        offset += sendcounts[p];
    }

    int local_rows = rows_per_process + (rank < remainder);

    int *local_A = malloc(local_rows * N * sizeof(int));
    int *local_C = malloc(local_rows * N * sizeof(int));

    if (local_A == NULL || local_C == NULL)
    {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Initialize matrices on the master process
    if (rank == 0)
    {
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
            {
                A[i][j] = (i + j) % 10;
                B[i][j] = (i * 2 + j) % 10;
            }
        }

        printf("Distributed Matrix Multiplication using MPI\n");
        printf("Matrix size: %d x %d\n", N, N);
        printf("Number of processes: %d\n", size);

        // Display complete input matrices
        print_matrix("Matrix A", A);
        print_matrix("Matrix B", B);
    }

    // Synchronize processes before timing
    MPI_Barrier(MPI_COMM_WORLD);

    double start_time = MPI_Wtime();

    // Broadcast matrix B to all processes
    MPI_Bcast(
        B, N * N, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // Distribute rows of matrix A
    MPI_Scatterv(
        A, sendcounts, displs, MPI_INT,
        local_A, local_rows * N, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // Each process calculates its assigned rows
    multiply_rows(
        local_rows,
        local_A,
        &B[0][0],
        local_C
    );

    // Gather partial results into matrix C
    MPI_Gatherv(
        local_C, local_rows * N, MPI_INT,
        C, sendcounts, displs, MPI_INT,
        0, MPI_COMM_WORLD
    );

    MPI_Barrier(MPI_COMM_WORLD);

    double end_time = MPI_Wtime();

    // Display complete result on master process
    if (rank == 0)
    {
        print_matrix("Result Matrix C = A * B", C);

        printf("\nExecution time: %.6f seconds\n",
               end_time - start_time);
    }

    // Free allocated memory
    free(local_A);
    free(local_C);
    free(sendcounts);
    free(displs);

    MPI_Finalize();

    return 0;
}
