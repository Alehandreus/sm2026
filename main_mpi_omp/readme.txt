main_mpi_omp

Аргументы программы: N Lx Ly Lz. Время включает вычисление ошибки.

Локальный запуск

make local
OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=4 mpirun -np 4 ./main_mpi_omp 128 1 1 1

Запуск на кластере «Скворец»

make starling
export LD_LIBRARY_PATH=/usr/lib/a3net/mpich/lib:$LD_LIBRARY_PATH
export MPIR_CVAR_NEMESIS_NETMOD=tcp
OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=4 srun -N 1 -n 4 -c 4 --threads-per-core=1 \
  --cpu-bind=cores ./main_mpi_omp 128 1 1 1
