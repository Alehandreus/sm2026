main_mpi

Аргументы программы: N Lx Ly Lz. Время включает вычисление ошибки.

Локальный запуск

make local
mpirun -np 4 ./main_mpi 128 1 1 1

Запуск на кластере «Скворец»

make starling
export LD_LIBRARY_PATH=/usr/lib/a3net/mpich/lib:$LD_LIBRARY_PATH
export MPIR_CVAR_NEMESIS_NETMOD=tcp
srun -N 1 -n 4 -c 1 --threads-per-core=1 \
  --cpu-bind=cores ./main_mpi 128 1 1 1
