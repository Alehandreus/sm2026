main_omp

Аргументы программы: N Lx Ly Lz. Время включает вычисление ошибки.

Локальный запуск

make local
OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=4 ./main_omp 128 1 1 1

Запуск на кластере «Скворец»

make starling
OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=4 srun -N 1 -n 1 -c 4 --threads-per-core=1 \
  --cpu-bind=cores ./main_omp 128 1 1 1
