main_seq

Аргументы программы: N Lx Ly Lz. Время включает вычисление ошибки.

Локальный запуск

make local
./main_seq 128 1 1 1

Запуск на кластере «Скворец»

make starling
srun -N 1 -n 1 -c 1 --threads-per-core=1 \
  --cpu-bind=cores ./main_seq 128 1 1 1
