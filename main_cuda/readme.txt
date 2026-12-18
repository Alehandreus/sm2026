main_cuda

Аргументы программы: N Lx Ly Lz. Время включает вычисление ошибки.

Локальный запуск

make local ARCH=sm_120
./main_cuda 128 1 1 1

Запуск на кластере «Полюс»

module load SpectrumMPI
make polus
bsub -q short -W 10 -n 2 -R 'span[hosts=1]' \
  -gpu 'num=2:mode=exclusive_process' \
  -o cuda.%J.out -e cuda.%J.err \
  mpirun -gpu -np 2 ./main_cuda 128 1 1 1
