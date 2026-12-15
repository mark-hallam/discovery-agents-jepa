#!/bin/sh
# parallel run of attack.py used by referee refF (4 cores)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -I attack.py T5 T6 T8 T7 T1 > out_A.txt 2>&1 &
python3 -I attack.py T2 1,2 2,3 3,4 1,10 > out_B.txt 2>&1 &
python3 -I attack.py T2 1,3 2,5 4,9 7,20 > out_C.txt 2>&1 &
python3 -I attack.py T3 T4 > out_D.txt 2>&1 &
wait
