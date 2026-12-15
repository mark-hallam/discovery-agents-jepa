#!/bin/sh
# parallel sectioned run used by referee refF (machine was heavily loaded); "python3 -I attack.py" with no args runs everything
cd "$(dirname "$0")"
python3 -I -u attack.py T3 T4 > out_T3T4.txt 2>&1 &
python3 -I -u attack.py T5 T6 > out_T5T6.txt 2>&1 &
python3 -I -u attack.py T7 T7b > out_T7.txt 2>&1 &
python3 -I -u attack.py T8 T9 > out_T8T9.txt 2>&1 &
wait
echo done > run_done.flag
