export WORK=/root/autodl-tmp/trajrsi-3090
source "$WORK/.venv/bin/activate"
export AUGMOVE_DATA_ROOT="$WORK/data"
export TRAJRSI_LIBCITY_PREPROCESS_SNAPSHOT="$WORK/snapshot"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd "$WORK/code"
