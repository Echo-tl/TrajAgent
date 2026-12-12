set -e
source /root/autodl-tmp/trajrsi-3090/activate.sh
python -m harness.selection
for pair in DSTPP:earthquake TrajBERT:porto TrajBERT:chengdu; do
 echo "$pair"
 python cli.py run --model "${pair%:*}" --dataset "${pair#*:}" --mode po --sample-sequences 8 --epochs 1 --gpu-id 0 --save-weights --runs-dir "$WORK/checks"
done
