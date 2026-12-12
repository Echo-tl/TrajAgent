# TrajRSI on RTX 3090

Use the existing Python 3.12 / torch 2.8.0+cu128 image. From a new shell run

    source /root/autodl-tmp/trajrsi-3090/activate.sh
    python -m harness.selection
    python cli.py run --model DSTPP --dataset earthquake --mode po --epochs 5 --stage-turns 2 --gpu-id 0 --save-weights
    python cli.py run --model TrajBERT --dataset porto --mode po --epochs 5 --stage-turns 2 --gpu-id 0 --save-weights
    python cli.py run --model TrajBERT --dataset chengdu --mode po --epochs 5 --stage-turns 2 --gpu-id 0 --save-weights

Offline PO uses preset proposals. For live proposals configure TRAJAGENT_LLM_BASE_URL and TRAJAGENT_LLM_API_KEY in the session and pass --llm-model. Never put credentials in run logs. Joint76 evolution only supports DeepMove. Its frozen snapshot is configured by activate.sh. The verification commands below create new runs.

    bash "$WORK/smoke.sh"
    bash "$WORK/full.sh"
    PYTHONPATH="$PWD" python "$WORK/check_deepmove.py"

The deployment includes the active runtime and tests. The base image packages and virtual environment overrides are listed in image.lock and venv.lock, respectively. The initial migration summary is migration.json. Training outputs are stored under checks/ and full/. Standard CLI runs write to code/runs/.
