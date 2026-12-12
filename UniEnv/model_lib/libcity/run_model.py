"""
训练并评估单一模型的脚本
"""

import sys
import os

# 添加libcity到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
libcity_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))  # 获取UniEnv目录
sys.path.insert(0, os.path.join(libcity_dir, 'model_lib'))

import argparse

from libcity.pipeline import run_model
from libcity.utils import str2bool, add_general_args


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 增加指定的参数
    parser.add_argument('--task', type=str,
                        default='traffic_state_pred', help='the name of task')
    parser.add_argument('--model', type=str,
                        default='GRU', help='the name of model')
    parser.add_argument('--dataset', type=str,
                        default='METR_LA', help='the name of dataset')
    parser.add_argument('--config_file', type=str,
                        default=None, help='the file name of config file')
    parser.add_argument('--saved_model', type=str2bool,
                        default=True, help='whether save the trained model')
    parser.add_argument('--train', type=str2bool, default=True,
                        help='whether re-train model if the model is trained before')
    parser.add_argument('--exp_id', type=str, default=None, help='id of experiment')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--aug_name', type=str)
    parser.add_argument('--data_path', type=str, default=1, help="result save path for LLM")
    parser.add_argument('--use_aug', action='store_true')
    parser.add_argument('--param_op', action='store_true')
    parser.add_argument('--optim_path', type=str)
    parser.add_argument('--input_session_path', type=str)
    parser.add_argument('--city', type=str)
    parser.add_argument('--dropout_p', type=float, required=False, default=None)
    parser.add_argument('--embedding_size', type=float, required=False, default=None)
    parser.add_argument('--config_path', type=str)
    parser.add_argument('--max_step', type=int, default=10)
    parser.add_argument('--output_json', help='explicit test metrics path for trajectory prediction')
    parser.add_argument('--validation_output_json', help='explicit validation metrics path for trajectory prediction')


    # 增加其他可选的参数
    add_general_args(parser)
    # 解析参数
    args = parser.parse_args()
    dict_args = vars(args)
    other_args = {key: val for key, val in dict_args.items() if key not in [
        'task', 'model', 'dataset', 'config_file', 'saved_model', 'train'] and
        val is not None}
    run_model(task=args.task, model_name=args.model, dataset_name=args.dataset,
              config_file=args.config_file, saved_model=args.saved_model,
              train=args.train, args=args, other_args=other_args)
