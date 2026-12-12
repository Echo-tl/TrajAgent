import os
import json
import time
import uuid

from libcity.evaluator.abstract_evaluator import AbstractEvaluator
from libcity.evaluator.eval_funcs import top_k, norm_distance
from logging import getLogger
allowed_metrics = ['Precision', 'Recall', 'F1', 'MRR', 'MAP', 'NDCG', 'mean_dist', 'max_dist']
from collections import defaultdict

class TrajLocPredEvaluator(AbstractEvaluator):
    
    def __init__(self, args, config):
        self.metrics = config['metrics']  # 评估指标, 是一个 list
        self.config = config
        self.topk = config['topk']
        self.topk2 = config['topk2']
        self.result = {}
        # 兼容全样本评估与负样本评估
        self.evaluate_method = config['evaluate_method']
        self.intermediate_result = defaultdict(float)
        self._check_config()
        self._logger = getLogger()
        # self.save_result(args.data_path, filename)

    def _check_config(self):
        if not isinstance(self.metrics, list):
            raise TypeError('Evaluator type is not list')
        for i in self.metrics:
            if i not in allowed_metrics:
                raise ValueError('the metric is not allowed in \
                    TrajLocPredEvaluator')

    def collect(self, batch):
        """
        Args:
            batch (dict): contains three keys: uid, loc_true, and loc_pred.
            uid (list): 来自于 batch 中的 uid，通过索引可以确定 loc_true 与 loc_pred
                中每一行（元素）是哪个用户的一次输入。
            loc_true (list): 期望地点(target)，来自于 batch 中的 target。
                对于负样本评估，loc_pred 中第一个点是 target 的置信度，后面的都是负样本的
            loc_pred (matrix): 实际上模型的输出，batch_size * output_dim.
        """
        from UniEnv.etc.settings import PROCESS_DATA_INPUT_PATH
        with open(os.path.join(PROCESS_DATA_INPUT_PATH, "libcity", f"foursquare_{self.config['city']}", "loc2coord.json"), 'r') as f:
            loc2coord = json.load(f)
        if not isinstance(batch, dict):
            raise TypeError('evaluator.collect input is not a dict of user')
        if(type(self.topk) == type(0)):
            hit, rank, dcg = top_k(batch['loc_pred'], batch['loc_true'], self.topk)
            mean_dist, max_dist = norm_distance(batch['loc_true'], batch['loc_pred'], loc2coord, batch['mean_dist'], batch['max_dist'])
            hit2, rank2, dcg2 = top_k(batch['loc_pred'], batch['loc_true'], self.topk2)
            total = len(batch['loc_true'])
            self.intermediate_result['total'] += total
            self.intermediate_result['hit'] += hit
            self.intermediate_result['hit2'] += hit2
            self.intermediate_result['rank'] += rank
            self.intermediate_result['dcg'] += dcg
            self.intermediate_result['mean_dist'] += mean_dist
            self.intermediate_result['max_dist'] += max_dist
        elif(type(self.topk) == type([])):
            total = len(batch['loc_true'])
            self.intermediate_result['total'] += total
            for idx in range(len(self.topk)):
                hit, rank, dcg = top_k(batch['loc_pred'], batch['loc_true'], self.topk[idx])
                self.intermediate_result['hit' + str(self.topk[idx])] += hit
                self.intermediate_result['rank' + str(self.topk[idx])] += rank
                self.intermediate_result['dcg' + str(self.topk[idx])] += dcg

    def evaluate(self):
        if(type(self.topk) == type(0)):
            precision_key = 'Precision@{}'.format(self.topk)
            precision = self.intermediate_result['hit'] / (
                    self.intermediate_result['total'] * self.topk)
            if 'Precision' in self.metrics:
                self.result[precision_key] = precision
            # recall is used to valid in the trainning, so must exit
            recall_key = 'Recall@{}'.format(self.topk)
            recall = self.intermediate_result['hit'] \
                     / self.intermediate_result['total']
            self.result[recall_key] = recall
            recall2_key = 'Recall@{}'.format(self.topk2)
            recall2 = self.intermediate_result['hit2'] \
                     / self.intermediate_result['total']
            self.result[recall2_key] = recall2
            if 'F1' in self.metrics:
                f1_key = 'F1@{}'.format(self.topk)
                if precision + recall == 0:
                    self.result[f1_key] = 0.0
                else:
                    self.result[f1_key] = (2 * precision * recall) / (precision +
                                                                      recall)
            if 'MRR' in self.metrics:
                mrr_key = 'MRR@{}'.format(self.topk)
                self.result[mrr_key] = self.intermediate_result['rank'] \
                                       / self.intermediate_result['total']
            if 'MAP' in self.metrics:
                map_key = 'MAP@{}'.format(self.topk)
                self.result[map_key] = self.intermediate_result['rank'] \
                                       / self.intermediate_result['total']
            if 'NDCG' in self.metrics:
                ndcg_key = 'NDCG@{}'.format(self.topk)
                self.result[ndcg_key] = self.intermediate_result['dcg'] \
                                        / self.intermediate_result['total']
            if 'mean_dist' in self.metrics or 'max_dist' in self.metrics:
                mean_dist = self.intermediate_result['mean_dist'] \
                     / self.intermediate_result['total']
                max_dist = self.intermediate_result['max_dist'] \
                        / self.intermediate_result['total']
                self.result['mean_dist'] = mean_dist
                self.result['max_dist'] = max_dist
                                        
        elif(type(self.topk) == type([])):
            for k in self.topk:
                precision_key = 'Precision@{}'.format(k)
                precision = self.intermediate_result['hit' + str(k)] / (
                        self.intermediate_result['total'] * k)
                if 'Precision' in self.metrics:
                    self.result[precision_key] = precision
                # recall is used to valid in the trainning, so must exit
                recall_key = 'Recall@{}'.format(k)
                recall = self.intermediate_result['hit' + str(k)] \
                         / self.intermediate_result['total']
                self.result[recall_key] = recall
                if 'F1' in self.metrics:
                    f1_key = 'F1@{}'.format(k)
                    if precision + recall == 0:
                        self.result[f1_key] = 0.0
                    else:
                        self.result[f1_key] = (2 * precision * recall) / (precision +
                                                                          recall)
                if 'MRR' in self.metrics:
                    mrr_key = 'MRR@{}'.format(k)
                    self.result[mrr_key] = self.intermediate_result['rank' + str(k)] \
                                           / self.intermediate_result['total']
                if 'MAP' in self.metrics:
                    map_key = 'MAP@{}'.format(k)
                    self.result[map_key] = self.intermediate_result['rank' + str(k)] \
                                           / self.intermediate_result['total']
                if 'NDCG' in self.metrics:
                    ndcg_key = 'NDCG@{}'.format(k)
                    self.result[ndcg_key] = self.intermediate_result['dcg' + str(k)] \
                                            / self.intermediate_result['total']

        return self.result

    def save_result(self, args, save_path, filename=None):
        self.evaluate()
        explicit_path = getattr(args, 'output_json', None)
        if explicit_path:
            self._logger.info('evaluate result is {}'.format(json.dumps(self.result, indent=1)))
            with open(explicit_path, 'w', encoding='utf-8') as stream:
                json.dump(self.result, stream, allow_nan=False)
            return
        # 分任务保存结果文件
        result_path = str(args.data_path)
        optim_path = args.optim_path
        
        if not os.path.exists(result_path):
            os.makedirs(result_path)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        # batch_{args.batch}_lr_{args.lr}_embed_{args.embed}_dropout_{args.dropout}
        filename_LLM = f"{args.model}_{args.dataset}_{args.city}_{args.aug_name}_epoch_{int(args.max_epoch)}_step_{int(args.max_step)}"
        if args.param_op:
            flag = ''.join(str(uuid.uuid4()).split('-'))
            filename_LLM += "_" + flag

        if filename is None:
            # 使用时间戳
            filename = time.strftime(
                "%Y_%m_%d_%H_%M_%S", time.localtime(time.time()))
        self._logger.info('evaluate result is {}'.format(json.dumps(self.result, indent=1)))
        # 保存至cache
        with open(os.path.join(save_path, '{}.json'.format(filename)), 'w') as f:
            json.dump(self.result, f)

        # 保存至结果文件，供Agent读取
        if args.param_op:
            with open(args.config_path, 'r') as f:
                model_config = json.load(f)
            uuid_path = os.path.dirname(args.config_path)
            self.result['config'] = model_config
            with open(os.path.join(optim_path, '{}.json'.format(filename_LLM)), 'w') as f:
                json.dump(self.result, f)
            with open(os.path.join(uuid_path, 'uuid.json'), 'w') as f:
                json.dump(flag, f)
        else:
            with open(os.path.join(result_path, '{}.json'.format(filename_LLM)), 'w') as f:
                json.dump(self.result, f)
            
    
    def save_result_LLM(self, save_path, filename=None):
        self.evaluate()
        result_path = os.path.join(save_path,"Next_Location_Prediction")
        if not os.path.exists(result_path):
            os.makedirs(result_path)
        if filename is None:
            # 使用时间戳
            filename = time.strftime(
                "%Y_%m_%d_%H_%M_%S", time.localtime(time.time()))
        self._logger.info('evaluate result is {}'.format(json.dumps(self.result, indent=1)))
        with open(os.path.join(result_path, '{}3.json'.format(filename)), 'w') \
                as f:
            json.dump(self.result, f)

    def clear(self):
        self.result = {}
        self.intermediate_result.clear()
