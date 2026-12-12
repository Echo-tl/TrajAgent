import os
import math
import numpy as np
import pandas as pd
from libcity.data.dataset.trajectory_encoder.abstract_trajectory_encoder import AbstractTrajectoryEncoder
from libcity.utils import parse_time, haversine

parameter_list = ['dataset', 'min_session_len', "max_session_len", 'min_sessions', 'max_sessions',
                  'cut_method', 'window_size', 'min_checkins', 'prompt_num', 'sample_one_traj_of_user']

def compute_adjacent_poi_distance_stats(pois, poi_dict):
    """
    计算 POI 列表中相邻 POI 之间的距离的均值和最大值
    :param pois: POI 索引列表，如 [poi_idx1, poi_idx2, ...]
    :param poi_dict: POI 字典，格式为 {poi_id: [longitude, latitude]}
    :return: (mean_distance, max_distance)
    """
    distances = []
    
    # 遍历所有相邻 POI 对
    for poi1, poi2 in zip(pois[:-1], pois[1:]):
        # 获取经纬度
        lon1, lat1 = poi_dict[int(poi1)]
        lon2, lat2 = poi_dict[int(poi2)]
        # 计算距离并存储
        distance = haversine(lon1, lat1, lon2, lat2)
        distances.append(distance)
    
    if not distances:  # 如果列表为空（如 pois 长度 <= 1）
        return 0.0, 0.0
    
    mean_distance = np.mean(distances)
    max_distance = np.max(distances)
    return mean_distance, max_distance

class StandardTrajectoryEncoder(AbstractTrajectoryEncoder):

    def __init__(self, config):
        super().__init__(config)
        self.uid = 0
        self.location2id = {}  # 因为原始数据集中的部分 loc id 不会被使用到因此这里需要重新编码一下
        self.user2id = {}
        self.locid2coord = {}
        self.loc_id = 0
        self.loc_mask = None
        self.tim_max = 47  # 时间编码方式得改变
        self.history_type = self.config['history_type']
        self.feature_dict = {'history_loc': 'int', 'history_tim': 'int',
                             'current_loc': 'int', 'current_tim': 'int',
                             'target': 'int', 'target_tim': 'int', 'uid': 'int', 'mean_dist': 'float', 'max_dist': 'float'
                             }
        if config['evaluate_method'] == 'sample':
            self.feature_dict['neg_loc'] = 'int'
            parameter_list.append('neg_samples')
        parameters_str = ''
        for key in parameter_list:
            if key in self.config:
                parameters_str += '_' + str(self.config[key])
        # 使用动态路径获取libcity根目录
        # 获取当前文件所在目录，然后向上回溯到libcity根目录
        current_file = os.path.abspath(__file__)
        # standard_trajectory_encoder.py -> trajectory_encoder -> dataset -> data -> libcity -> model_lib
        # 需要回到libcity目录，所以向上5层（跳过model_lib）
        libcity_root = os.path.join(os.path.dirname(current_file), '..', '..', '..', '..', 'libcity')
        libcity_root = os.path.normpath(libcity_root)
        cache_dir = os.path.join(libcity_root, 'cache', 'dataset_cache')
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_file_name = os.path.join(cache_dir, 'trajectory_{}.json'.format(parameters_str))
        # 对于这种 history 模式没办法做到 batch
        if self.history_type == 'cut_off':
            # self.config['batch_size'] = 1
            self.feature_dict['history_loc'] = 'array of int'
            self.feature_dict['history_tim'] = 'array of int'
        
        # 使用PROCESS_DATA_INPUT_PATH构建正确的数据路径
        from UniEnv.etc.settings import PROCESS_DATA_INPUT_PATH
        dataset = config.get('dataset', 'agentmove')
        city = config.get('city', 'London')
        geo_file_path = os.path.join(PROCESS_DATA_INPUT_PATH, 'libcity', f'foursquare_{city}', f'foursquare_{city}.geo')
        poi_data = pd.read_csv(geo_file_path)
        self.poi_dict = {}
        for row in poi_data.itertuples():
            self.poi_dict.setdefault(row.geo_id, eval(row.coordinates))
        
        # 预编码所有POI，确保ID分配的一致性
        self._pre_encode_all_pois()

    def _pre_encode_all_pois(self):
        """预编码所有POI，确保训练、验证、测试集使用相同的ID映射"""
        print("Pre-encoding all POIs to ensure consistent ID mapping...")
        # 收集所有POI ID
        all_pois = set()
        for poi_id in self.poi_dict.keys():
            all_pois.add(poi_id)
        
        # 按顺序分配ID
        for poi_id in sorted(all_pois):
            self.location2id[poi_id] = self.loc_id
            self.locid2coord[self.loc_id] = self.poi_dict[poi_id]
            self.loc_id += 1
        
        print(f"Pre-encoded {len(all_pois)} POIs with IDs from 0 to {self.loc_id-1}")

    def _encode_session(self, trajectory):
        locations = [self.location2id[point[4]] for point in trajectory]
        times = [self._time_encode(parse_time(point[2])) for point in trajectory]
        masked = [i for i, point in enumerate(trajectory)
                  if isinstance(point[-1], dict) and point[-1].get("mask_input") is True]
        inputs = locations
        if masked:
            self.loc_mask = self.loc_id + 1  # loc_id itself is reserved for padding.
            inputs = locations.copy()
            for index in masked:
                inputs[index] = self.loc_mask
        return locations, times, inputs

    def encode(self, uid, trajectories, negative_sample=None, training_subsets=None):
        """standard encoder use the same method as DeepMove

        Recode poi id. Encode timestamp with its hour.

        Args:
            uid ([type]): same as AbstractTrajectoryEncoder
            trajectories ([type]): same as AbstractTrajectoryEncoder
                trajectory1 = [
                    (location ID, timestamp, timezone_offset_in_minutes),
                    (location ID, timestamp, timezone_offset_in_minutes),
                    .....
                ]
        """
        encoded_trajectories = []
        history_loc = []
        history_tim = []
        for index, traj in enumerate(trajectories):
            locations, times, inputs = self._encode_session(traj)
            if index > 0:
                # Each view shares the source session's prior history. Only the original
                # session advances history for subsequent predictions.
                views = training_subsets.get(str(index), ()) if training_subsets else ()
                encoded = [(locations, times, inputs)]
                encoded.extend(self._encode_session(view) for view in views)
                for current_loc, current_tim, current_input in encoded:
                    for i in range(len(current_loc) - 1):
                        context = current_input[:i + 1]
                        distance_locations = history_loc + context
                        if self.loc_mask is not None:
                            distance_locations = [loc for loc in distance_locations if loc != self.loc_mask]
                        mean_dist, max_dist = compute_adjacent_poi_distance_stats(distance_locations, self.locid2coord)
                        trace = [history_loc.copy(), history_tim.copy(), context, current_tim[:i + 1],
                                 current_loc[i + 1], current_tim[i + 1], uid, mean_dist, max_dist]
                        if negative_sample is not None:
                            neg_loc = []
                            for neg in negative_sample[index]:
                                if neg in self.location2id:
                                    neg_loc.append(self.location2id[neg])
                                else:
                                    print(f"WARNING: Negative sample POI {neg} not found in pre-encoded POIs")
                            trace.append(neg_loc)
                        encoded_trajectories.append(trace)
            if self.history_type == 'splice':
                history_loc += inputs
                history_tim += times
            else:
                history_loc.append(inputs)
                history_tim.append(times)
        return encoded_trajectories, self.locid2coord

    def gen_data_feature(self):
        loc_pad = self.loc_id
        tim_pad = self.tim_max + 1
        if self.history_type == 'cut_off':
            self.pad_item = {
                'current_loc': loc_pad,
                'current_tim': tim_pad
            }
            # 这种情况下不对 history_loc history_tim 做补齐
        else:
            self.pad_item = {
                'current_loc': loc_pad,
                'history_loc': loc_pad,
                'current_tim': tim_pad,
                'history_tim': tim_pad
            }
        self.data_feature = {
            'loc_size': self.loc_id + 1,
            'tim_size': self.tim_max + 2,
            'uid_size': self.uid,
            'loc_pad': loc_pad,
            'tim_pad': tim_pad
        }
        if self.loc_mask is not None:
            self.data_feature['loc_mask'] = self.loc_mask

    def _time_encode(self, time):
        if time.weekday() in [0, 1, 2, 3, 4]:
            return time.hour
        else:
            return time.hour + 24
