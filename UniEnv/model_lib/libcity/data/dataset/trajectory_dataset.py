import os
import json
import pandas as pd
import math
from tqdm import tqdm
import importlib
from logging import getLogger
from datetime import datetime

from libcity.data.dataset import AbstractDataset
from libcity.utils import parse_time, cal_timeoff, time_to_hours
from libcity.data.utils import generate_dataloader_pad

parameter_list = ['dataset', 'min_session_len', 'min_sessions', "max_session_len",
                  'cut_method', 'window_size', 'min_checkins', 'prompt_num', 'sample_one_traj_of_user']

def time_to_seconds(iso_time):
    # 将ISO格式的时间字符串转换为datetime对象
    dt = datetime.strptime(iso_time, '%Y-%m-%dT%H:%M:%SZ')
    # 计算自Unix纪元以来的秒数
    return int((dt - datetime(2012, 2, 1)).total_seconds())

class TrajectoryDataset(AbstractDataset):

    def __init__(self, args, config):
        self.config = config
        # 使用动态路径
        from UniEnv.etc.settings import PROCESS_DATA_INPUT_PATH
        # 获取libcity根目录
        current_file = os.path.abspath(__file__)
        libcity_root = os.path.join(os.path.dirname(current_file), '..', '..', '..', 'libcity')
        libcity_root = os.path.normpath(libcity_root)
        
        self.cache_file_folder = os.path.join(libcity_root, 'cache', 'dataset_cache')
        os.makedirs(self.cache_file_folder, exist_ok=True)
        
        self.cut_data_cache = os.path.join(self.cache_file_folder, 'cut_traj')
        self.aug_path = args.input_session_path
        for param in parameter_list:
            self.cut_data_cache += '_' + str(self.config[param])
        self.cut_data_cache += '.json'
        self.dataset = self.config.get('dataset', '')
        self.geo_file = self.config.get('geo_file', self.dataset)
        self.dyna_file = self.config.get('dyna_file', self.dataset)
        city = self.config.get('city', 'London')
        # 构建数据路径
        self.data_path = os.path.join(PROCESS_DATA_INPUT_PATH, 'libcity', f'foursquare_{city}')
        self.data = None
        # 加载 encoder
        self.encoder = self.get_encoder()
        self.pad_item = None  # 因为若是使用缓存, pad_item 是记录在缓存文件中的而不是 encoder
        self.logger = getLogger()
        self.aug_name = args.aug_name
        self.use_aug = args.use_aug

    def get_data(self):
        """
        轨迹比较特殊，原子文件中存储的并不是轨迹而是一个一个点，因此需要先对轨迹进行切割
        """
        min_session_len = self.config['min_session_len']
        max_session_len = self.config['max_session_len']
        min_sessions = self.config['min_sessions']
        training_subsets = {}
        if self.data is None:
            if self.config['cache_dataset'] and os.path.exists(self.encoder.cache_file_name):
                # load cache
                f = open(self.encoder.cache_file_name, 'r')
                self.data = json.load(f)
                self.pad_item = self.data['pad_item']
                f.close()
            else:
                if self.use_aug:
                    cut_data = {}
                    # data_path = os.path.join(self.aug_path, self.config['aug_method'])
                    # for file in os.listdir(data_path):
                    #     if file.split("_")[-1] == self.config['item_sample'] + '.json' and file.split("_")[-2] == self.config['time_sort']:
                    #         aug_file = file
                    # data_path = os.path.join(self.aug_path, self.aug_name)
                    for file in os.listdir(self.aug_path):
                        if file == f"{self.aug_name}.json":
                            aug_file = file
                    with open(os.path.join(self.aug_path, aug_file), "r", encoding="utf-8") as f:
                        cut_data_pre = json.load(f)
                    if "training_subsets" in cut_data_pre:
                        training_subsets = cut_data_pre["training_subsets"]
                        cut_data_pre = cut_data_pre["sessions"]
                    for uid, sessions in cut_data_pre.items():
                        uid = int(uid)
                        if uid not in cut_data:
                            cut_data[uid] = []
                        if len(sessions) < min_sessions:
                            continue
                        for session in sessions:
                            if len(session) < min_session_len or len(session) > max_session_len:
                                continue
                            cut_data[uid].append(session)
                else:
                    if os.path.exists(self.cut_data_cache):
                        f = open(self.cut_data_cache, 'r')
                        cut_data = json.load(f)
                        f.close()
                    else:
                        cut_data = self.cutter_filter()
                        if not os.path.exists(self.cache_file_folder):
                            os.makedirs(self.cache_file_folder)
                        with open(self.cut_data_cache, 'w') as f:
                            json.dump(cut_data, f)
            # user 来划，以及按轨迹数来划。
            # TODO: 这里可以设一个参数，现在先按照轨迹数来划吧     
        cut_data = {int(uid): cut_data[uid] for uid in cut_data}
        train_data_raw, eval_data_raw, test_data_raw = self.divide_data(cut_data)
        self.logger.info('finish cut data')
        encoded_data = self.encode_traj(train_data_raw, eval_data_raw, test_data_raw, training_subsets)

        train_data, eval_data, test_data = encoded_data['encoded_data']
        all_data = {}
        result_train = []
        result_val = []
        result_test = []
        for user, data in train_data.items():
            user = int(user)
            all_data.setdefault(user, [])
            all_data[user].append(data)
            result_train += data
            all_data[user].append(eval_data[user])
            result_val += eval_data[user]
            all_data[user].append(test_data[user])
            result_test += test_data[user]
        self.data = {'data_feature': encoded_data['data_feature'],
                     'pad_item': encoded_data['pad_item'],
                     'encoded_data': all_data}
        
        self.pad_item = self.encoder.pad_item
        if self.config['cache_dataset']:
            if not os.path.exists(self.cache_file_folder):
                os.makedirs(self.cache_file_folder)
            with open(self.encoder.cache_file_name, 'w') as f:
                json.dump(encoded_data, f)
        return generate_dataloader_pad(result_train, result_val, result_test,
                                       self.encoder.feature_dict,
                                       self.config['batch_size'],
                                       self.config['num_workers'], self.pad_item,
                                       self.encoder.feature_max_len)

    def get_data_feature(self):
        res = self.data['data_feature']
        res['distance_upper'] = self.config['distance_upper']
        return res

    def cutter_filter(self):
        """
        切割后的轨迹存储格式: (dict)
            {
                uid: [
                    [
                        checkin_record,
                        checkin_record,
                        ...
                    ],
                    [
                        checkin_record,
                        checkin_record,
                        ...
                    ],
                    ...
                ],
                ...
            }
        """
        # load data according to config
        traj = pd.read_csv(os.path.join(
            self.data_path, '{}.dyna'.format(self.dyna_file)))
        # filter inactive poi
        group_location = traj.groupby('location').count()
        filter_location = group_location[group_location['time'] >= self.config['min_checkins']]
        location_index = filter_location.index.tolist()
        traj = traj[traj['location'].isin(location_index)]
        user_set = pd.unique(traj['entity_id'])
        res = {}
        res_loc = {}
        res_time = {}
        min_session_len = self.config['min_session_len']  #单条轨迹最短长度：4
        max_session_len = self.config['max_session_len']  #单条轨迹最长长度：50000
        min_sessions = self.config['min_sessions']  #用户最少轨迹数：3
        window_size = self.config['window_size']
        cut_method = self.config['cut_method']
        traj_num = 0
        if cut_method == 'time_interval':
            # 按照时间窗口进行切割 
            # if self.dataset == 'foursquare_Shanghai_ISP':
            #     # Shanghai_ISP按照日期划分   
            #     for uid in tqdm(user_set, desc="cut and filter trajectory"):
            #         usr_traj = traj[traj['entity_id'] == uid].to_numpy()
            #         sessions = []  # 存放该用户所有的 session
            #         session = []  # 单条轨迹
            #         prev_date = None
            #         for index, row in enumerate(usr_traj):
            #             now_time = parse_time(row[2])
            #             now_date = now_time.day
            #             if index == 0:
            #                 session.append(row.tolist())
            #             else:
            #                 if prev_date == now_date:
            #                     # 还是同一天
            #                     session.append(row.tolist())
            #                 else:
            #                     if len(session) >= min_session_len:
            #                         sessions.append(session)
            #                     session = []
            #                     session.append(row.tolist())
            #             prev_date = now_date
            #         if len(session) >= min_session_len:
            #             sessions.append(session)
            #         if len(sessions) >= min_sessions:
            #             res[int(uid)] = sessions
            #             traj_num += len(sessions)
                        
            # else:
            # 按照时间窗口进行切割   
            for uid in tqdm(user_set, desc="cut and filter trajectory"):
                uid = int(uid)
                usr_traj = traj[traj['entity_id'] == uid].to_numpy()
                # traj_list = [str(y) for y in sorted([int(x) for x in list(usr_traj)])]
                sessions = []  # 存放该用户所有的 session
                time_sessions = []
                loc_sessions = []
                session = []  # 单条轨迹
                time_session = []
                loc_session = []
                for index, row in enumerate(usr_traj):
                    now_time = parse_time(row[2])
                    traj_time = time_to_hours(row[2])
                    if index == 0:
                        session.append(row.tolist())
                        loc_session.append(row[4])
                        time_session.append(traj_time)
                        prev_time = now_time
                    else:
                        time_off = cal_timeoff(now_time, prev_time)
                        if time_off < window_size and time_off >= 0 and len(session) < max_session_len:
                            session.append(row.tolist())
                            loc_session.append(row[4])
                            time_session.append(traj_time)
                        else:
                            if len(session) >= min_session_len:
                                sessions.append(session)
                                time_sessions.append(time_session)
                                loc_sessions.append(loc_session)
                                # traj_num += 1
                                # if sample_one_traj_of_user:
                                #     break
                            session = []   #放弃间隔过大的一部分离散轨迹点（与其他点间隔超出time-window,且数量少于min_session_len）
                            session.append(row.tolist())
                            loc_session = []   
                            loc_session.append(row[4])
                            time_session = []  
                            time_session.append(traj_time)
                    prev_time = now_time
                if len(session) >= min_session_len:
                    sessions.append(session)
                    loc_sessions.append(loc_session)
                    time_sessions.append(time_session)
                if self.dataset == 'foursquare_Shanghai_ISP':
                    min_sessions = 0
                if len(sessions) >= min_sessions:
                    res[str(uid)] = sessions
                    res_time[str(uid)]=time_sessions
                    res_loc[str(uid)]=loc_sessions
                    traj_num += len(sessions)
                    # if traj_num >= prompt_num:
                    #     break
        elif cut_method == 'same_date':
            # 将同一天的 check-in 划为一条轨迹
            for uid in tqdm(user_set, desc="cut and filter trajectory"):
                uid = int(uid)
                usr_traj = traj[traj['entity_id'] == uid].to_numpy()
                sessions = []  # 存放该用户所有的 session
                session = []  # 单条轨迹
                prev_date = None
                for index, row in enumerate(usr_traj):
                    now_time = parse_time(row[2])
                    now_date = now_time.day
                    if index == 0:
                        session.append(row.tolist())
                    else:
                        if prev_date == now_date and len(session) < max_session_len:
                            # 还是同一天
                            session.append(row.tolist())
                        else:
                            if len(session) >= min_session_len:
                                sessions.append(session)
                            session = []
                            session.append(row.tolist())
                    prev_date = now_date
                if len(session) >= min_session_len:
                    sessions.append(session)
                if len(sessions) >= min_sessions:
                    res[str(uid)] = sessions
        else:
            # cut by fix window_len used by STAN
            if max_session_len != window_size:
                raise ValueError('the fixed length window is not equal to max_session_len')
            for uid in tqdm(user_set, desc="cut and filter trajectory"):
                usr_traj = traj[traj['entity_id'] == uid].to_numpy()
                sessions = []  # 存放该用户所有的 session
                session = []  # 单条轨迹
                for index, row in enumerate(usr_traj):
                    if len(session) < window_size:
                        session.append(row.tolist())
                    else:
                        sessions.append(session)
                        session = []
                        session.append(row.tolist())
                if len(session) >= min_session_len:
                    sessions.append(session)
                if len(sessions) >= min_sessions:
                    res[str(uid)] = sessions
        # return res, res_loc, res_time
        return res

    def encode_traj(self, train_data, eval_data, test_data, training_subsets=None):
        """encode the cut trajectory

        Args:
            data (dict): the key is uid, the value is the uid's trajectories. For example:
                {
                    uid: [
                        trajectory1,( [dyna_id, 'trajectory', time, entity_id, location])
                        trajectory2
                    ]
                }
                trajectory1 = [
                    checkin_record,
                    checkin_record,
                    .....
                ]

        Return:
            dict: For example:
                {
                    data_feature: {...},
                    pad_item: {...},
                    encoded_data: {uid: encoded_trajectories}
                }
        """
        encoded_data_train = {}
        encoded_data_val = {}
        encoded_data_test = {}
        for uid in tqdm(train_data, desc="encoding trajectory"):
            uid = int(uid)
            subsets = training_subsets.get(str(uid)) if training_subsets else None
            options = {"training_subsets": subsets} if subsets else {}
            encoded_data_train[uid], _ = self.encoder.encode(uid, train_data[uid], **options)
        for uid in tqdm(eval_data, desc="encoding trajectory"):
            uid = int(uid)
            encoded_data_val[uid], _ = self.encoder.encode(uid, eval_data[uid])
        for uid in tqdm(test_data, desc="encoding trajectory"):
            uid = int(uid)
            encoded_data_test[uid], loc2coord = self.encoder.encode(uid, test_data[uid])

        # 使用动态路径保存loc2coord.json
        from UniEnv.etc.settings import PROCESS_DATA_INPUT_PATH
        city = self.config.get('city', 'London')
        loc2coord_dir = os.path.join(PROCESS_DATA_INPUT_PATH, 'libcity', f'foursquare_{city}')
        os.makedirs(loc2coord_dir, exist_ok=True)
        loc2coord_file = os.path.join(loc2coord_dir, "loc2coord.json")
        if not os.path.exists(loc2coord_file):
            with open(loc2coord_file, 'w', encoding="utf-8") as f:
                json.dump(loc2coord, f, indent=4, ensure_ascii=False)
        
        self.encoder.gen_data_feature()
        return {
            'data_feature': self.encoder.data_feature,
            'pad_item': self.encoder.pad_item,
            'encoded_data': [encoded_data_train, encoded_data_val, encoded_data_test]
        }

    def divide_data(self, cut_data):
        """
        return:
            train_data (list)
            eval_data (list)
            test_data (list)
        """
        min_session_len_test = self.config['min_session_len_test']  #单条轨迹最短长度：4
        max_session_len_test = self.config['max_session_len_test']  #单条轨迹最长长度：10
        sample_one_traj_of_user = self.config['sample_one_traj_of_user']  #新增
        prompt_num = self.config['prompt_num']                             #prompt_num和新增,仅限制测试集
        train_data = {}
        eval_data = {}
        test_data = {}
        train_rate = self.config['train_rate']
        eval_rate = self.config['eval_rate']
        if self.dataset == 'foursquare_Shanghai_ISP':
            train_rate = 0.4
            eval_rate = 0.2
        user_set = cut_data.keys()
        user_list = [int(y) for y in sorted([int(x) for x in list(user_set)])]
        flag = 0
        for uid in tqdm(user_list, desc="dividing data"):
            user_trajectories = cut_data[uid]
            traj_len = len(user_trajectories)
            # if traj_len < 3:
            #     continue
            # 根据 traj_len 来划分 train eval test
            train_num = math.ceil(traj_len * train_rate)
            eval_num = math.ceil(
                traj_len * (train_rate + eval_rate))
            train_data.setdefault(int(uid), user_trajectories[:train_num])
            # if eval_num - train_num > 0:
            #     print(traj_len)
            eval_data.setdefault(int(uid), user_trajectories[train_num:eval_num])
            # test_data += encoded_trajectories[eval_num:]
            test_data_raw = user_trajectories[eval_num:]
            test_data.setdefault(int(uid), [])
            if flag == 0:
                for traj in test_data_raw:
                    test_traj_len = len(traj)
                    if min_session_len_test <= test_traj_len <= max_session_len_test:
                        test_data[int(uid)].append(traj)
                        if sample_one_traj_of_user:
                            break
            if len(test_data) >= prompt_num:
                flag = 1
        valid_users = []
        for user, data in test_data.items():
            if len(data) > 0:
                valid_users.append(user)
        train_data = {user: train_data[user] for user in valid_users} 
        eval_data = {user: eval_data[user] for user in valid_users} 
        test_data = {user: test_data[user] for user in valid_users}  
        return train_data, eval_data, test_data

    def get_encoder(self):
        try:
            return getattr(importlib.import_module('libcity.data.dataset.trajectory_encoder'),
                           self.config['traj_encoder'])(self.config)
        except AttributeError:
            raise AttributeError('trajectory encoder is not found')
