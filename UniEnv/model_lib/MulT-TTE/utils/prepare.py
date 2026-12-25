import json
import os
import pickle

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.nn import SmoothL1Loss, MSELoss
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader
from utils.util import StandardScaler2
from models.MulT_TTE import MulT_TTE


highway = {'living_street':1, 'morotway':2, 'motorway_link':3, 'plannned':4, 'trunk':5, "secondary":6, "trunk_link":7, "tertiary_link":8, "primary":9, "residential":10, "primary_link":11, "unclassified":12, "tertiary":13, "secondary_link":14}
node_type = {'turning_circle':1, 'traffic_signals':2, 'crossing':3, 'motorway_junction':4, "mini_roundabout":5}

def edge_table(edgeinfo, nodeinfo):
    """Per-edge highway type, length and end-node coordinates, indexed by edge ID."""
    ids = np.fromiter(edgeinfo, dtype=np.int64, count=len(edgeinfo))
    table = np.full((ids.max() + 1, 6), np.nan)
    for x, info in edgeinfo.items():
        start, end = nodeinfo.get(info[2]), nodeinfo.get(info[3])
        if start is not None and end is not None:
            table[x] = highway.get(info[0], 0), info[1], start[0], start[1], end[0], end[1]
    return table


# mlm任务的输入link index中需要预测的值不能是本身，否则产生信息泄露，TTE_edge_new_data_end2end_pre更正为TTE_edge_new_data_end2end
def MulT_TTE_collate_func(data, args, info_all):
    edges, scaler, scaler2 = info_all

    time = torch.Tensor([d[-1] for d in data])
    linkids = []
    dateinfo = []
    inds = []
    for ind, l in enumerate(data):
        linkids.append(np.asarray(l[1]))
        dateinfo.append(l[2:5])
        inds.append(l[0])
    lens = np.asarray([len(k) for k in linkids], dtype=np.int16)

    tokens = np.concatenate(linkids)
    links = edges[tokens]
    if np.isnan(links).any():
        raise ValueError("A trajectory uses an edge without network information.")
    # highway, length, length travelled before the edge, date3, gps4
    con_links = np.empty((len(tokens), 1+2+3+4))
    con_links[:, :2] = links[:, :2]
    con_links[:, 2] = np.concatenate([np.cumsum(np.r_[0., k[:-1]]) for k in np.split(links[:, 1], np.cumsum(lens)[:-1])])
    con_links[:, 3:6] = np.repeat(np.asarray(dateinfo, dtype=np.float64), lens, axis=0)
    con_links[:, 6:] = links[:, 2:]
    mask = np.arange(lens.max()) < lens[:, None]

    padded = np.zeros((*mask.shape, 1+2+3+4), dtype=np.float32) #最后一个数是segment embedding维度，需要依据不同的维度更换
    con_links[:, 1:3] = scaler.transform(con_links[:, 1:3])
    con_links[:, 6:10] = scaler2.transform(con_links[:, 6:10])
    padded[mask] = con_links
    rawlinks = np.full(mask.shape, fill_value=args.data_config['edges'] + 1, dtype=np.int16)
    rawlinks[mask] = tokens

    hidden = np.random.random(len(tokens)) <= args.mask_rate
    mask_label = np.full(mask.shape, dtype=np.int16, fill_value=-100)
    mask_label[mask] = np.where(hidden, tokens, -100)

    linkindex = np.full(mask.shape, fill_value=args.data_config['edges'] + 1, dtype=np.int16)
    linkindex[mask] = np.where(hidden, args.data_config['edges'] + 1, tokens)
    mask_encoder = np.zeros(mask.shape, dtype=np.int16)
    mask_encoder[mask] = 1
    return {'links':torch.FloatTensor(padded), 'lens':torch.LongTensor(lens), 'inds': inds, 'mask_label': torch.LongTensor(mask_label),
            "linkindex":torch.LongTensor(linkindex), 'rawlinks': torch.LongTensor(rawlinks),'encoder_attention_mask': torch.LongTensor(mask_encoder)}, time

class BatchSampler:
    def __init__(self, dataset, batch_size):
        self.count = len(dataset)
        self.batch_size = batch_size
        if isinstance(dataset[0], dict):
            self.lengths = [len(d['lats']) for d in dataset]
        elif isinstance(dataset[0][1], list):
            self.lengths = [len(d[1]) for d in dataset]
        else:
            self.lengths = [d[0]['lens'] for d in dataset]
        self.indices = list(range(self.count))

    def __iter__(self):
        '''
        Divide the data into chunks with size = batch_size * 100
        sort by the length in one chunk
        '''
        np.random.shuffle(self.indices)

        chunk_size = self.batch_size * 100

        chunks = (self.count + chunk_size - 1) // chunk_size

        # re-arrange indices to minimize the padding
        for i in range(chunks):
            partial_indices = self.indices[i * chunk_size: (i + 1) * chunk_size]
            partial_indices.sort(key = lambda x: self.lengths[x], reverse = True)
            self.indices[i * chunk_size: (i + 1) * chunk_size] = partial_indices

        # yield batch
        batches = (self.count - 1 + self.batch_size) // self.batch_size

        for i in range(batches):
            yield self.indices[i * self.batch_size: (i + 1) * self.batch_size]

    def __len__(self):
        return (self.count + self.batch_size - 1) // self.batch_size

def load_datadoct_pre(args):
    global info_all
    edgeinfo, nodeinfo, scaler, scaler2 = None, None, None, None
    abspath = os.path.join(os.path.dirname(__file__), "data_config.json")
    with open(abspath) as file:
        data_config = json.load(file)[f"{args.dataset}_MulT_TTE"]
        args.data_config = data_config
    with open(os.path.join(args.data_path,args.data_config['edges_dir']), 'rb') as f:
        edgeinfo = pickle.load(f)
    with open(os.path.join(args.data_path,args.data_config['nodes_dir']), 'rb') as f:
        nodeinfo = pickle.load(f)

    if "porto" in args.dataset:
        scaler = StandardScaler()
        scaler.fit([[0, 0]])
        scaler.mean_ = [107.497195, 3010.37456]
        scaler.scale_ = [131.102877, 2750.78118]
        scaler2 = StandardScaler()
        scaler2.fit([[0, 0, 0, 0]])
        scaler2.mean_ = [-8.62247695, 41.15923239, -8.62256569, 41.15929004]
        scaler2.scale_ = [0.02520552, 0.01236445, 0.02526226, 0.01242564]
    elif "chengdu" in args.dataset:
        scaler = StandardScaler()
        scaler.fit([[0,0]])
        scaler.mean_ = [188.285260, 3969.52982]
        scaler.scale_ = [206.040346, 3658.76429]
        scaler2 = StandardScaler()
        scaler2.fit([[0,0,0,0]])
        scaler2.mean_ = [104.06379941,  30.65844312, 104.06381633,  30.65845601]
        scaler2.scale_ = [0.03480474, 0.02717924, 0.03484908, 0.02719959]
    else:
        raise ValueError("Wrong Dataset Name")

    for transformer in (scaler, scaler2):
        transformer.mean_ = np.asarray(transformer.mean_)
        transformer.scale_ = np.asarray(transformer.scale_)

    info_all = [edge_table(edgeinfo, nodeinfo), scaler, scaler2]


class Datadict(Dataset):
    def __init__(self, inputs):
        self.content = inputs

    def __getitem__(self, idx):
        return self.content[idx]

    def __len__(self):
        return len(self.content)

def load_datadict(args, phases=None, sample_sequences=None, *, inner_ids=None, test_ids=None):
    data = {}
    loader = {}
    if phases is None:
        phases = ['test'] if args.mode == 'test' else ['train', 'val', 'test']

    for phase in phases:
        ids = inner_ids if phase == "val" else test_ids if phase == "test" else None
        filename = "val" if ids is not None else phase
        tdata = np.load(os.path.join(args.data_path, filename + ".npy"), allow_pickle=True)
        if ids is not None:
            tdata = tdata[np.isin(tdata[:, 0].astype(np.int64), ids)]
            if len(tdata) != len(ids):
                raise ValueError("Missing or repeated trajectory IDs.")
        if inner_ids is not None:
            if phase == "train":
                from eval_harness.porto import train_subset
                tdata = train_subset(tdata, sample_sequences)
            data[phase] = tdata
        else:
            data[phase] = tdata[:sample_sequences]
        print(data[phase].shape)

        loader[phase] = DataLoader(Datadict(data[phase]), batch_sampler=BatchSampler(data[phase], args.data_config['batch_size']),
                                       collate_fn=lambda x: eval(args.data_config['collate_fn'])(x, args, info_all),
                                       pin_memory=True)

    if 'test' in phases:
        loader['test'] = DataLoader(Datadict(data['test']), batch_size=args.data_config['batch_size'],
                                    collate_fn=lambda x: eval(args.data_config['collate_fn' ])(x, args, info_all),
                                    shuffle=False, pin_memory=True)
    return loader.copy(), StandardScaler2(mean=args.data_config['time_mean'], std=args.data_config['time_std'])


def create_model(args):
    absPath = os.path.join(os.path.dirname(__file__), "model_config.json")
    with open(absPath) as file:
        model_config = json.load(file)[args.model]
    args.model_config = model_config
    model_config['pad_token_id'] = args.data_config['edges'] + 1
    if "MulT_TTE" in args.model:
        return MulT_TTE(**model_config)

def create_loss(args):
    if args.loss == 'rmse':
        def loss(**kwargs):
            preds = kwargs['predict']
            labels = kwargs['truth']
            rmse = torch.sqrt(torch.mean(torch.pow(preds - labels, 2)))
            return rmse
    elif args.loss == 'mse':
        def loss(**kwargs):
            preds = kwargs['predict']
            labels = kwargs['truth']
            # mse = torch.mean(torch.pow(preds - labels, 2))
            mse = MSELoss(reduction='mean').forward(preds.view(-1), labels)
            return mse
    elif args.loss == 'mape':
        def loss(**kwargs):
            preds = kwargs['predict']
            labels = kwargs['truth']
            mape = torch.mean(torch.abs(preds - labels) / (labels + 0.1))
            return mape
    elif args.loss == 'mae':
        def loss(**kwargs):
            preds = kwargs['predict']
            labels = kwargs['truth']
            mape = torch.mean(torch.abs(preds - labels))
            return mape
    elif args.loss == 'smoothL1':
        def loss(**kwargs):
            preds = kwargs['predict']
            labels = kwargs['truth']
            preds = torch.squeeze(preds, 1)
            smoothL1 = SmoothL1Loss(reduction='mean', beta = args.loss_val).forward(preds, labels)
            return smoothL1

    else:
        raise ValueError("Unknown loss function.")
    return loss


