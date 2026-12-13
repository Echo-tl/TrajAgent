import os
import sys

from tqdm import tqdm

import torch
from torch import optim
import numpy as np
import json 
import uuid

from train.train_model import train_model
from utils.prepare import create_model, create_loss
from utils.prepare import load_datadict, load_datadoct_pre
from utils.metric import calculate_metrics
from utils.util import to_var
import time


@torch.no_grad()
def test_model(model, data_loader, args, *, metrics_only=False):
    model.eval()
    predictions = list()
    targets = list()
    inds = list()
    tqdm_loader = tqdm(data_loader)
    for step, (features, truth_data) in enumerate(tqdm_loader):
        if isinstance(features, dict) and 'inds' in features.keys():
            inds.append(features['inds'])
        features = to_var(features, args.device)
        truth_data = to_var(truth_data, args.device)

        outputs, _ = model(features, args)

        targets.append(truth_data.cpu().numpy())
        predictions.append(outputs.cpu().detach().numpy())
    pre2 = np.concatenate(predictions).squeeze()
    tar2 = np.concatenate(targets)
    if len(inds) > 0:
        print(f"test size: {len(inds)}")
        print(f"test traj ids of a batch: {inds[0]}")
        inds = np.concatenate(inds)
    else:
        inds = None
    metric = calculate_metrics(pre2, tar2, args, plot=True, inds=inds)
    if metrics_only:
        return {k: float(metric[k]) for k in ("MAE", "MAPE", "RMSE")}
    print(metric)
    with open(f'{args.absPath}/data/result_{args.model}.txt', 'a') as f:
        f.write(time.strftime("%m/%d %H:%M:%S",time.localtime(time.time())))
        f.write(f"epoch:{args.epochs} lr:{args.lr}\ndataset:{args.dataset} identify:{args.identify}\nloss:{args.loss}\n")
        f.write(f"{args.model_config}\n")
        f.write(f"{args.data_config}\n")
        f.write(f"{metric}\n\n")
        
    results = {
        "MAE":float(metric['MAE']),
        "MAPE":float(metric['MAPE']),
        "RMSE":float(metric['RMSE']),
        "PEARR":float(metric['PEARR']),
        "PEARP":float(metric['PEARP'])
        }
    result_path = args.result_path
    optim_path = args.optim_path
        
    if not os.path.exists(result_path):
        os.makedirs(result_path)

    filename_LLM = f"MulTTTE_{args.dataset}_None_{args.aug_name}_epoch_{int(args.epochs)}_step_{int(args.max_step)}"
    if args.param_op:
        flag = ''.join(str(uuid.uuid4()).split('-'))
        filename_LLM += "_" + flag
        
    if args.param_op:
        with open(args.config_path, 'r') as f:
            model_config = json.load(f)
        results['config'] = model_config
        uuid_path = os.path.dirname(args.config_path)
        save_file = os.path.join(optim_path, '{}.json'.format(filename_LLM))
        with open(os.path.join(uuid_path, 'uuid.json'), 'w') as f:
            json.dump(flag, f)
    else:
        save_file = os.path.join(args.model_folder, "metrics.json")
    with open(save_file,  "w") as f:
        json.dump(results, f, ensure_ascii=False)

    np.save(os.path.join(args.model_folder, "result.npy"), np.asarray([pre2, inds], dtype=object))


def train_main(args):
    if args.model == 'None':
        print('No chosen model')
        sys.exit(0)
    print(f"{args.mode} {args.model}_{args.identify} on {args.dataset}")
    load_datadoct_pre(args)
    data_loaders, scaler = load_datadict(args)

    args.scaler = scaler
    model = create_model(args)
    loss_func = create_loss(args)

    model_folder = f'{args.absPath}/data/save_models/{args.model}_{args.identify}_{args.dataset}'
    args.model_folder = model_folder
    model = model.to(args.device)
    print(f'loss function: {args.loss}')
    print(f'model config: {args.model_config}')
    print(f'data config: {args.data_config}')
    print(f'arg: {args}')
    print(model)
    # 训练
    if args.mode == 'train':
        if os.path.exists(model_folder):
            raise FileExistsError(f"Choose a new --identify to preserve {model_folder}")
        os.makedirs(model_folder, exist_ok=True)

        if args.optim == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=args.lr)
        else:
            raise NotImplementedError()

        train_model(model=model, data_loaders=data_loaders,
                    loss_func=loss_func, optimizer=optimizer,
                    model_folder=model_folder, args=args)
    elif args.mode == 'resume':
        if args.optim == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        else:
            raise NotImplementedError()
        final_model = torch.load(os.path.join(model_folder, 'final_model.pkl'), map_location=args.device)
        start_epoch = final_model['epoch']
        model.load_state_dict(final_model['model_state_dict'], strict=False)
        optimizer.load_state_dict(final_model['optimizer_state_dict'])
        train_model(model=model, data_loaders=data_loaders,
                    loss_func=loss_func, optimizer=optimizer,
                    model_folder=model_folder, args=args, start_epoch=start_epoch)
    print(args.loss)
    print(args.model_config)
    print(args.data_config)
    print(model_folder)
    model.load_state_dict(torch.load(os.path.join(model_folder, 'best_model.pkl'), map_location=args.device)['model_state_dict'], strict=False)
    test_model(model, data_loaders['test'], args)

