#!/usr/bin/env python
# -*- encoding: utf-8 -*-
# @Version : Python 3.6

import argparse
import torch
import os
import random
import json
import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Config(object):
    def __init__(self):
        # get init config
        args, explicit = self.__get_config()
        args.model_name = args.model_name or 'CNN'
        model_dir = Path(args.output_dir) / args.model_name
        if args.mode == 0:
            self.__restore_test_config(args, explicit, model_dir)
        else:
            model_dir.mkdir(parents=True, exist_ok=True)
            log_path = model_dir / 'training_log.jsonl'
            if log_path.is_file() and log_path.stat().st_size > 0:
                raise FileExistsError('This output already contains training results. Choose a new --model_name.')

        for key in args.__dict__:
            setattr(self, key, args.__dict__[key])
        torch.set_num_threads(4)

        # select device
        self.device = None
        if self.cuda >= 0 and torch.cuda.is_available():
            self.device = torch.device('cuda:{}'.format(self.cuda))
        else:
            self.device = torch.device('cpu')

        self.model_dir = str(model_dir)

        # Testing keeps the original training record intact.
        self.__config_backup(args, 'config.json' if self.mode == 1 else 'test_config.json')

        # set the random seed
        self.__set_seed(self.seed)

    def __get_config(self):
        parser = argparse.ArgumentParser()
        parser.description = 'config for models'

        # several key selective parameters
        parser.add_argument('--data_dir', type=str,
                            default=str(ROOT / 'data'),
                            help='dir to load data')
        parser.add_argument('--output_dir', type=str,
                            default=str(ROOT / 'output'),
                            help='dir to save output')

        # word embedding
        parser.add_argument('--embedding_path', type=str,
                            default=str(ROOT / 'embedding' / 'hlbl-embeddings-scaled.EMBEDDING_SIZE=50.txt'),
                            help='pre_trained word embedding')
        parser.add_argument('--word_dim', type=int,
                            default=50,
                            help='dimension of word embedding')

        # train settings
        parser.add_argument('--model_name', type=str,
                            default=None,
                            help='model name')
        parser.add_argument('--mode', type=int,
                            default=1,
                            choices=[0, 1],
                            help='running mode: 1 for training; otherwise testing')
        parser.add_argument('--seed', type=int,
                            default=5782,
                            help='random seed')
        parser.add_argument('--cuda', type=int,
                            default=0,
                            help='num of gpu device, if -1, select cpu')
        parser.add_argument('--epoch', type=int,
                            default=20,
                            help='max epoches during training')
        parser.add_argument('--dev_size', type=int, default=800,
                            help='validation examples split from train.json only')
        parser.add_argument('--refit_full', type=int, choices=[0, 1], default=1,
                            help='after dev selection, retrain all training data for the selected epochs')

        # hyper parameters
        parser.add_argument('--dropout', type=float,
                            default=0.5,
                            help='the possiblity of dropout')
        parser.add_argument('--batch_size', type=int,
                            default=128,
                            help='batch size')
        parser.add_argument('--lr', type=float,
                            default=0.001,
                            help='learning rate')
        parser.add_argument('--max_len', type=int,
                            default=100,
                            help='max length of sentence')
        parser.add_argument('--pos_dis', type=int, default=50,
                            help='max distance of position embedding')
        parser.add_argument('--pos_dim', type=int,
                            default=5,
                            help='dimension of position embedding')
        parser.add_argument('--hidden_size', type=int, default=100,
                            help='the size of linear layer between convolution and classification')

        # hyper parameters for cnn
        parser.add_argument('--filter_num', type=int, default=200,
                            help='the number of filters in convolution')
        parser.add_argument('--window', type=int, default=3,
                            help='the size of window in convolution')

        parser.add_argument('--L2_decay', type=float, default=1e-5,
                            help='L2 weight decay')

        args = parser.parse_args()
        explicit = {item.split('=', 1)[0][2:] for item in sys.argv[1:] if item.startswith('--')}
        return args, explicit

    def __restore_test_config(self, args, explicit, model_dir):
        config_path = model_dir / 'config.json'
        if not config_path.is_file():
            raise FileNotFoundError(f'Training config not found: {config_path}. Select the trained --model_name.')
        with config_path.open('r', encoding='utf-8') as stream:
            saved = json.load(stream)
        runtime_keys = {'mode', 'model_name', 'output_dir', 'cuda'}
        allowed_overrides = runtime_keys | {'batch_size', 'data_dir', 'embedding_path'}
        forbidden = explicit - allowed_overrides
        if forbidden:
            raise ValueError('Test mode restores model settings from config.json; remove: ' +
                             ', '.join('--' + key for key in sorted(forbidden)))
        for key in vars(args):
            if key in runtime_keys or (key in allowed_overrides and key in explicit):
                continue
            if key not in saved:
                raise ValueError(f'Training config is missing {key}: {config_path}')
            setattr(args, key, saved[key])

        # Bundled resources move with the code; explicit paths allow external data.
        source_root = saved.get('code_dir')
        for key in ('data_dir', 'embedding_path'):
            resource = Path(getattr(args, key)).expanduser()
            if key not in explicit and source_root and resource.is_absolute():
                try:
                    resource = ROOT / resource.relative_to(Path(source_root))
                except ValueError:
                    pass  # An external resource keeps its recorded location.
            if not resource.is_absolute():
                resource = (Path.cwd() if key in explicit else ROOT) / resource
            setattr(args, key, str(resource.resolve()))

    def __set_seed(self, seed=1234):
        os.environ['PYTHONHASHSEED'] = '{}'.format(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)  # set seed for cpu
        torch.cuda.manual_seed(seed)  # set seed for current gpu
        torch.cuda.manual_seed_all(seed)  # set seed for all gpu

    def __config_backup(self, args, filename):
        config_backup_path = os.path.join(self.model_dir, filename)
        settings = dict(vars(args), code_dir=str(ROOT))
        for key in ('data_dir', 'embedding_path'):
            settings[key] = str(Path(settings[key]).expanduser().resolve())
        with open(config_backup_path, 'w', encoding='utf-8') as fw:
            json.dump(settings, fw, ensure_ascii=False, indent=2)

    def print_config(self):
        for key in self.__dict__:
            print(key, end=' = ')
            print(self.__dict__[key])


if __name__ == '__main__':
    config = Config()
    config.print_config()
