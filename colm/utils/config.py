# Copyright (c) 2024 ATAI-ccsfu Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import yaml
import codecs
from typing import Dict, Optional
from pathlib import Path

_BASE_KEY = '_base_'

class Config(object):
    """
    Configuration parsing.

    The following hyper-parameters are available in the config file:
        iters: The total training steps.
        train_dataset: A training data config including /home/zjl/data/landmodel.
        val_dataset: A validation data config including /home/zjl/data/landmodel.
        sampler_cfg: SequenceSampler (SequenceSampler,RandomSampler)

    Args:
        path (str) : The path of config file, supports yaml format only.

    """
    def __init__(self, dic_arg):
        path = str(Path(dic_arg.cfg).resolve())
        assert os.path.exists(path), \
            'Config path ({}) does not exist'.format(path)
        assert path.endswith('yml') or path.endswith('yaml'), \
            'Config file ({}) should be yaml format'.format(path)

        self._losses = None
        self.dic = self._parse_from_yaml(path)
        self.dic = self.merge_config_dicts({'learning_rate': dic_arg.learning_rate, 'batch_size': dic_arg.batch_size, "save_interval":dic_arg.save_interval}, self.dic)
    
    @property
    def batch_size(self) -> int:
        return self.dic.get('batch_size', 1)
    
    @property
    def path_root(self) -> str:
        return self.dic.get('path_root')

    @property
    def is_val(self) -> bool:
        return self.dic.get('is_val')

    @property
    def is_pretrain(self) -> bool:
        return self.dic.get('is_pretrain')

    @property
    def is_ai(self) -> bool:
        return self.dic.get('is_ai')

    @property
    def is_ai_simulation(self) -> bool:
        return self.dic.get('is_ai_simulation')

    @property
    def dir_work(self) -> str:
        return self.dic.get('work_dir', './output')

    @property
    def save_interval(self):
        return self.dic.get("save_interval", 50)

    @property
    def path_data(self) -> str:
        return self.dic.get('path_data')

    @property
    def max_epoch(self) -> int:
        return self.dic.get('max_epoch')

    @property
    def file_define(self) -> str:
        return self.dic.get('file_define')
    
    @property
    def file_run(self) -> str:
        return self.dic.get('file_run')
    
    @property
    def file_landmodel(self) -> str:
        return self.dic.get('file_landmodel')
    
    @property
    def file_forcing(self) -> str:
        return self.dic.get('file_forcing')
    
    @property
    def file_history(self) -> str:
        return self.dic.get('file_history')
    
    @property
    def file_simulation(self) -> str:
        return self.dic.get('file_simulation')
    
    @property
    def len_pre(self) -> int:
        return self.dic.get('len_pre', 7)
    
    @property
    def optimizer_args(self) -> dict:
        args = self.dic.get('optimizer', {}).copy()
        if args['type'] == 'sgd':
            args.setdefault('momentum', 0.9)

        return args
    
    @property
    def len_pre(self) -> int:
        return self.dic.get('len_pre', 7)
    
    @property
    def decay_args(self) -> dict:
        args = self.dic.get('learning_rate', {}).get(
            'decay', {'type': 'poly',
                      'power': 0.9}).copy()

        if args['type'] == 'poly':
            args.setdefault('decay_steps', self.epochs)
            args.setdefault('end_lr', 0)

        return args
    
    @property
    def loss(self) -> dict:
        if self._losses is None:
            self._losses = self._prepare_loss('loss')
        return self._losses
    
    @property
    def distill_loss(self) -> dict:
        if not hasattr(self, '_distill_losses'):
            self._distill_losses = self._prepare_loss('distill_loss')
        return self._distill_losses

    def _prepare_loss(self, loss_name):
        """
        Parse the loss parameters and load the loss layers.

        Args:
            loss_name (str): The root name of loss in the yaml file.
        Returns:
            dict: A dict including the loss parameters and layers.
        """
        args = self.dic.get(loss_name, {}).copy()
        if 'types' in args and 'coef' in args:
            len_types = len(args['types'])
            len_coef = len(args['coef'])
            if len_types != len_coef:
                raise ValueError(
                    'The length of types should equal to coef or equal to 1 in loss config, but they are {} and {}.'
                    .format(len_types, len_coef))
        else:
            raise ValueError(
                'Loss config should contain keys of "types" and "coef"')
        
        return args

    @property
    def model(self) -> dict:
        model_cfg = self.dic.get('model').copy()
        if not model_cfg:
            raise RuntimeError('No model specified in the configuration file.')

        # if not self._model:
        #     self._model = self._load_object(model_cfg)
        return model_cfg
    
    @property
    def dataset_forcing_cfg(self) -> Dict:
        return self.dic.get('dataset_forcing', {}).copy()

    @property
    def dataset_obs_cfg(self) -> Dict:
        return self.dic.get('dataset_obs', {}).copy()

    @property
    def sampler_cfg(self) -> Dict:
        return self.dic.get('sampler', {}).copy()

    # TODO merge test_config into val_dataset
    @property
    def test_config(self) -> Dict:
        return self.dic.get('test_config', {}).copy()
    
    @property
    def config_dic(self) -> Dict:
        return self.dic
    
    @classmethod
    def update_config_dict(cls, dic: dict, *args, **kwargs) -> dict:
        return update_config_dict(dic, *args, **kwargs)
    
    @classmethod
    def merge_config_dicts(cls, dic: dict, base_dic: dict) -> dict:
        return merge_config_dicts(dic, base_dic)

    @classmethod
    def _parse_from_yaml(cls, path: str, *args, **kwargs) -> dict:
        return parse_from_yaml(path, *args, **kwargs)
    
def parse_from_yaml(path: str):
    """Parse a yaml file and build config"""
    with codecs.open(path, 'r', 'utf-8') as file:
        dic = yaml.load(file, Loader=yaml.FullLoader)

    if _BASE_KEY in dic:
        base_files = dic.pop(_BASE_KEY)
        if isinstance(base_files, str):
            base_files = [base_files]
        for bf in base_files:
            base_path = (Path(os.path.dirname(path))/Path(bf)).resolve()
            # base_path = os.path.join(os.path.dirname(path), bf)
            base_dic = parse_from_yaml(base_path)
            dic = merge_config_dicts(dic, base_dic)

    return dic

def merge_config_dicts(dic, base_dic):
    """Merge dic to base_dic and return base_dic."""
    base_dic = base_dic.copy()
    dic = dic.copy()

    for key, val in dic.items():
        if isinstance(val, dict) and key in base_dic:
            base_dic[key] = merge_config_dicts(val, base_dic[key])
        else:
            base_dic[key] = val

    return base_dic

def update_config_dict(dic: dict, iters: Optional[int]=None):
    """Update config"""
    # TODO: If the items to update are marked as anchors in the yaml file,
    # we should synchronize the references.
    dic = dic.copy()

    if iters:
        dic['iters'] = iters

    return dic