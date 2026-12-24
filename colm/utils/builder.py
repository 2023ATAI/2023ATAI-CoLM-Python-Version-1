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

import copy
import yaml
import torch
from typing import Optional
from ..datasets.dataset import DatasetBase
from ..datasets.samplers.sampler import SamplerBase
# from colm.utils.logger import Logger
from colm.utils.config import Config
from colm.utils import factory 
from colm.utils.utils import CachedProperty
from ..utils import global_cache

# from torch.utils.data.sampler import Sampler

class Builder(object):
    """
    The base class for building components. 

    Args:
        config (Config): A Config class.
        comp_list (list, optional): A list of component classes. Default: None
    """

    def __init__(self, config: Config, comp_list: Optional[list]=None):
        super().__init__()
        self.config = config
        self.comp_list = comp_list
    
    def build_component(self, cfg, params_input=None):
        """
        Create Python object, such as model, dataset, etc.
        """
        cfg = copy.deepcopy(cfg)
        if 'type' not in cfg:
            raise RuntimeError(
                "It is not possible to create a component object from {}, as 'type' is not specified.".
                format(cfg))

        class_type = cfg.pop('type')
        com_class = self.load_component_class(class_type)

        params = {}
        for key, val in cfg.items():
            if self.is_meta_type(val):
                params[key] = self.build_component(val)
            elif isinstance(val, list):
                params[key] = [
                    self.build_component(item)
                    if self.is_meta_type(item) else item for item in val
                ]
            else:
                params[key] = val

        if params_input is not None:
            for key in params_input.keys():
                params[key]=params_input[key]

        try:
            obj = self.build_component_impl(com_class, **params)
        except Exception as e:
            if hasattr(com_class, '__name__'):
                com_name = com_class.__name__
            else:
                com_name = ''
            raise RuntimeError(
                f"Tried to create a {com_name} object, but the operation has failed. "
                "Please double check the arguments used to create the object.\n"
                f"The error message is: \n{str(e)}")

        return obj

    def build_component_impl(self, component_class, *args, **kwargs):
        type_ = type(component_class)
        if 'function' == type_.__name__:
            return component_class
        else:
            return component_class(*args, **kwargs)

    def load_component_class(self, class_type):
        for com in self.comp_list:
            if class_type in com.components_dict:
                return com[class_type]
        raise RuntimeError("The specified component ({}) was not found.".format(
            class_type))

    @classmethod
    def is_meta_type(cls, obj):
        # TODO: should we define a protocol (see https://peps.python.org/pep-0544/#defining-a-protocol)
        # to make it more pythonic?
        return isinstance(obj, dict) and 'type' in obj

    @classmethod
    def show_msg(cls, name, cfg):
        msg = 'Use the following config to build {}\n'.format(name)
        msg += str(yaml.dump({name: cfg}, Dumper=yaml.SafeDumper))
        global_cache.logger.info(msg[0:-1])
    
class LandBuilder(Builder):
    """
    This class is responsible for building components for semantic segmentation. 
    """

    def __init__(self, config, comp_list=None):
        if comp_list is None:
            comp_list = [
                factory.MODELS,
                factory.DATASETS,
                factory.SAMPLERS,
                factory.LOSSES
            ]
        super().__init__(config, comp_list)
        self.datasets_forcing = None
        self.datasets_obs = None
        self.sampler_f = None
        self.model = None
        self._loss = {}

    @CachedProperty
    def model_(self) -> dict:
        model_cfg = self.config.config_dic.get('model').copy()
        if not model_cfg:
            raise RuntimeError('No model_resistance specified in the configuration file.')
        if self.model is None:
            self.model = self.build_component(model_cfg)
        return self.model
    
    # @property
    # def model_soil_xxxx(self) -> dict:
    #     model_cfg = self.dic.get('model_soil_xxxx').copy()
    #     if not model_cfg:
    #         raise RuntimeError('No model_xxx specified in the configuration file.')
    #     if not self.model_xxx:
    #         self.model_xxx = self.build_component(model_cfg)
    #     return self.model_xxx
    
    # @property
    # def is_deeplearning(self) -> bool:
    #     return self.is_ai
    
    # @property
    # def is_sampler_resistance(self) -> int:
    #     return self.dic.get('is_sampler_soil_resistance', False)
    
    # @property
    # def is_sampler_xxx(self) -> int:
    #     return self.dic.get('is_sampler_soil_xxxx', False)

    @CachedProperty
    def optimizer(self) -> torch.optim.Optimizer:
        params = self.config.config_dic.get('optimizer')
        #print(params)
        lr = params.get('lr')
        mom = params.get('momentum')
        # args = self.optimizer_args
        optimizer_type = params.pop('type')

        if optimizer_type == 'sgd':
            return torch.optim.SGD(params=self.model.parameters(), lr=lr, momentum=mom)
        elif optimizer_type == 'adam':
            return torch.optim.Adam(params=self.model.parameters(), lr=lr)

        raise RuntimeError('Unknown optimizer type {}.'.format(optimizer_type))
    
    @CachedProperty
    def lr_scheduler(self) -> torch.optim.lr_scheduler:
        # if 'lr_scheduler' not in self.dic.keys:
        #     raise RuntimeError(
        #         'No `lr_scheduler` specified in the configuration file.')
        params = self.config.get('lr_scheduler')

        lr_type = params.pop('type')
        if lr_type == 'StepLR':
            iters = warmup_iters = params.pop('step_size')
            iters = max(iters, 1)
            params.setdefault('optimizer',self.optimizer)
            params.setdefault('step_size', iters)
            params.setdefault('gamma', 0.1)
            params.setdefault('last_epoch', -1)
        lr_sche = getattr(torch.optim.lr_scheduler, lr_type)(**params)
    
        return lr_sche

    @CachedProperty
    def loss_function(self) -> torch.nn.Module:
        loss_cfg = self.config.loss
        # print(loss_cfg)
        if not loss_cfg:
            raise RuntimeError('No loss specified in the configuration file.')

        # losses = dict()
        if len(self._loss) ==0:
            for key, val in loss_cfg.items():
                if key == 'types':
                    self._loss['types'] = []
                    for item in loss_cfg['types']:
                        self._loss['types'].append(self.build_component(item))
                else:
                    self._loss[key] = val
        # print(self._loss)
        # if not self._loss:
        #     self._loss = self._load_object(loss_cfg)
        return self._loss
        
    
    @CachedProperty
    def dataset_forcing(self) -> DatasetBase:
        if self.datasets_forcing is None:
            dataset_cfg = self.config.dataset_forcing_cfg
            assert dataset_cfg != {}, \
                'No datasets_forcing specified in the configuration file.'
            self.show_msg('datasets_forcing', dataset_cfg)
            self.datasets_forcing = self.build_component(dataset_cfg)

        return self.datasets_forcing
    
    @CachedProperty
    def sampler_forcing(self) -> SamplerBase:
        if self.sampler_f is None:
            sampler_cfg = self.config.sampler_cfg
            assert sampler_cfg != {}, \
                'No sampler specified in the configuration file.'
            self.show_msg('sampler', sampler_cfg)
            params = {'len_step':self.dataset_forcing.len_step}
            self.sampler_f = self.build_component(sampler_cfg,params)
        return self.sampler_f

    @CachedProperty
    def dataset_obs(self) -> DatasetBase:
        if self.datasets_obs is None:
            dataset_cfg = self.config.dataset_obs_cfg
            assert dataset_cfg != {}, \
                'No datasets_forcing specified in the configuration file.'
            self.show_msg('datasets_obs', dataset_cfg)
            self.datasets_obs = self.build_component(dataset_cfg)

        return self.datasets_obs

