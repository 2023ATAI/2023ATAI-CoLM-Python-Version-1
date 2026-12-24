# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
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

import torch
import torch.nn as nn
from ...utils import  factory


@factory.MODELS.add_component
class CNNLSTMModel(nn.Module):
    """CNN-LSTM混合模型"""

    def __init__(self, input_size, sequence_length, hidden_dim=128,
                 num_layers=2, out_features=1, dropout_rate=0.3):
        super(CNNLSTMModel, self).__init__()

        # CNN层用于特征提取
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout_rate),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(dropout_rate),
        )

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0
        )

        # 全连接层
        self.fc_layers = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, out_features)
        )

    def forward(self, x):
        # 转换维度: (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.transpose(1, 2)

        # CNN特征提取
        cnn_out = self.conv_layers(x)

        # 转换回LSTM需要的维度
        cnn_out = cnn_out.transpose(1, 2)

        # LSTM处理
        lstm_out, (hidden, cell) = self.lstm(cnn_out)

        # 使用最后一个时间步
        output = self.fc_layers(hidden[-1])

        return output
