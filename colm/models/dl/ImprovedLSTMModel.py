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
class ImprovedLSTMModel(nn.Module):
    """改进的LSTM模型"""

    def __init__(self, input_size, hidden_dim=128, num_layers=3, out_features=1,
                 dropout_rate=0.3, bidirectional=False, attention=False):
        super(ImprovedLSTMModel, self).__init__()

        self.hidden_size = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.attention = attention

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # 注意力机制
        if attention:
            self.attention_layer = nn.Sequential(
                nn.Linear(hidden_dim * (2 if bidirectional else 1), 64),
                nn.Tanh(),
                nn.Linear(64, 1)
            )

        # 计算全连接层输入尺寸
        fc_input_size = hidden_dim * (2 if bidirectional else 1)

        # 更深的全连接层
        # 注: 逐 patch 单样本流式前向 (batch=1, train 模式) 下 BatchNorm1d 会报
        # "Expected more than 1 value per channel", 且 batch 统计量在该场景无意义,
        # 改用 LayerNorm (逐样本特征维归一化, 与 batch 大小无关)。
        self.fc_layers = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(fc_input_size, 64),
            nn.ReLU(),
            nn.LayerNorm(64),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.LayerNorm(32),
            nn.Dropout(dropout_rate),
            nn.Linear(32, out_features)
        )

    def forward(self, x):
        # LSTM前向传播
        lstm_out, (hidden, cell) = self.lstm(x)

        if self.attention:
            # 应用注意力机制
            attention_weights = torch.softmax(
                self.attention_layer(lstm_out).squeeze(-1), dim=1
            )
            context_vector = torch.sum(lstm_out * attention_weights.unsqueeze(-1), dim=1)
            output = self.fc_layers(context_vector)
        else:
            # 使用最后一个时间步的输出
            if self.bidirectional:
                output = torch.cat((hidden[-2], hidden[-1]), dim=1)
            else:
                output = hidden[-1]
            output = self.fc_layers(output)

        return output
