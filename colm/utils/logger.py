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
import sys
import time
import logging

# Windows 控制台默认 GBK 编码, 输出含非 GBK 字符时会报
# UnicodeEncodeError。强制 stdout 使用 UTF-8 输出。
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

#ERROR+INFO are always displayed in Log, while WARNING or DEBUG can be optionally displayed.
# 0: ERROR+INFO; 1: ERROR+INFO+WARNING; 2：ERROR+INFO+DEBUG; 3: ERROR+INFO+WARNING+DEBUG
levels = {0: 7, 1: 2, 2: 3, 3: 5}

# 0: ERROR; 1: WARNING; 2: INFO; 3: DEBUG
levels_str = {0: 'ERROR', 1: 'WARNING', 2: 'INFO', 3: 'DEBUG'}


class Logger:
    # global log level


    def __init__(self, log_file='train.log', log_level=logging.DEBUG, levellog=3):
        self.level_log = levellog
        # 创建一个日志记录器
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        # 将处理器添加到日志记录器
        if self.logger.handlers:
            return

        # 创建文件处理器
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)

        # 定义日志格式
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

    def log(self, level=2, message=""):
        current_time = time.time()
        time_array = time.localtime(current_time)
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time_array)
        os.system("")
        print("{} [{}]\t{}".format(current_time, levels_str[level], message)
              .encode("utf-8").decode("latin1"))

    # @classmethod
    def debug(self, message="", islog=True):
        l = levels[self.level_log]
        if 15 % l == 0:
            self.logger.debug(message)
            self.log(3, '\033[34m' + message + '\033[0m')

    # @classmethod
    def info(self, message="", islog=True):
        if islog:
            self.logger.info(message)
        self.log(2, message)

    # @classmethod
    def info_underline(self, message="", islog=True):
        if islog:
            self.logger.info(message)
        self.log(2, '\033[4m' + message + '\033[0m')

    # @classmethod
    def info_important(self, message="", islog=True):
        if islog:
            self.logger.info(message)
        self.log(2, '\033[32m' + message + '\033[0m')

    # @classmethod
    def warning(self, message="", islog=True):
        l = levels[self.level_log]
        if 10 % l == 0:
            if islog:
                self.logger.warning(message)
            self.log(1, '\033[33m' + message + '\033[0m')

    # @classmethod
    def error(self, message="", islog=True):
        self.logger.error(message)
        self.log(0, '\033[31m' + message + '\033[0m')

# class Logger:
#
#     # global log level
#     level_log= 3
#
#     logger = None
#
#     def __init__(self, log_file='train.log', log_level=logging.DEBUG, levellog=3):
#         level_log = levellog
#         # 创建一个日志记录器
#         Logger.logger = logging.getLogger(__name__)
#         Logger.logger.setLevel(log_level)
#
#         # 创建文件处理器
#         file_handler = logging.FileHandler(log_file)
#         file_handler.setLevel(log_level)
#
#         # 定义日志格式
#         formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
#         file_handler.setFormatter(formatter)
#
#         # 将处理器添加到日志记录器
#         Logger.logger.addHandler(file_handler)
#
#     def log(self,level=2, message=""):
#         current_time = time.time()
#         time_array = time.localtime(current_time)
#         current_time = time.strftime("%Y-%m-%d %H:%M:%S", time_array)
#         os.system("")
#         print("{} [{}]\t{}".format(current_time, levels_str[level], message)
#                 .encode("utf-8").decode("latin1"))
#
#     @classmethod
#     def debug(cls, message="", islog=True):
#         l = levels[cls.level_log]
#         if 15%l==0:
#             cls.logger.debug(message)
#             cls().log(3, '\033[34m'+message+'\033[0m')
#
#     @classmethod
#     def info(cls, message="", islog=True):
#         if islog:
#             cls.logger.info(message)
#         cls().log(2, message)
#
#     @classmethod
#     def info_underline(cls, message="", islog=True):
#         if islog:
#             cls.logger.info(message)
#         cls().log(2, '\033[4m'+message+'\033[0m')
#
#     @classmethod
#     def info_important(cls, message="", islog=True):
#         if islog:
#             cls.logger.info(message)
#         cls().log(2, '\033[32m'+message+'\033[0m')
#
#     @classmethod
#     def warning(cls, message="", islog=True):
#         l = levels[cls.level_log]
#         if 10%l==0:
#             if islog:
#                 cls.logger.warning(message)
#             cls().log(1, '\033[33m'+message+'\033[0m')
#
#     @classmethod
#     def error(cls, message="", islog=True):
#         cls.logger.error(message)
#         cls().log(0, '\033[31m'+message+'\033[0m')
  
