import os

# 1. 服务器上的项目绝对路径
BASE_DIR = r"D:\zth\OMW"

# 2. 结果保存和读取的绝对路径
RESULTS_DIR = r"D:\zth\OMW\results"
CHECKPOINTS_DIR = r"D:\zth\OMW\results\checkpoints"
LOGS_DIR = r"D:\zth\OMW\results\logs"

# 3. 使用服务器的 GPU 算力
DEVICE = "cuda:0"

# 强制系统在运行时检查这些文件夹是否存在，不存在就自动创建
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
