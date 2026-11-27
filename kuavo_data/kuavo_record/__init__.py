# 定义采集包的资源和运行目录。

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]

MODEL_CONFIG = Path("kuavo_data/kuavo_record/model_server.yaml")
RUNTIME = Path("kuavo_data/kuavo_record/runtime")
CACHE = Path("kuavo_data/kuavo_record/cache")
OUTPUTS = Path("kuavo_data/kuavo_record/outputs/dagger")
LOGS = Path("kuavo_data/kuavo_record/log")
INFERENCE_ENTRY = Path("kuavo_data/kuavo_record/core/inference_runner.py")
