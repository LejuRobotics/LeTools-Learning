#!/usr/bin/env python3
# 按平台选择将本地模型、配置和初始化轨迹导入缓存。
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kuavo_data.kuavo_record import REPO_ROOT, RUNTIME, CACHE

MODEL_PATH = Path("/path/to/model")
BAG_PATH = Path("/path/to/init.bag")
CONFIG_PATH = Path("/path/to/model_config.yaml")


def create_cache():
    selection_path = REPO_ROOT / RUNTIME / "platform_selection.json"
    if not selection_path.is_file():
        raise ValueError("尚未记录平台模型选择。请先部署更新后的服务，在平台对目标模型发起一次"
                         "模型辅助采集，随后取消采集并停止服务，再运行本脚本；不需要等下载完成。")
    if selection_path.stat().st_size > 32768:
        raise ValueError("已记录的平台模型选择文件过大")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if not isinstance(selection, dict):
        raise ValueError("已记录的平台模型选择无效，请重新在平台选择目标模型")
    from kuavo_data.kuavo_record.core.resource_cache import import_resources
    print("使用平台最近一次选择：模型 " + str(selection.get("modelId", ""))
          + "，版本 " + str(selection.get("versionId", selection.get("modelVersionId", ""))), flush=True)
    return import_resources(REPO_ROOT, selection,
                            model=MODEL_PATH, bag=BAG_PATH, config=CONFIG_PATH)


def main():
    try:
        paths = create_cache()
    except (OSError, ValueError, RuntimeError) as error:
        print("缓存生成失败：" + str(error), file=sys.stderr)
        return 1
    print("缓存已生成：" + str(REPO_ROOT / CACHE))
    for kind, path in paths.items():
        print(kind + ": " + str(path))
    print("启动服务后，在平台选择完全相同的模型版本和资源标识即可复用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
