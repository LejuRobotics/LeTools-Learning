# 启动托管模型服务，提供实例身份查询并监控父进程。

import argparse
import os
from pathlib import Path
import runpy
import signal
import sys
import threading

from kuavo_data.kuavo_record import REPO_ROOT


def register_selected_openpi_config(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--adapter")
    parser.add_argument("--policy_config_name")
    parser.add_argument("--model_repo_root", default="")
    args, _ = parser.parse_known_args(argv)
    if args.adapter != "openpi" or args.policy_config_name != "pi05_zhiqiang_both":
        return

    from kuavo_server.adapters.openpi import _ensure_repo_import_paths, _resolve_repo_root
    _ensure_repo_import_paths(_resolve_repo_root(args.model_repo_root))
    from openpi.models import pi0_config
    from openpi.training import config

    if args.policy_config_name in config._CONFIGS_DICT:
        return
    config._CONFIGS_DICT[args.policy_config_name] = config.TrainConfig(
        name=args.policy_config_name,
        model=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=50),
        data=config.LeRobotKuavoDataConfig(
            repo_id="zhiqiang_both_trim5s",
            assets=config.AssetsConfig(asset_id="zhiqiang_both_trim5s_clean"),
            base_config=config.DataConfig(prompt_from_task=True),
            arm_joint_dim=7,
            end_effector_dim=1,
            lower_body_joint_dim=4,
            extra_delta_transform=True,
        ),
    )


def main():
    from kuavo_server import runtime

    original = runtime.ModelInferenceServer

    class ManagedServer(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            instance = os.environ["KUAVO_RECORD_INSTANCE"]
            self.register_endpoint("record_identity", lambda: {"instance": instance}, requires_input=False)

    parent = int(os.environ["KUAVO_RECORD_PARENT_PID"])
    def watch_parent():
        while True:
            threading.Event().wait(1)
            try:
                started = Path(f"/proc/{parent}/stat").read_text().rsplit(")", 1)[1].split()[19]
                if started == os.environ["KUAVO_RECORD_PARENT_START"]:
                    continue
            except FileNotFoundError:
                pass
            os.killpg(os.getpgrp(), signal.SIGTERM)
            return
    threading.Thread(target=watch_parent, daemon=True).start()
    if "openpi" in sys.argv:
        register_selected_openpi_config(sys.argv[1:])
    runtime.ModelInferenceServer = ManagedServer
    runpy.run_path(str(REPO_ROOT / "kuavo_server/serve.py"), run_name="__main__")


if __name__ == "__main__":
    main()
