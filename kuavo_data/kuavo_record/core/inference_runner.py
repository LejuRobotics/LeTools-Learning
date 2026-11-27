# 在独立子进程中加载配置并运行采集推理。

from kuavo_data.kuavo_record import REPO_ROOT, RUNTIME

import argparse
import json
import os
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=1)
def get_managed_policy_client_class():
    import zmq
    from kuavo_deploy.kuavo_service.client import PolicyClient

    class ManagedPolicyClient(PolicyClient):
        def __init__(self, host="localhost", port=5555, task_prompt="robot manipulation", api_token=None):
            instance = os.environ.get("KUAVO_RECORD_INSTANCE")
            managed_port = os.environ.get("KUAVO_RECORD_POLICY_PORT")
            if managed_port:
                if not instance:
                    raise ValueError("Managed model endpoint requires instance identity")
                host, port = "127.0.0.1", int(managed_port)
            self._managed_record_endpoint = bool(managed_port)
            super().__init__(host=host, port=port, task_prompt=task_prompt, api_token=api_token)
            if managed_port:
                try:
                    self.policy.socket.setsockopt(zmq.RCVTIMEO, 15000)
                    self.policy.socket.setsockopt(zmq.SNDTIMEO, 15000)
                    self.policy.socket.setsockopt(zmq.LINGER, 0)
                    identity = self.policy.call_endpoint("record_identity", requires_input=False)
                    if identity != {"instance": instance}:
                        raise RuntimeError("Model server instance does not match the selected preparation")
                except Exception:
                    self.policy.socket.close(linger=0)
                    self.policy.context.term()
                    raise
        def reset(self):
            if not self._managed_record_endpoint:
                return super().reset()
            self._pending_actions.clear()
            response = self.policy.reset_server()
            if not isinstance(response, dict) or response.get("status") != "ok":
                raise RuntimeError("托管模型状态重置失败，拒绝开始下一轮推理")
            return self
    return ManagedPolicyClient


def run(config_path, root, record_topics=None):
    from kuavo_deploy.config import load_kuavo_config
    config = load_kuavo_config(str(config_path), task="dagger")
    cfg = config.inference
    if record_topics is not None:
        if (not isinstance(record_topics, list) or len(record_topics) > 256 or
                any(not isinstance(t, str) or not t.startswith("/") or len(t) > 256 or
                    any(c.isspace() or ord(c) < 32 for c in t) for t in record_topics)):
            raise ValueError("无效的本轮录制话题")
        cfg.rosbag_extra_topics = sorted(set(getattr(cfg, "rosbag_extra_topics", []) + record_topics))
    for name in ("pretrained_path", "go_bag_path"):
        value = getattr(cfg, name)
        if value:
            path = Path(value).expanduser()
            setattr(cfg, name, str(path if path.is_absolute() else root / path))
    if not cfg.pretrained_path and cfg.policy_type != "client":
        cfg.pretrained_path = str(root / "outputs/train" / cfg.task / cfg.method
                                  / cfg.timestamp / f"epoch{cfg.epoch}")
    runtime = root / RUNTIME
    runtime.mkdir(parents=True, exist_ok=True)
    os.chdir(runtime)
    if os.environ.get("KUAVO_RECORD_POLICY_PORT"):
        ManagedPolicyClient = get_managed_policy_client_class()
        from kuavo_deploy.kuavo_service import client
        client.PolicyClient = ManagedPolicyClient
    from kuavo_deploy.src.scripts.script import ArmMove
    arm = ArmMove(config)
    try:
        arm.run()
    finally:
        arm.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在独立子进程中加载配置并运行采集推理。")
    parser.add_argument("--config", required=True)
    parser.add_argument("--record-topics-json", default=None)
    args = parser.parse_args()
    run(Path(args.config).resolve(), REPO_ROOT,
        None if args.record_topics_json is None else json.loads(args.record_topics_json))
