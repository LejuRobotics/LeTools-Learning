# 准备本机托管模型并管理加载、使用和释放状态。

from kuavo_data.kuavo_record import MODEL_CONFIG, RUNTIME
import copy
import hashlib
import logging
import os
from pathlib import Path
import threading
import time
import uuid

import yaml

from .resource_cache import snapshot
from .resource_manager import ResourceManager

LOG = logging.getLogger(__name__)


class LocalModelManager:

    def __init__(self, root, deploy_config, loader):
        self.root = Path(root).resolve()
        self.deploy_config = Path(deploy_config).resolve()
        self.loader = loader
        self.settings = self.root / MODEL_CONFIG
        self.lock = threading.RLock()
        self.thread = self.manager = None
        self.signature = None
        self.state = "disabled"
        self.message = ""
        self.in_use = self.closed = False
        self.config = self.directory = None
        self.request = None
        self.used_ids = set()
        self.request_thread = None
        self.cancel_requested = threading.Event()

    def handle(self, data):
        identity = {key: data.get(key) for key in ("requestId", "taskId", "deviceSn")}
        if any(not isinstance(v, str) or not v.strip() or len(v) > 256 for v in identity.values()):
            raise ValueError("本机模型准备标识无效")
        action = data.get("action")
        with self.lock:
            if self.request != identity:
                if self.request and ((self.request_thread and self.request_thread.is_alive()) or
                                     self.in_use or self.state not in ("canceled", "failed") or
                                     (self.manager and self.manager.server and self.manager.server.poll() is None)):
                    raise ValueError("已有另一轮本机模型准备")
                if action == "cancel_local":
                    self.used_ids.add(identity["requestId"])
                    return dict(identity, resourceProtocol=2, state="absent", selection={})
                if action != "prepare_local" or identity["requestId"] in self.used_ids:
                    raise ValueError("本机模型准备不存在或已结束")
                self.request = identity
                self.used_ids.add(identity["requestId"])
                self.closed = self.in_use = False
                self.cancel_requested.clear()
                self.state, self.message = "preparing", "正在检查本机模型"
                self.request_thread = threading.Thread(target=self._prepare_request, daemon=True)
                self.request_thread.start()
            elif action == "cancel_local":
                if self.in_use:
                    raise ValueError("请先停止本轮执行")
                self.cancel_requested.set()
                if self.manager:
                    self.manager.cancel_event.set()
                if self.state != "canceled" and (not self.request_thread or not self.request_thread.is_alive()):
                    self.request_thread = threading.Thread(target=self._cancel_request, daemon=True)
                    self.request_thread.start()
            elif action not in ("prepare_local", "status_local"):
                raise ValueError("未知本机模型准备动作")
            state = "preparing" if self.request_thread and self.request_thread.is_alive() else self.state
            return dict(identity, resourceProtocol=2, state=state, message=self.message, selection={})

    def _cancel_request(self):
        try:
            self.close()
            with self.lock:
                self.state, self.message = "canceled", "本机模型已停止"
        except Exception as exc:
            with self.lock:
                self.state, self.message = "failed", str(exc)

    def _prepare_request(self):
        try:
            if self.manager:
                self.manager.close()
            plan = self._plan()
            if plan is None:
                raise ValueError("本机托管模型未启用或配置不匹配")
            with self.lock:
                if self.closed or self.cancel_requested.is_set():
                    raise RuntimeError("本机模型准备已取消")
                self.signature = plan[0]
                self.manager = ResourceManager(self.root, None)
                self.manager.job = {}
                manager = self.manager
            self._prepare(plan, None, manager)
        except Exception as exc:
            with self.lock:
                self.state, self.message = "failed", str(exc)
        finally:
            if self.cancel_requested.is_set():
                self._cancel_request()

    def claim_prepared(self, data):
        with self.lock:
            identity = dict(requestId=data.get("_localPreparationId"),
                            taskId=data.get("taskId"), deviceSn=data.get("deviceSn"))
            if identity != self.request or self.closed or self.cancel_requested.is_set():
                raise ValueError("本机模型准备与本轮不匹配或已取消")
            if self.request_thread and self.request_thread.is_alive() or self.state != "ready" or self.in_use:
                raise ValueError("本机模型尚未就绪或已使用")
            if self.manager.server is None or self.manager.server.poll() is not None:
                raise ValueError("本机模型服务已退出")
            plan = self._plan()
            if not plan or plan[0] != self.signature:
                raise ValueError("本机配置或模型已变化，请重新准备")
            if snapshot(self.directory, ("server.log",)) != self.prepared_files:
                raise ValueError("已准备的本机部署配置发生变化，请重新准备")
            self.in_use = True
            return self.config, dict(self.manager.job["endpoint"])

    def _path(self, value):
        if not isinstance(value, str) or not value:
            raise ValueError("模型服务配置缺少路径")
        value = os.path.expandvars(value.replace("${REPO_ROOT}", str(self.root)))
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self.root / path).resolve()

    def _plan(self):
        from .platform_model_config import platform_only
        if platform_only(self.root):
            return None
        if not self.settings.is_file():
            return None
        settings_text = self.settings.read_text()
        settings = yaml.safe_load(settings_text)
        if not isinstance(settings, dict) or type(settings.get("enabled", False)) is not bool:
            raise ValueError("model_server.yaml 的 enabled 必须是布尔值")
        if not settings.get("enabled", False):
            return None
        if self._path(settings["deploy_config"]) != self.deploy_config:
            return None
        if self.loader(self.deploy_config).inference.policy_type != "client":
            return None
        server_path = self._path(settings["server_config"])
        server_text = server_path.read_text()
        launcher = yaml.safe_load(server_text)
        profile = settings["profile"]
        block = copy.deepcopy(launcher["adapters"][profile])
        checkpoint = self._path(block["args"]["checkpoint"])
        if checkpoint.is_dir():
            weights = snapshot(checkpoint)
            if not weights:
                raise ValueError("模型权重目录为空")
        elif checkpoint.is_file():
            info = checkpoint.stat()
            weights = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
        else:
            raise ValueError("模型权重路径不存在: " + str(checkpoint))
        block["args"]["checkpoint"] = str(checkpoint)
        if "env" in settings:
            block["env"] = copy.deepcopy(settings["env"])
        if not isinstance(block.get("env", {}), dict):
            raise ValueError("模型服务 env 必须是对象")
        environment = settings.get("environment", {})
        if (not isinstance(environment, dict) or
                any(not isinstance(k, str) or not k or "=" in k or "\x00" in k
                    or not isinstance(v, str) or "\x00" in v for k, v in environment.items())):
            raise ValueError("模型服务 environment 必须是字符串环境变量对象")
        frozen = dict(common=launcher.get("common", {}), adapters={profile: block},
                      record_environment=environment)
        deploy_text = self.deploy_config.read_text()
        base = self.deploy_config.parent / "total" / self.deploy_config.name.replace(".yaml", "_total.yaml")
        if self.deploy_config.parent.name == "total" or self.deploy_config.name.endswith("_total.yaml"):
            base_text = "{}\n"
        else:
            if not base.is_file():
                base = self.root / "configs/deploy/total/deploy_total.yaml"
            base_text = base.read_text() if base.is_file() else "{}\n"
        signature = hashlib.sha256(repr((settings_text, server_text, str(checkpoint), weights,
                                         deploy_text, base_text)).encode()).hexdigest()
        return signature, profile, frozen, deploy_text, base_text

    def refresh(self):
        with self.lock:
            if self.closed or self.in_use:
                return
            if self.thread and self.thread.is_alive():
                return
            try:
                plan = self._plan()
            except Exception as exc:
                if self.state != "failed" or self.message != str(exc):
                    LOG.error("本机模型服务配置不可用: %s", exc)
                self.state, self.message = "failed", str(exc)
                self.signature = None
                return
            signature = plan[0] if plan else None
            if signature == self.signature and self.state in ("ready", "failed", "disabled"):
                if self.state == "ready" and self.manager.server.poll() is not None:
                    self.state, self.message = "failed", "模型服务已退出，请检查 server.log 后重启采集服务"
                return
            previous = self.manager
            self.signature = signature
            self.state = "preparing" if plan else "disabled"
            self.message = "模型服务正在加载，等待本轮启动完成"
            manager = ResourceManager(self.root, None) if plan else None
            if manager:
                manager.job = {}
            self.manager = manager
            self.thread = threading.Thread(target=self._prepare, args=(plan, previous, manager),
                                           name="local-model-loader", daemon=True)
            self.thread.start()

    def _prepare(self, plan, previous, manager):
        try:
            if previous:
                previous.close()
            if plan is None:
                return
            signature, profile, frozen, deploy_text, base_text = plan
            directory = self.root / RUNTIME / "local_models" / uuid.uuid4().hex
            (directory / "total").mkdir(parents=True)
            (directory / "launcher.yaml").write_text(yaml.safe_dump(frozen))
            config = directory / "deploy.yaml"
            config.write_text(deploy_text)
            (directory / "total/deploy_total.yaml").write_text(base_text)
            self.loader(config)
            with self.lock:
                self.directory = directory
                if self.closed or manager.cancel_event.is_set():
                    raise RuntimeError("模型加载已取消")
            LOG.info("正在加载本机模型服务，日志: %s", directory / "server.log")
            manager._start_server(directory, profile)
            latest = self._plan()
            files = snapshot(directory, ("server.log",))
            with self.lock:
                if self.closed or not latest or latest[0] != signature:
                    raise RuntimeError("加载期间配置或模型发生变化，请等待重新加载")
                self.config, self.state, self.message = config, "ready", "本机模型服务已就绪"
                self.prepared_files = files
            LOG.info("本轮模型服务已就绪，继续启动采集")
        except (Exception, SystemExit) as exc:
            if manager:
                manager.close()
            with self.lock:
                self.state, self.message = "failed", str(exc)
            LOG.error("本机模型服务加载失败: %s", exc)

    def claim(self, *, check_wait=None, timeout=60):
        self.refresh()
        deadline = time.monotonic() + timeout
        while self.thread and self.thread.is_alive():
            if check_wait:
                check_wait()
            if time.monotonic() >= deadline:
                raise TimeoutError("模型服务加载超时")
            self.thread.join(min(0.1, max(0, deadline - time.monotonic())))
        if check_wait:
            check_wait()
        with self.lock:
            if self.closed:
                raise ValueError("本机模型服务已关闭")
            if self.in_use:
                raise ValueError("本机模型服务已被本轮采集使用")
            if self.state == "disabled":
                return None
            if self.state != "ready":
                raise ValueError(self.message)
            plan = self._plan()
            if not plan or plan[0] != self.signature:
                raise ValueError("配置或模型已更新，请等待重新加载")
            if self.manager.server.poll() is not None:
                raise ValueError("本机模型服务已退出")
            self.in_use = True
            return self.config, dict(self.manager.job["endpoint"])

    def release(self, keep_model=False):
        with self.lock:
            if (keep_model and not self.closed and not self.cancel_requested.is_set()
                    and self.manager and self.manager.server
                    and self.manager.server.poll() is None):
                self.in_use = False
                self.state, self.message = "ready", "模型已保留，可开始下一轮"
                return
        self.close()
        with self.lock:
            self.in_use = False

    def failed(self):
        with self.lock:
            return bool(self.in_use and self.manager and self.manager.server
                        and self.manager.server.poll() is not None)

    def close(self):
        with self.lock:
            self.closed = True
            self.cancel_requested.set()
            if self.manager:
                self.manager.cancel_event.set()
        if self.thread:
            self.thread.join()
        if self.request_thread and self.request_thread is not threading.current_thread():
            self.request_thread.join()
        if self.manager:
            self.manager.close()
