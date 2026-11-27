# 协调采集任务的模型准备、录包、推理和结束清理。

from kuavo_data.kuavo_record import REPO_ROOT, INFERENCE_ENTRY, OUTPUTS, LOGS

import json
import logging
from dataclasses import replace
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from .recorder_adapter import RecorderAdapter, Result
from .record_status import RecordStatus

LOG = logging.getLogger(__name__)


def load_config(path):
    from kuavo_deploy.config import load_kuavo_config
    return load_kuavo_config(str(path), task="dagger")


class RecordController:
    def lifecycle_snapshot(self):
        if not self._operation.acquire(blocking=False):
            return None
        try:
            return dict(status=self.state, episodeId=self._episode,
                        taskId=self._task.get("taskId", ""),
                        deviceSn=self._task.get("deviceSn", ""),
                        sessionToken=self._session_token, disconnectStopVersion=1,
                        leaseVersion=1, localPreparationVersion=1, controlIntentVersion=1, modelReuseVersion=1)
        finally:
            self._operation.release()

    def __init__(self, config_path, *, repo_root=None, start_timeout=60,
                 config_loader=load_config, recorder_factory=RecorderAdapter,
                 process_factory=subprocess.Popen):
        if not math.isfinite(start_timeout) or start_timeout <= 0:
            raise ValueError("start_timeout 必须为有限正数")
        self.root = Path(repo_root or REPO_ROOT).resolve()
        self.config_path = Path(config_path).expanduser().resolve()
        self.start_timeout = start_timeout
        self._load_config, self._new_recorder = config_loader, recorder_factory
        self._popen = process_factory
        self._operation = threading.Lock()
        self._feedback = threading.RLock()
        self._ready = threading.Event()
        self._disconnect_stop = threading.Event()
        self._session_token = ""
        self._lease_deadline = None
        self._lease_canceled = False
        self._lease_renewed = threading.Event()
        self._pending_control = None
        self._closing = threading.Event()
        self._monitor_stop = threading.Event()
        self._monitor = None
        self._hold_dir = tempfile.TemporaryDirectory(prefix="dagger-hold-")
        self._hold_session = uuid.uuid4().hex
        self._status = RecordStatus()
        self._status_ok = True
        self.state = "idle"
        self._task = {}
        self._episode = ""
        self._proc = self._recorder = self._log = None
        self._last_action = None
        self._last_result = None
        self._keep_model = False
        self._resource_identity = None
        self._resource_deadline = None
        self.resources = None
        from .local_model_manager import LocalModelManager
        self.local_model_manager = LocalModelManager(self.root, self.config_path, self._load_config)

    def _expire_lease_locked(self):
        if self._lease_deadline is not None and time.monotonic() >= self._lease_deadline:
            LOG.warning("模型采集续期超时: task=%s episode=%s state=%s",
                        self._task.get("taskId", ""), self._episode, self.state)
            self._lease_canceled = True
            self._lease_deadline = None
        return self._lease_canceled

    def _lease_expired(self):
        with self._feedback:
            return self._expire_lease_locked()

    def renew_lease(self, token, task_id):
        with self._feedback:
            if (not isinstance(token, str) or not token or token != self._session_token
                    or task_id != self._task.get("taskId")):
                raise ValueError("续期标识与本轮采集不一致")
            if self._expire_lease_locked() or self._lease_deadline is None:
                return False
            self._lease_deadline = time.monotonic() + 2.0
            self._lease_renewed.set()
            return True

    def renew_resource(self, identity):
        with self._feedback:
            if (not isinstance(identity, dict) or type(identity.get("local")) is not bool
                    or identity != self._resource_identity or self._resource_deadline is None
                    or time.monotonic() >= self._resource_deadline):
                return False
            self._resource_deadline = time.monotonic() + 30.0
            return True

    def prepare_resources(self, data):
        if not self._operation.acquire(blocking=False):
            raise ValueError("采集控制操作正在进行")
        try:
            if self._closing.is_set():
                raise ValueError("采集节点正在退出")
            if data.get("action") in ("prepare_local", "status_local", "cancel_local"):
                if data["action"] == "prepare_local":
                    if self.state not in ("idle", "saved", "canceled"):
                        raise ValueError("请先结束当前采集")
                    if self.resources and self.resources.job and self.resources.job["state"] in ("preparing", "ready", "in_use"):
                        raise ValueError("已有平台模型资源，请先取消准备")
                return self.local_model_manager.handle(data)
            if data.get("action") == "prepare" and self.state not in ("idle", "saved", "canceled"):
                raise ValueError("请先结束当前采集")
            if data.get("action") == "prepare":
                if self.local_model_manager.request and self.local_model_manager.state not in ("canceled", "failed"):
                    raise ValueError("已有本机模型准备，请先取消准备")
                self.local_model_manager.close()
            if self.resources is None:
                from .resource_manager import ResourceManager
                from .platform_model_config import platform_only
                self.resources = ResourceManager(
                    self.root, self._load_config,
                    deploy_config=None if platform_only(self.root) else self.config_path)
            if data.get("action") == "cancel":
                with self.resources.lock:
                    job = self.resources.job
                    if job is None or (data.get("requestId") != job["requestId"]
                                       and job["state"] in ("canceled", "failed")):
                        identity = {}
                        for key in ("requestId", "taskId", "deviceSn"):
                            value = data.get(key)
                            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                                raise ValueError("资源准备缺少有效的 " + key)
                            identity[key] = value
                        if (self.resources.closed or self.state not in ("idle", "saved", "canceled") or
                                (self._proc is not None and self._proc.poll() is None) or
                                (self.resources.thread is not None and self.resources.thread.is_alive()) or
                                (self.resources.server is not None and self.resources.server.poll() is None)):
                            raise ValueError("无法确认资源准备任务已结束")
                        self.resources.used_ids.add(identity["requestId"])
                        return dict(identity, resourceProtocol=2, state="absent", selection={},
                                    message="资源准备任务不存在，当前服务无运行中的采集或资源任务")
            return self.resources.handle(data)
        finally:
            self._operation.release()

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, value):
        self._state = value
        self._observe_status("update_lifecycle", value)

    def _observe_status(self, method, *args):
        try:
            return getattr(self._status, method)(*args)
        except Exception:
            self._status_ok = False
            LOG.exception("采集状态更新失败: %s", method)

    def status_snapshot(self):
        if not self._status_ok:
            return None
        return self._observe_status("snapshot")

    def notify_decision(self, event, *, use_episode_layout=False):
        with self._feedback:
            if (self._episode and event.get("episode_id") == self._episode
                    and event.get("phase") == "end"
                    and event.get("step_completed") is True):
                self._ready.set()
        self._observe_status("on_decision", event, use_episode_layout)

    def _validate_task(self, data, *, start=False):
        if not isinstance(data, dict):
            raise ValueError("data 必须是 JSON 对象")
        for key in ("taskId", "deviceSn"):
            value = data.get(key)
            if start and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"开始采集需要非空字符串 {key}")
            if not start and key in data and value != self._task.get(key):
                raise ValueError(f"{key} 与本轮采集不一致")
        if not start and "episodeId" in data and data["episodeId"] != self._episode:
            raise ValueError("episodeId 与本轮采集不一致")

    def _request(self, action, data):
        if not self._operation.acquire(blocking=False):
            return Result(False, "上一条采集操作尚未完成", "busy")
        try:
            if self._closing.is_set():
                return Result(False, "采集节点正在退出")
            if action != "start":
                data = dict(data)
                data.pop("releaseModel", None)
                if "_controlToken" in data:
                    token = data.pop("_controlToken")
                    if not isinstance(token, str) or not token or token != self._session_token:
                        return Result(False, "结束请求标识与本轮不匹配", "busy")
                data = {key: value for key, value in data.items()
                        if key not in ("_modelResources", "preparationId", "modelId", "versionId",
                                       "deployConfigPath", "modelEntry", "runtimeProfile", "modelSha256", "initBagSha256")}
            else:
                data = {key: value for key, value in data.items() if key != "_modelResources"}
            self._validate_task(data, start=action == "start")
            if action == "start":
                result = self._start(data)
            else:
                result = self._finish(action, data, "user_stop" if action == "stop" else "user_cancel")
            return replace(result, task_id=self._task.get("taskId", ""))
        except Exception as exc:
            LOG.exception("采集请求失败: %s", action)
            return Result(False, str(exc))
        finally:
            self._operation.release()

    def start(self, data):
        return self._request("start", data)

    def stop(self, data):
        if isinstance(data, dict) and "_intentToken" in data:
            return self._control_intent("stop", data)
        if isinstance(data, dict) and "_disconnectToken" in data:
            with self._feedback:
                token = data["_disconnectToken"]
                if not isinstance(token, str) or not token or token != self._session_token:
                    return Result(False, "断线停止标识与本轮不匹配", "busy")
                self._disconnect_stop.set()
            return Result(True, "已登记断线停止请求", "stopping")
        return self._request("stop", data)

    def cancel(self, data):
        if isinstance(data, dict) and "_intentToken" in data:
            return self._control_intent("cancel", data)
        return self._request("cancel", data)

    def _control_intent(self, action, data):
        with self._feedback:
            token = data.get("_intentToken")
            if not isinstance(token, str) or not token or token != self._session_token:
                return Result(False, "停止意图与本轮不匹配", "busy")
            self._validate_task(data)
            if self.state in ("idle", "saved", "canceled"):
                return Result(True, "本轮已结束", self.state)
            if self._pending_control and self._pending_control != action:
                return Result(False, "本轮已有不同的结束请求", "busy")
            if self.state in ("saving", "canceling", "failed") and self._last_action and self._last_action != action:
                return Result(False, "本轮已进入不同的结束流程", "busy")
            if self._expire_lease_locked():
                action = "cancel"
            self._pending_control = action
            self._lease_deadline = None
        return Result(True, "已登记停止意图，等待清理完成", "stopping")

    def _finish_pending(self):
        with self._feedback:
            action = self._pending_control
        if not action:
            return None
        if self._recorder is not None:
            return self._finish(action, {}, "user_stop" if action == "stop" else "user_cancel")
        self._stop_inference("start_canceled")
        self.state = "canceled"
        self._last_action = "cancel"
        self._last_result = Result(True, "执行前已取消，无录包", "canceled")
        return self._last_result

    def _start(self, data):
        if self.state not in ("idle", "saved", "canceled"):
            return Result(False, "已有模型采集或未完成的清理，请先停止或取消", self.state)
        data = dict(data)
        keep_model = data.pop("_keepModel", False)
        if type(keep_model) is not bool:
            raise ValueError("_keepModel 必须是布尔值")
        self._keep_model = False
        token = data.pop("_sessionToken", "")
        if not isinstance(token, str):
            raise ValueError("_sessionToken 必须是字符串")
        lease_ms = data.pop("_leaseTimeoutMs", 0)
        if type(lease_ms) is not int or lease_ms not in (0, 2000) or (lease_ms and not token):
            raise ValueError("续期保护需要非空 sessionToken 和 2000ms 超时")
        from .resource_manager import SELECTORS, ALIASES
        if "_localPreparationId" in data:
            identity = dict(requestId=data["_localPreparationId"], taskId=data.get("taskId"),
                            deviceSn=data.get("deviceSn"))
            if not lease_ms or identity != self.local_model_manager.request:
                raise ValueError("本机准备任务身份不匹配或未启用续期保护")
            if "preparationId" in data or any(key in data for key in (*SELECTORS, *ALIASES)):
                raise ValueError("本机准备不能混用平台模型选择")
        elif self.local_model_manager.request and self.local_model_manager.state not in ("canceled", "failed"):
            raise ValueError("已有本机准备任务，请使用本轮准备标识或先取消")
        self.state = "starting"
        self._task = dict(data)
        self._proc = self._recorder = self._log = None
        self._last_result = self._last_action = None
        with self._feedback:
            self._session_token = token
            self._lease_deadline = time.monotonic() + 2.0 if lease_ms else None
            self._lease_canceled = False
            self._lease_renewed.clear()
            self._pending_control = None
            self._disconnect_stop.clear()
            self._episode = ""
            self._ready.clear()
        try:
            deadline = time.monotonic() + self.start_timeout
            script = self.root / INFERENCE_ENTRY
            config_path = self.config_path
            endpoint = None
            if "_localPreparationId" in data:
                config_path, endpoint = self.local_model_manager.claim_prepared(data)
            elif "preparationId" in data:
                if self.resources is None:
                    raise ValueError("资源准备不存在，服务重启后需要重新准备")
                config_path, selection, endpoint = self.resources.claim(data)
                data = dict(data, _modelResources=selection)
                self._task = dict(data)
            elif any(key in data for key in (*SELECTORS, *ALIASES)):
                raise ValueError("选择平台模型后必须先准备资源并提供 preparationId")
            elif self.resources and self.resources.job and self.resources.job["state"] in ("preparing", "ready", "in_use"):
                raise ValueError("已有平台模型资源，请使用 preparationId 或先取消准备")
            else:
                from .platform_model_config import platform_only
                if platform_only(self.root):
                    raise ValueError("平台模型采集缺少已准备的选择；START_MODEL_RECORD 必须携带 "
                                     "modelId 和 modelVersionId/versionId，由端侧自动准备资源；"
                                     "不能使用本机默认模型代替")
                if self.local_model_manager.closed:
                    from .local_model_manager import LocalModelManager
                    self.local_model_manager = LocalModelManager(self.root, self.config_path, self._load_config)
                local = self.local_model_manager.claim(check_wait=self._check_start_wait,
                                                timeout=max(0, deadline - time.monotonic()))
                if local:
                    config_path, endpoint = local
            if not config_path.is_file() or not script.is_file():
                raise FileNotFoundError("部署配置或推理脚本不存在")
            self._keep_model = bool(keep_model and lease_ms and endpoint)
            if self._keep_model:
                identity = dict(requestId=data.get("_localPreparationId", data.get("preparationId")),
                                taskId=data["taskId"], deviceSn=data["deviceSn"],
                                local="_localPreparationId" in data)
                with self._feedback:
                    self._resource_identity = identity
                    self._resource_deadline = time.monotonic() + 30.0
            config = self._load_config(config_path)
            topics = data.get("_recordTopics", [])
            if (not isinstance(topics, list) or len(topics) > 256 or
                    any(not isinstance(t, str) or not t.startswith("/") or len(t) > 256
                        or any(c.isspace() or ord(c) < 32 for c in t) for t in topics)):
                raise ValueError("端侧录包话题列表无效")
            config.inference.rosbag_extra_topics = sorted(set(
                getattr(config.inference, "rosbag_extra_topics", []) + topics))
            config.inference.rosbag_output_dir = str(self.root / OUTPUTS)
            while lease_ms and not self._lease_renewed.is_set():
                pending = self._finish_pending()
                if pending is not None:
                    return pending
                self._check_start_wait()
                if time.monotonic() >= deadline:
                    raise TimeoutError("等待本轮有效续期超时")
                self._lease_renewed.wait(0.05)
            pending = self._finish_pending()
            if pending is not None:
                return pending
            if self._lease_expired():
                raise RuntimeError("端侧续期超时，取消启动")
            if self._disconnect_stop.is_set():
                raise RuntimeError("平台连接已断开，取消启动")
            self._recorder = self._new_recorder(config, self.root)
            episode = self._recorder.start()
            self._recorder.update_metadata(data)
            with self._feedback:
                self._episode = episode
            env_config = getattr(config, "env", None)
            which_arm = getattr(env_config, "which_arm", "both")
            lower_body_dof = 4 if getattr(env_config, "use_5w_wholebody", False) else 0
            self._observe_status("begin_episode", episode, which_arm, lower_body_dof,
                                 getattr(config.inference, "dagger_waist_on", False),
                                 getattr(env_config, "lowerlock_5w", (0, 0, 0, 0)))
            if self._closing.is_set():
                raise RuntimeError("节点退出，取消启动")
            env = os.environ.copy()
            env.setdefault("JE_ARROW_MALLOC_CONF", "background_thread:false")
            env.setdefault("PYTHONFAULTHANDLER", "1")
            env.setdefault("PYTHONUNBUFFERED", "1")
            entries = [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                       if p and p != str(self.root)]
            env["PYTHONPATH"] = os.pathsep.join([str(self.root), *entries])
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            if endpoint:
                env["KUAVO_RECORD_POLICY_PORT"] = str(endpoint["port"])
                env["KUAVO_RECORD_INSTANCE"] = endpoint["instance"]
            else:
                env.pop("KUAVO_RECORD_POLICY_PORT", None)
                env.pop("KUAVO_RECORD_INSTANCE", None)
            env["DAGGER_EPISODE_ID"] = episode
            env["DAGGER_HOLD_CONTEXT"] = str(Path(self._hold_dir.name) / "hold.json")
            env["DAGGER_HOLD_SESSION"] = self._hold_session
            log_dir = self.root / LOGS
            log_dir.mkdir(parents=True, exist_ok=True)
            self._log = (log_dir / f"{episode}.log").open("w")
            command = [sys.executable, "-m", "kuavo_data.kuavo_record.core.inference_runner", "--config", str(config_path)]
            if "preparationId" in data:
                command.extend(["--record-topics-json", json.dumps(topics)])
            pending = self._finish_pending()
            if pending is not None:
                return pending
            if self._lease_expired():
                return self._cancel_expired_start()
            if self._disconnect_stop.is_set():
                return self._finish("stop", {}, "client_disconnected")
            with self._feedback:
                if not self._pending_control and not self._disconnect_stop.is_set() and not self._expire_lease_locked():
                    self._proc = self._popen(
                        command,
                        cwd=str(self.root), env=env, stdin=subprocess.DEVNULL,
                        stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                pending = self._finish_pending()
                if pending is not None:
                    return pending
                if self._lease_expired():
                    return self._cancel_expired_start()
                if self._disconnect_stop.is_set():
                    return self._finish("stop", {}, "client_disconnected")
                if self._closing.is_set():
                    raise RuntimeError("节点退出，取消启动")
                self._recorder.check_health()
                if self.local_model_manager.failed():
                    raise RuntimeError("本机模型服务在启动采集期间退出")
                if self._ready.is_set():
                    if self._proc.poll() is not None:
                        return self._finish("stop", {}, "task_exit")
                    break
                if self._proc.poll() is not None:
                    raise RuntimeError(f"推理在启动期间退出: {self._proc.returncode}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("未收到本轮模型执行确认，启动超时")
                self._ready.wait(min(0.1, remaining))
            if self._lease_expired():
                return self._cancel_expired_start()
            self.state = "recording"
            return Result(True, f"模型推理和录包已开始，episodeId={episode}",
                          "recording", episode)
        except Exception as exc:
            self._last_action = "cancel"
            with self._feedback:
                self._lease_deadline = None
            try:
                self._stop_inference("startup_error")
                cleanup = self._recorder.cancel("startup_error") if self._recorder else Result(True, "")
                self.state = ("canceled" if self._lease_canceled or self._disconnect_stop.is_set() or self._pending_control
                              else "idle") if cleanup.success else "failed"
                message = f"启动失败: {exc}"
                if not cleanup.success:
                    message += f"；{cleanup.message}"
            except Exception as cleanup_error:
                self.state = "failed"
                message = f"启动失败: {exc}；清理未完成: {cleanup_error}"
            self._close_log()
            self._last_result = Result(False, message, self.state, self._episode)
            return self._last_result

    def _check_start_wait(self):
        if self._closing.is_set():
            raise RuntimeError("节点退出，取消启动")
        if self._lease_expired():
            raise RuntimeError("端侧续期超时（lease_timeout，2秒），取消启动")
        if self._disconnect_stop.is_set():
            raise RuntimeError("平台连接已断开，取消启动")
        if self._pending_control:
            raise RuntimeError("本轮已请求结束或取消")

    def _cancel_expired_start(self):
        result = self._finish("cancel", {}, "lease_timeout")
        return replace(result, success=False,
                       message="启动失败: 端侧续期超时（lease_timeout，2秒），" + result.message)

    def _stop_inference(self, reason, release_model=True):
        if self._recorder is not None:
            try:
                self._recorder.mark_stop(reason)
            except Exception:
                LOG.exception("停止边界标记失败，继续停止推理")
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGUSR2)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.poll() is None:
                raise RuntimeError("推理进程尚未退出")
        if release_model:
            if self.resources:
                self.resources.release()
            self.local_model_manager.release()

    def _close_log(self):
        if self._log is not None and (self._proc is None or self._proc.poll() is not None):
            try:
                self._log.close()
            except OSError:
                LOG.exception("关闭推理日志失败")
            finally:
                self._log = None

    def _finish(self, action, data, reason):
        if self.state in ("saved", "canceled"):
            if action == self._last_action:
                if action == "stop" and data:
                    self._recorder.update_metadata(data)
                return self._last_result
            return Result(False, "本轮已结束，不能改变保存或取消结果", self.state, self._episode)
        if self._recorder is None:
            return Result(False, "没有活动的模型采集", self.state)
        with self._feedback:
            if self._pending_control and self._pending_control != action:
                return Result(False, "本轮已有不同的结束请求", self.state)
            if self._expire_lease_locked():
                action, reason = "cancel", "lease_timeout"
            self._lease_deadline = None
            if action == "stop" and self._last_action == "cancel":
                return Result(False, "本轮已进入取消流程，请重试取消", self.state, self._episode)
            self.state = "saving" if action == "stop" else "canceling"
            self._last_action = action
        keep_model = (self._keep_model and reason in ("user_stop", "user_cancel", "task_exit")
                      and not self._disconnect_stop.is_set() and not self._lease_canceled)
        try:
            if keep_model:
                self._stop_inference(reason, release_model=False)
            else:
                self._stop_inference(reason)
            self._recorder.update_metadata(data)
            if action == "stop":
                code = self._proc.returncode if self._proc is not None else None
                if reason == "model_server_exit":
                    code = code if code else 1
                result = self._recorder.stop_and_save(reason, code)
            else:
                result = self._recorder.cancel(reason)
        except Exception as exc:
            result = Result(False, f"结束采集失败: {exc}", "failed", self._episode)
        if keep_model and (self._proc is None or self._proc.poll() is not None):
            healthy = result.success and self._proc is not None and self._proc.returncode == 0
            try:
                if self.resources:
                    self.resources.release(keep_model=healthy)
                self.local_model_manager.release(keep_model=healthy)
            except Exception as exc:
                result = Result(False, f"模型资源释放失败: {exc}", "failed", self._episode)
        self._close_log()
        self._last_result = result
        self.state = result.status if result.success else "failed"
        return result

    def monitor_once(self):
        self._lease_expired()
        if not self._operation.acquire(blocking=False):
            return
        try:
            if self._pending_control and self.state in ("recording", "failed"):
                self._finish_pending()
                return
            if self._lease_expired() and self.state in ("recording", "failed"):
                self._finish("cancel", {}, "lease_timeout")
                return
            if self._disconnect_stop.is_set() and self.state in ("recording", "failed"):
                action = self._pending_control or ("cancel" if self._last_action == "cancel" else "stop")
                self._finish(action, {}, "client_disconnected")
                return
            if self.state != "recording":
                with self._feedback:
                    expired = (self._resource_deadline is not None
                               and time.monotonic() >= self._resource_deadline)
                    identity = self._resource_identity
                if expired and self.state in ("idle", "saved", "canceled"):
                    if identity and identity["local"]:
                        status = self.local_model_manager.handle(dict(identity, action="cancel_local"))
                    elif identity and self.resources:
                        status = self.resources.handle(dict(identity, action="cancel"))
                    else:
                        return
                    if status.get("state") in ("canceled", "absent"):
                        with self._feedback:
                            if self._resource_identity == identity:
                                self._resource_deadline = None
                return
            reason = "task_exit" if self._proc.poll() is not None else None
            if self.resources and self.resources.server and self.resources.server.poll() is not None:
                reason = "model_server_exit"
            if self.local_model_manager.failed():
                reason = "model_server_exit"
            if reason is None:
                try:
                    self._recorder.check_health()
                except Exception:
                    LOG.exception("录包健康检查失败")
                    reason = "recording_error"
            if reason:
                result = self._finish("stop", {}, reason)
                LOG.info("模型任务结束: %s", result.message)
        finally:
            self._operation.release()

    def start_monitor(self):
        if self._monitor is None:
            def monitor():
                while not self._monitor_stop.wait(0.5):
                    try:
                        self.monitor_once()
                    except Exception:
                        LOG.exception("模型采集监控异常")
            self._monitor = threading.Thread(target=monitor, name="model-record-monitor", daemon=True)
            self._monitor.start()

    def shutdown(self):
        if self.resources:
            self.resources.cancel_event.set()
        self._closing.set()
        self._ready.set()
        self._monitor_stop.set()
        with self._operation:
            if self._recorder is not None and self.state not in ("idle", "saved", "canceled"):
                action = self._pending_control or ("cancel" if self._last_action == "cancel" else "stop")
                result = self._finish(action, {}, "launcher_signal")
                if not result.success:
                    LOG.error("退出清理未完成: %s", result.message)
            self._close_log()
            if self._proc is None or self._proc.poll() is not None:
                self._hold_dir.cleanup()
        if self.resources:
            self.resources.close()
        self.local_model_manager.close()
        if self._monitor is not None and self._monitor is not threading.current_thread():
            self._monitor.join()
