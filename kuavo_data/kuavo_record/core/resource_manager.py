# 准备平台资源，生成采集配置并管理托管模型服务。

from kuavo_data.kuavo_record import RUNTIME
import copy
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import stat
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from .resource_cache import ResourceCache, snapshot, file_digest
from .platform_model_config import (ModelConfigError, parse_platform_model_config,
                                    resolve_local_init_bag_override, resolve_platform_deploy_config)

LOG = logging.getLogger(__name__)


SELECTORS = ("modelId", "versionId", "configSource", "configFormat", "deployConfigPath", "modelEntry",
             "runtimeProfile", "modelHash", "configHash", "initBagHash", "modelSha256",
             "configSha256", "initBagSha256", "useInitBag")
ALIASES = {"modelVersionId": "versionId", "modelConfigFileHash": "configHash", "bagHash": "initBagHash"}


def normalize_selection(data):
    data = dict(data)
    for alias, canonical in ALIASES.items():
        if alias in data:
            if data.get(canonical) and data[alias] != data[canonical]:
                raise ValueError("资源选择字段冲突: " + canonical)
            data[canonical] = data[alias]
    selection = {key: data.get(key, "") for key in SELECTORS}
    selection["configSource"] = data.get("configSource") or ("package" if data.get("deployConfigPath") else "platform")
    selection["configFormat"] = data.get("configFormat") or "profile"
    use_bag = data.get("useInitBag", bool(data.get("initBagHash") or data.get("initBagSha256")))
    if use_bag not in (True, False, "true", "false") or isinstance(use_bag, (int, float)) and not isinstance(use_bag, bool):
        raise ValueError("useInitBag 必须是布尔值或 true/false 字符串")
    selection["useInitBag"] = "true" if use_bag in (True, "true") else "false"
    if selection["useInitBag"] == "false" and (data.get("initBagHash") or data.get("initBagSha256")):
        raise ValueError("未选择初始化轨迹时不能提供轨迹摘要")
    for key, value in selection.items():
        if not isinstance(value, str) or len(value) > 512 or any(ord(c) < 32 for c in value):
            raise ValueError("无效的资源选择字段: " + key)
    for key in ("modelId", "versionId"):
        if not selection[key].strip() or len(selection[key]) > 256:
            raise ValueError("资源准备缺少有效的 " + key)
    if selection["configSource"] not in ("package", "platform") or selection["configFormat"] not in ("profile", "full"):
        raise ValueError("配置来源或格式无效")
    if selection["configSource"] == "package":
        relative_path(selection["deployConfigPath"])
    elif selection["deployConfigPath"]:
        raise ValueError("平台独立配置不能同时指定包内配置路径")
    if selection["modelEntry"] and selection["modelEntry"] != ".":
        relative_path(selection["modelEntry"])
    for sha_key, token_key in (("modelSha256", "modelHash"), ("configSha256", "configHash"),
                               ("initBagSha256", "initBagHash")):
        if sha_key in data:
            selection[sha_key] = checksum(data[sha_key])
        token = selection[token_key]
        if re.fullmatch(r"[0-9a-fA-F]{64}", token):
            if selection[sha_key] and selection[sha_key] != token.lower():
                raise ValueError("资源摘要字段冲突: " + sha_key)
            selection[sha_key] = token.lower()
    return selection


def relative_path(value):
    if not isinstance(value, str) or not value or len(value) > 512 or "\\" in value:
        raise ValueError("无效的模型包内路径")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in ("..", ".", "") for p in value.split("/")) or "\x00" in value:
        raise ValueError("模型包内路径不能越界")
    return path


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def checksum(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("平台资源必须提供真实 SHA-256，不能使用版本变化标记")
    return value.lower()


def checked_url(value):
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in ("https", "http") or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("资源下载地址必须是 HTTP(S) 地址")
    return value


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        checked_url(newurl)
        if req.type == "https" and urllib.parse.urlsplit(newurl).scheme != "https":
            raise ValueError("拒绝降级到 HTTP 的资源重定向")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, target, expected, canceled, *, progress=None):
    expected = checksum(expected) if expected else ""
    actual = hashlib.sha256()
    opener = urllib.request.build_opener(SafeRedirect())
    with opener.open(checked_url(url), timeout=15) as response, target.open("xb") as output:
        length = getattr(response, "headers", {}).get("Content-Length", "")
        total = int(length) if str(length).isdigit() else 0
        received, next_log = 0, 0.0
        if progress:
            progress(received, total)
        while True:
            if canceled.is_set():
                raise RuntimeError("资源准备已取消")
            block = response.read(1024 * 1024)
            if not block:
                break
            if shutil.disk_usage(target.parent).free < len(block) + 512 * 1024 * 1024:
                raise RuntimeError("资源下载空间不足")
            if target.name == "deploy.yaml" and output.tell() + len(block) > 1024 * 1024:
                raise ValueError("部署配置过大")
            output.write(block)
            actual.update(block)
            received += len(block)
            if time.monotonic() >= next_log:
                LOG.info("资源下载 %s: %.1f MiB%s", target.name, received / 2**20,
                         " / %.1f MiB (%.1f%%)" % (total / 2**20, received * 100 / total) if total else "")
                if progress:
                    progress(received, total)
                next_log = time.monotonic() + 5
        output.flush()
        os.fsync(output.fileno())
    if expected and actual.hexdigest() != expected:
        raise ValueError("资源 SHA-256 校验失败")
    if progress:
        progress(received, total)
    LOG.info("资源下载和校验完成 %s: %.1f MiB", target.name, received / 2**20)


def unpack(archive, target, canceled):
    with zipfile.ZipFile(archive) as source:
        entries = source.infolist()
        if len(entries) > 100000:
            raise ValueError("模型包文件数过多")
        total = sum(item.file_size for item in entries)
        if total + 512 * 1024 * 1024 > shutil.disk_usage(target.parent).free:
            raise ValueError("模型包解压空间不足")
        names = set()
        for item in entries:
            path = relative_path(item.filename.rstrip("/"))
            mode = item.external_attr >> 16
            if (str(path) in names or item.flag_bits & 1 or
                    stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise ValueError("模型包包含重复文件、加密文件或特殊文件")
            names.add(str(path))
            destination = target.joinpath(*path.parts)
            if item.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as src, destination.open("xb") as out:
                while True:
                    if canceled.is_set():
                        raise RuntimeError("资源准备已取消")
                    block = src.read(1024 * 1024)
                    if not block:
                        break
                    out.write(block)


def normalize_deploy_yaml(text):
    import yaml
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("部署 YAML 必须是非空对象")
    server = raw.pop("model_server", None)
    if server is not None:
        from .platform_model_config import validate_model_server_selection
        server = validate_model_server_selection(server)
    if "env" in raw or "inference" in raw:
        if not isinstance(raw.get("inference"), dict) or not isinstance(raw.get("env", {}), dict):
            raise ValueError("部署 YAML 必须包含 inference 对象，env 必须是对象")
        if set(raw) - {"env", "inference"}:
            raise ValueError("部署配置不能混用平铺字段和 env/inference 对象")
        return dict(raw, model_server=server) if server is not None else raw
    from kuavo_deploy.config import ConfigEnv, ConfigInference
    env, inference = {}, {}
    for key, value in raw.items():
        if key in ConfigEnv.__dataclass_fields__ or key in ("5w_wholebody", "5w_base_move", "5w_lowerlock"):
            env[key] = value
        elif key in ConfigInference.__dataclass_fields__:
            inference[key] = value
        else:
            raise ValueError("部署配置包含无法识别的字段: " + str(key))
    if not inference:
        raise ValueError("部署配置缺少推理参数")
    result = {"env": env, "inference": inference}
    if server is not None:
        result["model_server"] = server
    return result


def select_model(package, entry):
    if entry:
        path = package if entry == "." else package.joinpath(*relative_path(entry).parts)
        if not path.exists() or (path.is_dir() and not any(p.is_file() for p in path.rglob("*"))):
            raise ValueError("模型包缺少所选权重路径或目录为空")
        return path
    candidates = [p.parent for p in package.rglob("config.json")
                  if any((p.parent / name).is_file() for name in
                         ("model.safetensors", "pytorch_model.bin", "adapter_model.safetensors", "adapter_model.bin"))]
    candidates.extend(p.parent for p in package.rglob("params") if p.is_dir() and
                      ((p / "_METADATA").is_file() or (p / "manifest.ocdbt").is_file()))
    candidates = sorted(set(candidates))
    if not candidates:
        candidates = [p for p in package.rglob("*") if p.is_file() and p.suffix in (".pt", ".pth")]
    if len(candidates) != 1:
        raise ValueError("无法唯一确定模型权重，请提供包内 modelEntry")
    return candidates[0]


def validate_platform_recording_config(root, request, text):
    raw = parse_platform_model_config(text)
    if resolve_platform_deploy_config(root, request, raw) is None:
        return normalize_deploy_yaml(text)
    return raw


def prepare_recording_config(root, directory, request, loader, deploy_config=None, local_bag_override=None):
    import yaml
    resources = request.get("_cachePaths", {})
    package = resources.get("model", directory / "package")
    source = (resources["config"] / "deploy.yaml" if "config" in resources else
              package.joinpath(*relative_path(request["deployConfigPath"]).parts))
    model = select_model(package, request.get("modelEntry", "")) if resources else package.joinpath(*relative_path(request["modelEntry"]).parts)
    if not source.is_file() or not model.exists():
        raise ValueError("模型包缺少所选部署配置或权重路径")
    if source.stat().st_size > 1024 * 1024:
        raise ValueError("部署配置过大")
    local_collection = deploy_config is not None
    if deploy_config is None:
        deploy_config = resolve_platform_deploy_config(root, request, parse_platform_model_config(source.read_text()))
    if deploy_config is None:
        raw = normalize_deploy_yaml(source.read_text())
        selected_server = raw.pop("model_server", None)
    else:
        from .platform_model_config import resolve_model_server_selection
        selected_server = resolve_model_server_selection(root, request, parse_platform_model_config(source.read_text()))
        source = Path(deploy_config).resolve()
        if not source.is_file() or source.stat().st_size > 1024 * 1024:
            raise ValueError("本地采集 YAML 不存在或过大")
        raw = normalize_deploy_yaml(source.read_text())
        raw.pop("model_server", None)
        raw["inference"]["policy_type"] = "client"
    base = source.parent / "total" / source.name.replace(".yaml", "_total.yaml")
    if ((deploy_config is None and request.get("configFormat") == "full") or
            source.parent.name == "total" or source.name.endswith("_total.yaml")):
        base_text = "{}\n"
    else:
        if not base.is_file():
            base = root / "configs/deploy/total/deploy_total.yaml"
        base_text = base.read_text() if base.is_file() else "{}\n"
    runtime = directory / "config"
    (runtime / "total").mkdir(parents=True)
    (runtime / "total/deploy_total.yaml").write_text(base_text)
    cfg = raw["inference"]
    cfg["pretrained_path"] = str(model)
    if "bag" in resources:
        cfg["go_bag_path"] = str(resources["bag"] / "init.bag")
    elif local_collection:
        overridden, bag = local_bag_override if local_bag_override is not None else resolve_local_init_bag_override(root)
        if overridden:
            cfg["go_bag_path"] = str(bag) if bag is not None else None
    else:
        cfg["go_bag_path"] = str(directory / "init.bag") if request.get("initBagSha256") else None
    path = runtime / "deploy.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
    effective = loader(path)
    profile = request.get("runtimeProfile", "")
    if effective.inference.policy_type == "client":
        from .platform_model_config import write_frozen_model_server_config
        write_frozen_model_server_config(root, directory, profile, selected_server, model, effective)
    elif profile or selected_server is not None:
        raise ValueError("直接加载模型时不能指定 runtimeProfile")
    return path


class ResourceManager:
    def __init__(self, root, loader, *, deploy_config=None):
        self.root, self.loader = Path(root).resolve(), loader
        self.deploy_config = Path(deploy_config).resolve() if deploy_config is not None else None
        self.lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.thread = None
        self.job = None
        self.server = None
        self.server_log = None
        self.closed = False
        self.cache = ResourceCache(self.root)
        self.used_ids = set()
        self.urls_ready = threading.Event()

    def _phase(self, message):
        with self.lock:
            self.job["message"] = message
            self.job.pop("downloadProgress", None)

    def _download(self, kind, url, target, expected, canceled):
        label = {"model": "模型", "config": "模型配置", "bag": "初始化轨迹"}[kind]

        def progress(received, total):
            percent = round(min(100.0, received * 100 / total), 1) if total else None
            detail = ("%.1f%%" % percent if percent is not None else
                      "已下载 %.1f MiB" % (received / 2**20))
            with self.lock:
                self.job.update(message=label + "下载中：" + detail,
                                downloadProgress=dict(resource=kind, receivedBytes=received,
                                                      totalBytes=total, percent=percent))

        download(url, target, expected, canceled, progress=progress)
        self._phase(label + "下载完成，正在" + ("解压和校验" if kind == "model" else "校验"))

    def _status(self):
        if self.job is None:
            raise ValueError("没有资源准备任务")
        result = {key: copy.deepcopy(self.job[key]) for key in
                  ("requestId", "taskId", "deviceSn", "state", "message", "selection")}
        result["resourceProtocol"] = 2
        if "downloadProgress" in self.job:
            result["downloadProgress"] = copy.deepcopy(self.job["downloadProgress"])
        if self.job["state"] == "preparing" and self.job.get("missing"):
            result.update(missing=list(self.job["missing"]), resourceToken=self.job["resourceToken"])
        return result

    def handle(self, data):
        with self.lock:
            if self.closed:
                raise ValueError("资源服务已关闭")
            action = data.get("action")
            if action == "prepare":
                return self._prepare(data)
            if self.job is None or any(data.get(key) != self.job[key] for key in ("requestId", "taskId", "deviceSn")):
                raise ValueError("资源准备任务标识不匹配")
            if action in ("supply", "fail"):
                if (data.get("resourceToken") != self.job.get("resourceToken") or
                        self.cancel_event.is_set() or self.job["state"] not in ("preparing", "ready")):
                    raise ValueError("下载地址不属于当前资源准备")
                if self.urls_ready.is_set():
                    return self._status()
                if not self.job.get("missing"):
                    raise ValueError("当前准备未请求下载地址")
                if action == "fail":
                    self.job["urlError"] = True
                else:
                    urls = {}
                    for kind in self.job["missing"]:
                        urls[kind] = checked_url(data[{"model": "modelUrl", "config": "configUrl", "bag": "initBagUrl"}[kind]])
                    self.job["urls"] = urls
                self.job["missing"] = []
                self.urls_ready.set()
            elif action == "cancel":
                if self.job["state"] == "in_use":
                    raise ValueError("采集正在使用资源，请先停止或取消采集")
                self.cancel_event.set()
                if not self.thread or not self.thread.is_alive():
                    self._stop_server()
                    self.job.update(state="canceled", message="准备已取消")
            elif action != "status":
                raise ValueError("未知资源准备动作")
            if self.job["state"] == "ready" and self.server and self.server.poll() is not None:
                self.job.update(state="failed", message="模型服务已退出")
            return self._status()

    def _prepare(self, data):
        for key in ("requestId", "taskId", "deviceSn"):
            if not isinstance(data.get(key), str) or not data[key].strip() or len(data[key]) > 256:
                raise ValueError("资源准备缺少有效的 " + key)
        selection = normalize_selection(data)
        if self.job and data["requestId"] == self.job["requestId"]:
            if selection != self.job["selection"] or any(data[key] != self.job[key] for key in ("taskId", "deviceSn")):
                raise ValueError("同一 requestId 不能改变资源或任务")
            if self.job["state"] == "ready" and self.server and self.server.poll() is not None:
                self.job.update(state="failed", message="模型服务已退出")
            return self._status()
        if (self.thread and self.thread.is_alive()) or (self.job and self.job["state"] == "in_use"):
            raise ValueError("资源准备或采集正在进行")
        if data["requestId"] in self.used_ids:
            raise ValueError("旧 requestId 已失效，请使用新 ID")
        self.cache.acquire()
        self._stop_server()
        self.cancel_event = threading.Event()
        self.urls_ready = threading.Event()
        directory = self.root / RUNTIME / "resources" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        selection_path = directory.parent.parent / "platform_selection.json"
        temporary = selection_path.with_name(".platform_selection-" + uuid.uuid4().hex)
        try:
            temporary.write_text(json.dumps(selection, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, selection_path)
        except OSError:
            LOG.warning("未能保存离线导入所需的平台模型选择信息")
        finally:
            temporary.unlink(missing_ok=True)
        self.job = dict(requestId=data["requestId"], taskId=data["taskId"], deviceSn=data["deviceSn"],
                        state="preparing", message="正在检查本地缓存", selection=selection,
                        resourceToken=uuid.uuid4().hex, missing=[], urls={}, directory=directory, config=None)
        self.used_ids.add(data["requestId"])
        worker_data = dict(selection, **{key: data[key] for key in ("modelUrl", "configUrl", "initBagUrl") if key in data})
        self.thread = threading.Thread(target=self._worker, args=(worker_data, directory), daemon=True)
        self.thread.start()
        return self._status()

    def _worker(self, data, directory):
        try:
            local_bag = None
            local_bag_override = None
            if self.deploy_config is not None:
                self._phase("正在校验本地采集配置")
                try:
                    self.loader(self.deploy_config)
                except (TypeError, ValueError) as error:
                    raise ModelConfigError("本地采集配置校验失败: " + str(error)) from error
                if data["useInitBag"] != "true":
                    local_bag_override = resolve_local_init_bag_override(self.root)
                    _, local_bag = local_bag_override
            local_bag_version = self._bag_version(local_bag)
            local_bag_sha = file_digest(local_bag, self.cancel_event) if local_bag is not None else None
            if self._bag_version(local_bag) != local_bag_version:
                raise ModelConfigError("本地初始化轨迹在校验期间发生变化，请重新准备")
            identities = {"model": dict(kind="model", modelId=data["modelId"], versionId=data["versionId"],
                                        marker=data["modelHash"], sha256=data["modelSha256"])}
            if data["configSource"] == "platform":
                identities["config"] = dict(kind="config", modelId=data["modelId"], versionId=data["versionId"],
                                            marker=data["configHash"], sha256=data["configSha256"])
            if data["useInitBag"] == "true":
                identities["bag"] = dict(kind="bag", modelId=data["modelId"], marker=data["initBagHash"], sha256=data["initBagSha256"])
            resources = {kind: self.cache.lookup(identity, self.cancel_event) for kind, identity in identities.items()}
            missing = [kind for kind, resource in resources.items() if resource is None]
            url_keys = {"model": "modelUrl", "config": "configUrl", "bag": "initBagUrl"}
            urls = {kind: checked_url(data[url_keys[kind]]) for kind in missing if data.get(url_keys[kind])}
            unresolved = [kind for kind in missing if kind not in urls]
            if unresolved:
                with self.lock:
                    self.job.update(missing=unresolved, message="等待平台解析缺失资源下载地址")
                while not self.urls_ready.is_set():
                    if self.cancel_event.wait(0.1):
                        raise RuntimeError("下载地址等待已取消")
                with self.lock:
                    if self.job.get("urlError"):
                        raise RuntimeError("平台资源地址解析失败")
                    urls.update(self.job["urls"])
                    self.job["urls"] = {}
            for kind in missing:
                if self.cancel_event.is_set():
                    raise RuntimeError("资源准备已取消")
                self._phase("正在下载并校验" + {"model": "模型", "config": "模型配置", "bag": "初始化轨迹"}[kind])
                validator = (parse_platform_model_config if self.deploy_config is not None else
                             lambda text: validate_platform_recording_config(self.root, data, text))
                resources[kind] = self.cache.install(identities[kind], urls[kind], self.cancel_event,
                                                     lambda *args: self._download(kind, *args), unpack,
                                                     config_validator=validator)
            self._phase("正在冻结和校验部署配置")
            kwargs = ({"deploy_config": self.deploy_config, "local_bag_override": local_bag_override}
                      if self.deploy_config is not None else {})
            config = prepare_recording_config(self.root, directory, dict(data, _cachePaths={k: v["payload"] for k, v in resources.items()}), self.loader, **kwargs)
            files = snapshot(directory, ("server.log",))
            provenance = dict(deploySha256=digest(config),
                              baseConfigSha256=digest(config.parent / "total/deploy_total.yaml"))
            source = (resources["config"]["payload"] / "deploy.yaml" if "config" in resources else
                      resources["model"]["payload"].joinpath(*relative_path(data["deployConfigPath"]).parts))
            uses_local_deploy = self.deploy_config is not None or resolve_platform_deploy_config(
                self.root, data, parse_platform_model_config(source.read_text())) is not None
            provenance["deploymentSource"] = "local" if uses_local_deploy else "platform"
            if local_bag is not None:
                provenance["localInitBagSha256"] = local_bag_sha
            provenance["resourceSha256"] = {k: v["manifest"]["downloadedSha256"] for k, v in resources.items()}
            if (directory / "launcher.yaml").is_file():
                provenance["launcherSha256"] = digest(directory / "launcher.yaml")
            if (directory / "launcher.yaml").is_file():
                import yaml
                launcher = yaml.safe_load((directory / "launcher.yaml").read_text())
                profile = next(iter(launcher["adapters"]))
            else:
                profile = data.get("runtimeProfile")
            if profile:
                provenance["resolvedRuntimeProfile"] = profile
                self._phase("正在加载模型服务")
                self._start_server(directory, profile)
            with self.lock:
                if self.cancel_event.is_set():
                    raise RuntimeError("准备已取消")
                for reference in resources.values():
                    self.cache.validate_reference(reference)
                if self._bag_version(local_bag) != local_bag_version:
                    raise ModelConfigError("本地初始化轨迹在准备期间发生变化，请重新准备")
                if local_bag is not None and self.loader(config).inference.go_bag_path != str(local_bag):
                    raise ModelConfigError("本地初始化轨迹选择在准备期间发生变化，请重新准备")
                self.job.update(config=config, files=files, resources=resources, provenance=provenance,
                                local_bag=local_bag, local_bag_version=local_bag_version,
                                state="ready", message="资源已就绪，等待开始采集")
        except (Exception, SystemExit) as error:
            import logging
            logging.getLogger(__name__).warning("模型资源准备失败（详细状态见准备阶段）")
            cleanup_ok = True
            with self.lock:
                try:
                    self._stop_server()
                except Exception:
                    cleanup_ok = False
                phase = str(error) if isinstance(error, ModelConfigError) else self.job["message"]
                self.job.update(state="canceled" if self.cancel_event.is_set() and cleanup_ok else "failed",
                                message=phase + ("失败或取消；请核对资源、校验值及模型服务日志" if cleanup_ok
                                                 else "失败且模型服务尚未退出，请重试取消准备"))
                self.job.pop("downloadProgress", None)
                self.job.update(missing=[], urls={})
            if not cleanup_ok:
                return
            shutil.rmtree(directory / "package", ignore_errors=True)
            for name in ("model.zip", "init.bag"):
                (directory / name).unlink(missing_ok=True)

    def _start_server(self, directory, profile):
        import socket
        from kuavo_server.launch import build_serve_argv, wrap_with_env
        import yaml
        config = yaml.safe_load((directory / "launcher.yaml").read_text())
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        instance = uuid.uuid4().hex
        args = build_serve_argv(profile, config, ["--host", "127.0.0.1", "--port", str(port), "--api_token", ""])
        args[1:2] = ["-m", "kuavo_data.kuavo_record.core.model_server_entry"]
        command = wrap_with_env(args, config["adapters"][profile].get("env", {}))
        if config["adapters"][profile].get("env", {}).get("no_sync") is True:
            if command[:2] != ["uv", "run"]:
                raise ValueError("no_sync 仅适用于 uv 环境")
            command.insert(2, "--no-sync")
        env = os.environ.copy()
        env.update(config.get("record_environment", {}))
        env["KUAVO_RECORD_INSTANCE"] = instance
        env["KUAVO_RECORD_PARENT_PID"] = str(os.getpid())
        env["KUAVO_RECORD_PARENT_START"] = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19]
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.server_log = (directory / "server.log").open("w")
        self.server = subprocess.Popen(command, cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                                       stdout=self.server_log, stderr=subprocess.STDOUT, start_new_session=True)
        self.job["endpoint"] = dict(port=port, instance=instance)
        import zmq
        from kuavo_deploy.kuavo_service.client import TorchSerializer
        context = zmq.Context()
        try:
            while not self.cancel_event.is_set():
                if self.server.poll() is not None:
                    raise RuntimeError("模型服务启动失败")
                client = context.socket(zmq.REQ)
                client.setsockopt(zmq.LINGER, 0)
                client.setsockopt(zmq.SNDTIMEO, 1000)
                client.connect(f"tcp://127.0.0.1:{port}")
                try:
                    client.send(TorchSerializer.to_bytes({"endpoint": "record_identity"}))
                    if client.poll(1000, zmq.POLLIN):
                        identity = TorchSerializer.from_bytes(client.recv())
                        if identity == {"instance": instance}:
                            return
                except zmq.ZMQError:
                    pass
                finally:
                    client.close(linger=0)
                self.cancel_event.wait(0.2)
            raise RuntimeError("模型服务启动已取消")
        finally:
            context.term()

    def _stop_server(self):
        if self.server:
            if self.server.poll() is None:
                try:
                    os.killpg(self.server.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                self.server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.server.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.server.wait(timeout=5)
            self.server = None
        if self.server_log:
            self.server_log.close()
            self.server_log = None

    @staticmethod
    def _bag_version(path):
        if path is None:
            return None
        try:
            info = path.stat()
            return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        except OSError as error:
            raise ModelConfigError("本地初始化轨迹不可用: " + str(path)) from error

    def claim(self, data):
        with self.lock:
            status = self.handle(dict(action="status", requestId=data["preparationId"],
                                      taskId=data["taskId"], deviceSn=data["deviceSn"]))
            if status["state"] != "ready":
                raise ValueError("资源尚未准备完成或已被使用")
            supplied = dict(data)
            for alias, key in ALIASES.items():
                if alias in supplied:
                    if key in supplied and supplied[key] != supplied[alias]:
                        raise ValueError("开始请求资源别名冲突")
                    supplied[key] = supplied[alias]
            merged = dict(self.job["selection"], **{key: supplied[key] for key in SELECTORS if key in supplied})
            for key in ("modelSha256", "configSha256", "initBagSha256"):
                if not merged[key] and key not in supplied:
                    merged.pop(key)
            if normalize_selection(merged) != self.job["selection"]:
                raise ValueError("开始请求与已准备资源不一致")
            directory = self.job["directory"]
            current = snapshot(directory, ("server.log",))
            if set(current) != set(self.job["files"]):
                raise ValueError("已准备资源文件列表发生变化")
            if current != self.job["files"]:
                raise ValueError("已准备资源发生变化，请重新准备")
            for reference in self.job["resources"].values():
                self.cache.validate_reference(reference)
            if self._bag_version(self.job.get("local_bag")) != self.job.get("local_bag_version"):
                raise ValueError("本地初始化轨迹发生变化，请重新准备")
            self.job["state"] = "in_use"
            return self.job["config"], dict(self.job["selection"], **self.job["provenance"], preparationId=self.job["requestId"]), self.job.get("endpoint")

    def release(self, keep_model=False):
        with self.lock:
            if self.job and self.job["state"] == "in_use":
                if keep_model and self.server and self.server.poll() is None:
                    self.job.update(state="ready", message="模型已保留，可开始下一轮")
                    return
                self._stop_server()
                self.job.update(state="canceled", message="本轮模型服务已停止，请重新准备")

    def close(self):
        with self.lock:
            self.closed = True
            self.cancel_event.set()
        if self.thread:
            self.thread.join()
        with self.lock:
            self._stop_server()
            self.cache.close()
