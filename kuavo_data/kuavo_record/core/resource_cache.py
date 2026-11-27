# 校验并保存资源缓存，支持缓存复用和离线导入。

from kuavo_data.kuavo_record import REPO_ROOT, CACHE
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import threading
import uuid
import zipfile


def file_digest(path, canceled=None):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            if canceled is not None and canceled.is_set():
                raise RuntimeError("资源准备已取消")
            value.update(block)
    return value.hexdigest()


def snapshot(directory, excluded=()):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir() or directory.resolve() != directory:
        raise ValueError("资源目录无效或包含软链接")
    result = {}
    for path in directory.rglob("*"):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            raise ValueError("资源包含软链接或特殊文件")
        name = path.relative_to(directory).as_posix()
        if stat.S_ISREG(info.st_mode) and name not in excluded:
            result[name] = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
    return result


def inventory(directory, canceled):
    before = snapshot(directory)
    result = {name: {"size": info[0], "sha256": file_digest(directory / name, canceled)}
              for name, info in before.items()}
    if not result or before != snapshot(directory):
        raise ValueError("资源为空或校验期间发生变化")
    return result


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())


class ResourceCache:
    def __init__(self, root):
        self.root = Path(root).resolve() / CACHE
        self._lock = None

    def acquire(self):
        if self._lock is not None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.resolve() != self.root:
            raise ValueError("资源缓存目录不能是软链接")
        handle = (self.root / ".lock").open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise ValueError("另一个模型采集服务正在使用资源缓存") from None
        self._lock = handle

    def close(self):
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def _entry(self, identity):
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        return self.root / identity["kind"] / hashlib.sha256(encoded).hexdigest()

    def lookup(self, identity, canceled, *, allow_unversioned=False):
        self.acquire()
        if not allow_unversioned and not (identity.get("marker") or identity.get("sha256")):
            return None
        entry = self._entry(identity)
        try:
            if entry.resolve() != entry:
                raise ValueError("缓存索引包含软链接")
            index = entry / "current.json"
            if index.is_symlink() or index.stat().st_size > 4096:
                return None
            pointer = json.loads(index.read_text())
            if not isinstance(pointer, dict):
                return None
            generation = pointer["generation"]
            if not isinstance(generation, str) or not re.fullmatch(r"[0-9a-f]{32}", generation):
                return None
            directory = entry / generation
            manifest_path = directory / "manifest.json"
            if manifest_path.is_symlink() or manifest_path.stat().st_size > 32 * 1024 * 1024:
                return None
            manifest = json.loads(manifest_path.read_text())
            if (not isinstance(manifest, dict) or manifest.get("schema") != 1 or
                    manifest.get("identity") != identity or
                    not isinstance(manifest.get("downloadedSha256"), str) or
                    not re.fullmatch(r"[0-9a-f]{64}", manifest["downloadedSha256"])):
                return None
            files = inventory(directory / "payload", canceled)
            if files != manifest.get("files"):
                return None
            return {"directory": directory, "payload": directory / "payload", "manifest": manifest,
                    "snapshot": snapshot(directory)}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def install(self, identity, url, canceled, download, unpack, *, config_validator=None):
        self.acquire()
        entry = self._entry(identity)
        entry.mkdir(parents=True, exist_ok=True)
        if entry.resolve() != entry:
            raise ValueError("缓存目录包含软链接")
        generation = uuid.uuid4().hex
        staging = entry / (".partial-" + generation)
        staging.mkdir()
        published = False
        pointer = entry / (".index-" + generation)
        try:
            payload = staging / "payload"
            payload.mkdir()
            kind = identity["kind"]
            target = staging / "model.zip" if kind == "model" else payload / (
                "deploy.yaml" if kind == "config" else "init.bag")
            download(url, target, identity["sha256"], canceled)
            if target.stat().st_size == 0:
                raise ValueError("下载资源为空")
            actual_sha = file_digest(target, canceled)
            if identity["sha256"] and actual_sha != identity["sha256"]:
                raise ValueError("下载资源 SHA-256 不匹配")
            if not (identity.get("marker") or identity.get("sha256")):
                previous = self.lookup(identity, canceled, allow_unversioned=True)
                if previous and previous["manifest"]["downloadedSha256"] == actual_sha:
                    return previous
            if kind == "model":
                unpack(target, payload, canceled)
                target.unlink()
            elif kind == "config":
                if target.stat().st_size > 1024 * 1024:
                    raise ValueError("部署配置过大")
                from .resource_manager import normalize_deploy_yaml
                (config_validator or normalize_deploy_yaml)(target.read_text())
            files = inventory(payload, canceled)
            manifest = dict(schema=1, identity=identity, downloadedSha256=actual_sha, files=files)
            write_json(staging / "manifest.json", manifest)
            if canceled.is_set():
                raise RuntimeError("资源准备已取消")
            directory = entry / generation
            staging.rename(directory)
            published = True
            write_json(pointer, {"generation": generation})
            os.replace(pointer, entry / "current.json")
            return {"directory": directory, "payload": directory / "payload", "manifest": manifest,
                    "snapshot": snapshot(directory)}
        finally:
            if not published:
                shutil.rmtree(staging, ignore_errors=True)
            pointer.unlink(missing_ok=True)

    @staticmethod
    def validate_reference(reference):
        if snapshot(reference["directory"]) != reference["snapshot"]:
            raise ValueError("已准备的缓存资源发生变化，请重新准备")


def import_resources(root, selection, *, model=None, config=None, bag=None):
    from .resource_manager import normalize_selection, unpack, validate_platform_recording_config

    if not isinstance(selection, dict):
        raise ValueError("资源选择必须是 JSON 对象")
    selected = normalize_selection({k: v for k, v in selection.items()
                                    if k not in ("modelSha256", "configSha256", "initBagSha256") or v})

    config_validator = lambda text: validate_platform_recording_config(root, selected, text)
    sources = {kind: Path(path).expanduser().resolve() for kind, path in
               (("model", model), ("config", config), ("bag", bag)) if path is not None}
    if not sources:
        raise ValueError("至少指定 --model、--config 或 --bag 中的一项")
    if "config" in sources and selected["configSource"] != "platform":
        raise ValueError("包内配置不单独导入，请只导入模型 ZIP")
    if "bag" in sources and selected["useInitBag"] != "true":
        raise ValueError("当前平台选择未启用初始化轨迹")
    identities = {}
    for kind, source in sources.items():
        directory = kind == "model" and source.is_dir()
        if not directory and (not source.is_file() or source.stat().st_size == 0):
            raise ValueError("导入文件不存在或为空: " + str(source))
        marker, sha = {"model": ("modelHash", "modelSha256"),
                       "config": ("configHash", "configSha256"),
                       "bag": ("initBagHash", "initBagSha256")}[kind]
        if not (selected[marker] or selected[sha]):
            raise ValueError(kind + " 缺少平台 hash/摘要，现有流程将重新下载；请提供平台实际选择值")
        if directory:
            if selected[sha]:
                raise ValueError("平台要求模型 ZIP 的 SHA-256，请提供云端原始 ZIP；解压目录无法还原原包摘要")
            if not snapshot(source):
                raise ValueError("模型目录为空")
        if kind == "config":
            if source.stat().st_size > 1024 * 1024:
                raise ValueError("部署配置过大")
            config_validator(source.read_text())
        identity = dict(kind=kind, modelId=selected["modelId"],
                        marker=selected[marker], sha256=selected[sha])
        if kind != "bag":
            identity["versionId"] = selected["versionId"]
        identities[kind] = identity

    canceled = threading.Event()
    cache = ResourceCache(root)
    imported = {}
    try:
        cache.acquire()
        for kind, source in sources.items():
            identity = identities[kind]
            existing = cache.lookup(identity, canceled)
            if existing is not None:
                imported[kind] = existing["payload"]
                continue

            def copy_local(_url, target, _expected, _canceled):
                def copy_stream(src, dst):
                    while block := src.read(1024 * 1024):
                        if _canceled.is_set():
                            raise RuntimeError("资源导入已取消")
                        if shutil.disk_usage(target.parent).free < len(block) + 512 * 1024 * 1024:
                            raise ValueError("资源导入空间不足")
                        dst.write(block)

                if source.is_dir():
                    before = snapshot(source)
                    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_STORED) as archive:
                        for name in sorted(before):
                            with (source / name).open("rb") as src, archive.open(name, "w", force_zip64=True) as dst:
                                copy_stream(src, dst)
                    if before != snapshot(source):
                        raise ValueError("模型目录在导入期间发生变化")
                    return
                before = source.stat()
                with source.open("rb") as src, target.open("xb") as dst:
                    copy_stream(src, dst)
                after = source.stat()
                if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    raise ValueError("导入文件在复制期间发生变化")

            print("正在导入 " + kind + "，复制、校验和解压可能需要数分钟…", flush=True)
            reference = cache.install(identity, str(source), canceled, copy_local, unpack,
                                      config_validator=config_validator)
            imported[kind] = reference["payload"]
        return imported
    finally:
        cache.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="将手动下载的资源导入平台采集缓存，不启动机器人或模型")
    parser.add_argument("--selection", required=True, type=Path,
                        help="平台实际模型选择 JSON，ID 和 hash 必须与采集请求一致")
    parser.add_argument("--model", type=Path, help="云端原始模型 ZIP 或解压目录，目录内容对应模型包根目录")
    parser.add_argument("--config", type=Path, help="云端采集配置 YAML/JSON，可选")
    parser.add_argument("--bag", type=Path, help="平台选择的初始化轨迹，可选")
    args = parser.parse_args(argv)
    try:
        imported = import_resources(REPO_ROOT,
                                    json.loads(args.selection.read_text()),
                                    model=args.model, config=args.config, bag=args.bag)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, "导入失败：" + str(error) + "\n")
    for kind, path in imported.items():
        print(kind + " 缓存已就绪: " + str(path))
    print("启动采集服务后，在平台选择相同模型版本；未导入或已变更的资源仍会按原流程下载。")


if __name__ == "__main__":
    main()
