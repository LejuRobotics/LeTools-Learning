# 查询采集文件、生成上传预览，并在上传确认后清理文件。

import base64
from contextlib import contextmanager
import copy
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import stat
import threading
import time
from urllib.parse import unquote, urlsplit
import uuid


class ArtifactCatalog:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self._lock = threading.Lock()

    def _source_id(self):
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / ".source_id"
        if not path.exists():
            temporary = self.root / (".source_id." + uuid.uuid4().hex)
            try:
                with temporary.open("x", encoding="ascii") as stream:
                    stream.write(uuid.uuid4().hex)
                    stream.flush()
                    os.fsync(stream.fileno())
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    pass
            finally:
                temporary.unlink(missing_ok=True)
        self._stat(path)
        value = path.read_text(encoding="ascii").strip()
        if len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("无效的推理机数据源标识")
        return value

    def _stat(self, path):
        if path.resolve() != path or self.root not in path.parents:
            raise ValueError("产物路径越界或包含符号链接")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("产物必须是普通文件")
        return info

    @staticmethod
    def _signature(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

    def _read(self, metadata, task, device, episode):
        directory = metadata.parent
        bag = directory.with_suffix(".bag")
        paths = (bag, metadata, directory / "interventions.jsonl")
        before = [self._stat(path) for path in paths]
        if before[1].st_size > 1024 * 1024 or before[0].st_size <= 0:
            raise ValueError("无效的产物大小")
        raw = metadata.read_bytes()
        meta = json.loads(raw)
        platform = meta.get("platform", {})
        if task is None:
            task = platform.get("taskId")
            auto_upload = platform.get("autoUpload", False)
            if (not isinstance(task, str) or not task.strip()
                    or not (auto_upload is True or
                            (type(auto_upload) is int and auto_upload == 1) or
                            (isinstance(auto_upload, str) and auto_upload in ("true", "1")))):
                return None
        if (meta.get("episode_id") != directory.name
                or (episode and directory.name != episode)
                or platform.get("taskId") != task
                or (device and platform.get("deviceSn") != device)):
            return None
        if (meta.get("status") not in ("complete", "needs_review")
                or meta.get("recording_error")
                or os.path.lexists(str(bag) + ".active")
                or meta.get("bag_size_bytes") != before[0].st_size
                or Path(meta["bag_path"]) != bag
                or Path(meta["episode_dir"]) != directory):
            return None
        start, stop = meta["start_ros_ns"], meta["stop_ros_ns"]
        revision = meta.get("artifact_revision", 0)
        if (type(start) is not int or type(stop) is not int or start <= 0 or stop < start
                or type(revision) is not int or revision < 0
                or not isinstance(platform.get("deviceSn"), str)
                or not platform["deviceSn"].strip()):
            raise ValueError("无效的结束时间、版本或设备标识")
        after = [self._stat(path) for path in paths]
        if (list(map(self._signature, before)) != list(map(self._signature, after))
                or os.path.lexists(str(bag) + ".active")):
            return None
        checks = {key: meta[key] for key in (
            "missing_topics", "missing_required_topics", "completed_steps", "unconfirmed_steps",
            "data_loss_warnings", "task_returncode") if key in meta}
        record = dict(taskId=task, deviceSn=platform["deviceSn"],
                      episodeId=directory.name, revision=revision,
                      metadataHash=hashlib.sha256(raw).hexdigest(),
                      quality=meta["status"], createdAt=meta["created_at"],
                      durationSec=(stop - start) // 1000000000,
                      platform=platform, checks=checks,
                      files=[dict(role=role, path=str(path), size=info.st_size,
                                  mtimeNs=info.st_mtime_ns)
                             for role, path, info in zip(
                                 ("bag", "metadata", "interventions"), paths, after)])
        if len(json.dumps(record, allow_nan=False).encode()) > 32768:
            raise ValueError("产物描述超过大小限制")
        return record

    def read_chunk(self, request):
        source = request["source"]
        if request["sourceKey"] != self._source_id() + ":" + source["episodeId"]:
            raise ValueError("推理机数据源不匹配")
        metadata = Path(next(f["path"] for f in source["files"] if f["role"] == "metadata"))
        if metadata.name != "metadata.json" or metadata.parent.parent.parent != self.root:
            raise ValueError("无效的采集源目录")
        self._stat(metadata)
        offset, length = request.get("offset"), request.get("length", 1024 * 1024)
        if type(offset) is not int or offset < 0 or type(length) is not int or not 1 <= length <= 1024 * 1024:
            raise ValueError("无效的分块读取范围")
        with episode_lock(metadata.parent):
            current = self._read(metadata, source["taskId"], source["deviceSn"], source["episodeId"])
            if current is None or _source_signature(current) != _source_signature(source):
                raise ValueError("采集源已变化，请重新同步后检查")
            bag = metadata.parent.with_suffix(".bag")
            before = self._stat(bag)
            if offset > before.st_size:
                raise ValueError("分块读取超出文件范围")
            with bag.open("rb") as stream:
                if self._signature(os.fstat(stream.fileno())) != self._signature(before):
                    raise ValueError("读取文件已被替换")
                stream.seek(offset)
                data = stream.read(min(length, before.st_size - offset))
            after = self._read(metadata, source["taskId"], source["deviceSn"], source["episodeId"])
            if (self._signature(self._stat(bag)) != self._signature(before) or after is None
                    or _source_signature(after) != _source_signature(source)):
                raise ValueError("读取期间采集源发生变化")
            return dict(offset=offset, size=before.st_size, data=base64.b64encode(data).decode("ascii"),
                        sha256=hashlib.sha256(data).hexdigest())

    def query(self, request):
        if request.get("action") == "read_bag":
            return self.read_chunk(request)
        if request.get("action") not in (None, "list", "list_auto_upload"):
            raise ValueError("无效的产物查询动作")
        auto_upload = request.get("action") == "list_auto_upload"
        task = request.get("taskId", "")
        device = request.get("deviceSn", "")
        episode = request.get("episodeId", "")
        cursor = request.get("cursor", "")
        limit = request.get("limit", 8)
        if (not isinstance(task, str) or (not auto_upload and not task.strip())
                or any(not isinstance(v, str) for v in (device, episode, cursor))
                or (auto_upload and (task or device or episode))
                or type(limit) is not int or not 1 <= limit <= 16):
            raise ValueError("无效的任务或分页参数")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("清单查询忙，请重试")
        try:
            source = self._source_id()
            candidates = sorted(path for path in self.root.glob("*/*/metadata.json")
                                if not episode or path.parent.name == episode)
            records, inspected, next_cursor = [], 0, ""
            for metadata in candidates:
                key = metadata.relative_to(self.root).as_posix()
                if key <= cursor:
                    continue
                if inspected >= 256 or len(records) >= limit:
                    break
                inspected += 1
                next_cursor = key
                try:
                    record = self._read(metadata, None if auto_upload else task, device, episode)
                    if record is not None:
                        records.append(record)
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    continue
            else:
                next_cursor = ""
            return dict(sourceId=source, records=records, nextCursor=next_cursor)
        finally:
            self._lock.release()


ROLES = ("bag", "preview", "metadata", "interventions")


def _episode_upload_key(directory):
    return hashlib.sha256(str(Path(directory).resolve()).encode()).hexdigest()


def _upload_journal_path(directory):
    return Path(directory).parent.parent / ".uploads" / (_episode_upload_key(directory) + ".json")


@contextmanager
def episode_lock(directory):
    path = _upload_journal_path(directory).with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def assert_metadata_mutable(directory):
    if _upload_journal_path(directory).exists():
        raise RuntimeError("该条数据已冻结用于上传，不能修改元数据")


def _write_json_atomically(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _source_signature(source):
    return (source["taskId"], source["deviceSn"], source["episodeId"],
            int(source["revision"]), source["metadataHash"], source["quality"],
            sorted((f["role"], f["path"], int(f["size"]), int(f["mtimeNs"]))
                   for f in source["files"]))


def _fingerprint(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def build_preview_bag(source, target, rules, stopped):
    import rosbag
    topics = list(rules["topics"])
    rates = {k: float(v) for k, v in rules.get("maxHz", {}).items()}
    if not topics or any(hz <= 0 for hz in rates.values()):
        raise ValueError("无效的预览规则")
    temp = target.with_suffix(".bag.preparing")
    counts, last = {}, {}
    try:
        with rosbag.Bag(str(source), "r") as original:
            available = original.get_type_and_topic_info().topics
            required = [t for t in topics if t.endswith("/h265_thumbnail")]
            if not required or any(t not in available for t in required):
                raise ValueError("原始包缺少相机预览话题，不能生成有效 .c.bag")
            with rosbag.Bag(str(temp), "w", compression="bz2") as preview:
                for topic, msg, stamp, header in original.read_messages(
                        topics=topics, return_connection_header=True):
                    if stopped.is_set():
                        raise RuntimeError("上传服务正在关闭")
                    hz = rates.get(topic)
                    if hz and topic not in ("/audio/data", "/audio/info"):
                        if topic in last and (stamp - last[topic]).to_sec() < 1.0 / hz:
                            continue
                        last[topic] = stamp
                    preview.write(topic, msg, stamp, connection_header=header)
                    counts[topic] = counts.get(topic, 0) + 1
        with rosbag.Bag(str(temp), "r") as verify:
            actual = {t: v.message_count for t, v in verify.get_type_and_topic_info().topics.items()}
            if not counts or actual != counts or any(actual.get(t, 0) == 0 for t in required):
                raise ValueError("预览包完整性检查失败")
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


class UploadWorker:
    def __init__(self, root, *, preview_builder=build_preview_bag, max_workers=4):
        self.catalog = ArtifactCatalog(root)
        self.preview_builder = preview_builder
        self.max_workers = max_workers
        self.lock = threading.RLock()
        self.jobs = {}
        self.threads = {}
        self.stopped = threading.Event()

    def _locate(self, request, missing_ok=False):
        source = request["source"]
        key = request["sourceKey"]
        if key != self.catalog._source_id() + ":" + source["episodeId"]:
            raise ValueError("推理机数据源不匹配")
        metadata = next(Path(f["path"]) for f in source["files"] if f["role"] == "metadata")
        if (metadata.name != "metadata.json" or metadata.parent.parent.parent != self.catalog.root
                or metadata.resolve() != metadata):
            raise ValueError("无效的采集源目录")
        if not missing_ok or os.path.lexists(metadata):
            self.catalog._stat(metadata)
        if metadata.parent.name != source["episodeId"]:
            raise ValueError("episode 与目录不一致")
        return metadata

    def _verify_source(self, source, metadata):
        current = self.catalog._read(metadata, source["taskId"], source["deviceSn"], source["episodeId"])
        if current is None or _source_signature(current) != _source_signature(source):
            raise ValueError("采集源版本或文件已变化，请重新同步后上传")

    def _save(self, job):
        _write_json_atomically(_upload_journal_path(Path(job["metadata"]).parent), job)

    def _verify_files(self, job):
        self._verify_source(job["source"], Path(job["metadata"]))
        for file in job["files"]:
            path = Path(file["path"])
            self.catalog._stat(path)
            if _fingerprint(path) != file["fingerprint"]:
                raise ValueError("已冻结的上传文件发生变化")

    def _reply(self, job):
        with self.lock:
            result = copy.deepcopy(job)
        result.pop("source", None)
        result.pop("rules", None)
        return result

    def _cleanup(self, job, request):
        directory = Path(job["metadata"]).parent
        journal = _upload_journal_path(directory)
        self.catalog._stat(journal)
        with episode_lock(directory):
            job = json.loads(journal.read_text())
            if (job["state"] != "uploaded" or job["sourceKey"] != request["sourceKey"]
                    or _source_signature(job["source"]) != _source_signature(request["source"])
                    or Path(job["metadata"]).parent != directory):
                raise ValueError("清理任务与已上传版本不一致")
            for flag in ("previewConfirmed", "originalConfirmed", "platformConfirmed"):
                if request.get(flag) is not True and request.get(flag) != "true":
                    raise ValueError("平台尚未完整确认，不能清理")

            def signature(files):
                if len(files) != 4 or {f["role"] for f in files} != set(ROLES):
                    raise ValueError("清理必须对应完整四文件")
                return sorted((f["role"], f["path"], f["fileName"], int(f["size"]),
                               tuple(int(v) for v in f["fingerprint"])) for f in files)

            if signature(request["prepared"]["files"]) != signature(job["files"]):
                raise ValueError("清理文件清单与冻结清单不一致")
            paths = dict(zip(ROLES, (directory.with_suffix(".bag"),
                directory / (directory.name + ".c.bag"), directory / "metadata.json",
                directory / "interventions.jsonl")))
            if set(job["receipts"]) != set(ROLES) or set(request["receipts"]) != set(ROLES):
                raise ValueError("缺少完整四文件回执")
            for file in job["files"]:
                role, size = file["role"], int(file["size"])
                saved, received = job["receipts"][role], request["receipts"][role]
                if (Path(file["path"]) != paths[role] or len(file["fingerprint"]) != 4
                        or size < 0 or (role != "interventions" and size == 0)
                        or int(saved["size"]) != size or int(received["size"]) != size
                        or not saved["object"] or saved["object"] != received["object"]
                        or saved.get("etag", "") != received.get("etag", "")):
                    raise ValueError("清理路径或上传回执不一致")
            state = job.get("cleanupState")
            if state not in (None, "cleaning", "cleaned"):
                raise ValueError("无效的清理状态")
            if os.path.lexists(str(paths["bag"]) + ".active"):
                raise ValueError("采集源正在录制，拒绝清理")

            def present(file):
                path = Path(file["path"])
                try:
                    self.catalog._stat(path)
                except FileNotFoundError:
                    if state is None:
                        raise
                    return False
                if state == "cleaned" or _fingerprint(path) != file["fingerprint"]:
                    raise ValueError("清理目标已被替换，拒绝删除")
                return True

            for file in job["files"]:
                present(file)
            if state is None:
                self._verify_files(job)
                job["cleanupState"] = "cleaning"
                self._save(job)
                state = "cleaning"
            self.jobs[_episode_upload_key(directory)] = job
            if state != "cleaned":
                for file in job["files"]:
                    if self.stopped.is_set():
                        raise RuntimeError("上传服务正在关闭，清理稍后重试")
                    if present(file):
                        Path(file["path"]).unlink()
                for parent in {path.parent for path in paths.values()}:
                    fd = os.open(str(parent), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                job["cleanupState"] = "cleaned"
                self._save(job)
            return self._reply(job)

    def handle(self, request):
        if self.stopped.is_set():
            raise RuntimeError("上传服务已关闭")
        action = request.get("action")
        if action not in ("prepare", "start", "query", "cleanup"):
            raise ValueError("无效的上传动作")
        metadata = self._locate(request, missing_ok=action in ("cleanup", "query"))
        identity = _episode_upload_key(metadata.parent)
        with self.lock:
            job = self.jobs.get(identity)
            if job is None and _upload_journal_path(metadata.parent).exists():
                job = json.loads(_upload_journal_path(metadata.parent).read_text())
                if job["state"] in ("preparing", "uploading"):
                    job["state"] = "failed"
                self.jobs[identity] = job
            if job is not None:
                if (_source_signature(job["source"]) != _source_signature(request["source"])
                        or job["sourceKey"] != request["sourceKey"]):
                    raise ValueError("上传任务版本冲突")
                if action == "cleanup":
                    return self._cleanup(job, request)
                if job.get("cleanupState"):
                    if action != "query":
                        raise ValueError("已进入源文件清理，不能重新上传")
                    return self._reply(job)
                if action == "query":
                    if job["state"] == "uploaded":
                        self._verify_files(job)
                    return self._reply(job)
                if job["state"] in ("preparing", "uploading", "uploaded"):
                    if job["state"] == "uploaded":
                        self._verify_files(job)
                    return self._reply(job)
            elif action != "prepare":
                raise ValueError("上传尚未准备")
            if sum(t.is_alive() for t in self.threads.values()) >= self.max_workers:
                raise RuntimeError("推理机上传忙，请稍后重试")
            if action == "prepare":
                name = request["bagName"]
                if (Path(name).name != name or not name.endswith(".bag") or name.endswith(".c.bag")
                        or not name or "\\" in name):
                    raise ValueError("无效的云端数据名")
                rules = request["preview"]
                with episode_lock(metadata.parent):
                    try:
                        self._verify_source(request["source"], metadata)
                    except (ValueError, OSError):
                        if job is None and not _upload_journal_path(metadata.parent).exists():
                            raise ValueError("SOURCE_CHANGED_UNFROZEN: 采集源已变化，请重新同步")
                        raise
                    if job and (job["bagName"] != name or job["rules"] != rules):
                        raise ValueError("已冻结的预览规则或数据名发生变化")
                    if job and job["files"]:
                        self._verify_files(job)
                        job.update(state="prepared", error="")
                        self._save(job)
                        return self._reply(job)
                    job = dict(source=copy.deepcopy(request["source"]), sourceKey=request["sourceKey"],
                               metadata=str(metadata), bagName=name, rules=copy.deepcopy(rules),
                               state="preparing", files=[], receipts={}, uploadedBytes=0, error="")
                    self._save(job)
                self.jobs[identity] = job
                operation = lambda: self._prepare(job)
            else:
                self._verify_files(job)
                urls = request["urls"]
                self._validate_urls(job, urls)
                job.update(state="uploading", error="")
                self._save(job)
                operation = lambda: self._upload(job, urls)
            thread = threading.Thread(target=self._run, args=(job, operation), daemon=True)
            self.threads[identity] = thread
            thread.start()
            return self._reply(job)

    def _run(self, job, operation):
        try:
            operation()
        except Exception as exc:
            with self.lock:
                job.update(state="failed", error=str(exc))
                self._save(job)

    def _prepare(self, job):
        directory = Path(job["metadata"]).parent
        original = directory.with_suffix(".bag")
        preview = directory / (directory.name + ".c.bag")
        self.preview_builder(original, preview, job["rules"], self.stopped)
        self._verify_source(job["source"], Path(job["metadata"]))
        paths = (original, preview, directory / "metadata.json", directory / "interventions.jsonl")
        names = (job["bagName"], job["bagName"][:-4] + ".c.bag", "metadata.json", "interventions.jsonl")
        files = []
        for role, path, name in zip(ROLES, paths, names):
            info = self.catalog._stat(path)
            if role != "interventions" and info.st_size <= 0:
                raise ValueError("上传文件为空: " + role)
            files.append(dict(role=role, path=str(path), fileName=name, size=info.st_size,
                              fingerprint=_fingerprint(path)))
        with self.lock:
            job.update(files=files, state="prepared", totalBytes=sum(f["size"] for f in files))
            self._save(job)

    @staticmethod
    def _validate_urls(job, urls):
        if set(urls) != set(ROLES):
            raise ValueError("必须提供四个文件的上传地址")
        parents = set()
        for file in job["files"]:
            url = urlsplit(urls[file["role"]])
            path = unquote(url.path)
            if (url.scheme not in ("http", "https") or not url.hostname or url.username or url.fragment
                    or path.rsplit("/", 1)[-1] != file["fileName"]):
                raise ValueError("上传地址与文件名不一致")
            parents.add((url.scheme, url.netloc, path.rsplit("/", 1)[0]))
            receipt = job["receipts"].get(file["role"])
            if receipt and receipt["object"] != url.scheme + "://" + url.netloc + url.path:
                raise ValueError("重试上传目标发生变化")
        if len(parents) != 1:
            raise ValueError("平台未将四文件分配到同一数据目录")

    def _upload(self, job, urls):
        completed = sum(f["size"] for f in job["files"] if f["role"] in job["receipts"])
        initial_completed = completed
        started = time.monotonic()
        for file in sorted(job["files"], key=lambda f: f["role"] == "bag"):
            if file["role"] in job["receipts"]:
                continue
            self._verify_files(job)
            url = urlsplit(urls[file["role"]])
            connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
            connection = connection_type(url.hostname, url.port, timeout=30)
            sent, deadline = 0, time.monotonic() + 3600
            try:
                connection.putrequest("PUT", url.path + ("?" + url.query if url.query else ""))
                connection.putheader("Content-Length", str(file["size"]))
                connection.endheaders()
                with open(file["path"], "rb") as stream:
                    while True:
                        if self.stopped.is_set() or time.monotonic() > deadline:
                            raise RuntimeError("上传中止或超时")
                        chunk = stream.read(1024 * 1024)
                        if not chunk:
                            break
                        connection.send(chunk)
                        sent += len(chunk)
                        with self.lock:
                            job["uploadedBytes"] = completed + sent
                            job["speedMBps"] = (completed + sent - initial_completed) / max(time.monotonic() - started, .001) / 1048576
                response = connection.getresponse()
                if not 200 <= response.status < 300:
                    raise RuntimeError("文件上传失败 HTTP " + str(response.status))
                if sent != file["size"]:
                    raise ValueError("上传期间文件大小变化")
                self._verify_files(job)
                completed += sent
                with self.lock:
                    job["receipts"][file["role"]] = dict(size=sent, etag=response.getheader("ETag", ""),
                        object=url.scheme + "://" + url.netloc + url.path)
                    job["uploadedBytes"] = completed
                    self._save(job)
            finally:
                connection.close()
        with self.lock:
            job["state"] = "uploaded"
            self._save(job)

    def close(self):
        self.stopped.set()
        deadline = time.monotonic() + 35
        for thread in list(self.threads.values()):
            thread.join(timeout=max(0, deadline - time.monotonic()))
