# 管理录包启动、保存校验和取消清理。

from dataclasses import dataclass
import copy
import json
from pathlib import Path
import shutil
import signal
import subprocess


@dataclass(frozen=True)
class Result:
    success: bool
    message: str
    status: str = "failed"
    episode_id: str = ""
    bag_path: str = ""
    quality_status: str = ""
    task_id: str = ""


class RecorderAdapter:
    def __init__(self, config, repo_root, *, recorder_factory=None):
        if recorder_factory is None:
            from .episode_recorder import EpisodeRecorder
            recorder_factory = EpisodeRecorder
        root = Path(config.inference.rosbag_output_dir).expanduser()
        self.root = (root if root.is_absolute() else Path(repo_root) / root).resolve()
        recorder_config = copy.copy(config)
        recorder_config.inference = copy.copy(config.inference)
        recorder_config.inference.rosbag_output_dir = str(self.root)
        if getattr(config, "env", None) is not None:
            from .episode_recorder import recording_camera_topics, recording_observations
            recorder_config.env = copy.copy(config.env)
            observations = copy.deepcopy(recording_observations(config))
            recorded_topics = {spec.get("topic") for spec in observations.values()}
            for topic in recording_camera_topics(config).values():
                namespace, separator, _ = topic.partition("/color/")
                if not separator:
                    continue
                thumbnail = namespace + "/color/h265_thumbnail"
                if thumbnail not in recorded_topics:
                    observations[thumbnail] = dict(topic=thumbnail, msg_type="CompressedImage")
                    recorded_topics.add(thumbnail)
            recorder_config.env.recording_obs_key_map = observations
        self.recorder = recorder_factory(recorder_config, repo_root)
        self.episode_id = ""
        self.directory = None
        self.bag_path = None
        self._save_result = None
        self._canceled = False
        self._cancel_started = False

    def _capture_paths(self):
        recorder = self.recorder
        meta = recorder.metadata or {}
        if recorder.directory is None or not meta.get("episode_id"):
            return
        directory = Path(recorder.directory).absolute()
        bag = Path(recorder.bag_path).absolute()
        if (directory.resolve() != directory or bag.resolve() != bag
                or directory.parent.parent != self.root
                or directory.name != meta["episode_id"]
                or bag != directory.with_suffix(".bag")
                or Path(meta["episode_dir"]).resolve() != directory
                or Path(meta["bag_path"]).resolve() != bag):
            raise RuntimeError("录包路径与本轮元数据不一致，拒绝清理")
        self.directory, self.bag_path = directory, bag
        self.episode_id = meta["episode_id"]

    def start(self):
        try:
            episode = self.recorder.start()
            self._capture_paths()
            if not self.episode_id or episode != self.episode_id:
                raise RuntimeError("录包未提供有效的本轮标识")
            self.recorder.metadata["artifact_revision"] = 1
            return episode
        except Exception:
            self._capture_paths()
            raise

    def update_metadata(self, data):
        if self.recorder.metadata is not None:
            updated = copy.deepcopy(self.recorder.metadata)
            updated.setdefault("platform", {}).update(
                json.loads(json.dumps(data, allow_nan=False)))
            if self._save_result is not None and self._save_result.success:
                if updated == self.recorder.metadata:
                    return
                updated["artifact_revision"] = updated.get("artifact_revision", 0) + 1
                from .episode_recorder import write_json
                from .record_data import episode_lock, assert_metadata_mutable
                with episode_lock(self.directory):
                    assert_metadata_mutable(self.directory)
                    write_json(self.directory / "metadata.json", updated)
            self.recorder.metadata = updated

    def mark_stop(self, reason):
        self.recorder.mark_stop(reason, persist=False)

    def check_health(self):
        self.recorder.check_health()

    def _stop_process(self):
        proc = self.recorder.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.send_signal(signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if proc.poll() is None:
            raise RuntimeError("录包进程尚未退出，保留文件及资源")

    def _release_handles(self):
        proc = self.recorder.proc
        if proc is not None and proc.poll() is None:
            raise RuntimeError("录包进程仍在运行，不能释放录包资源")
        for name in ("log", "lock"):
            handle = getattr(self.recorder, name, None)
            if handle is not None:
                handle.close()
                setattr(self.recorder, name, None)

    def _validate_saved(self):
        self._capture_paths()
        meta = self.recorder.metadata or {}
        if (not self.bag_path or not self.bag_path.is_file()
                or self.bag_path.stat().st_size == 0
                or Path(str(self.bag_path) + ".active").exists()):
            raise RuntimeError("bag 未完整封包，保留现场文件")
        if (meta.get("status") not in ("complete", "needs_review")
                or meta.get("recording_error")
                or "start_ros_ns" not in meta or "stop_ros_ns" not in meta):
            raise RuntimeError(meta.get("recording_error", "录包没有有效的结束状态"))
        stored = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))
        if stored != json.loads(json.dumps(meta, allow_nan=False)):
            raise RuntimeError("最终元数据未完整落盘，保留现场文件")
        if stored.get("bag_size_bytes") != self.bag_path.stat().st_size:
            raise RuntimeError("bag 大小与最终元数据不一致")
        quality = meta["status"]
        message = "录包已保存" if quality == "complete" else "录包已保存，数据需检查"
        return Result(True, f"{message}: {self.bag_path}", "saved",
                      self.episode_id, str(self.bag_path), quality)

    def stop_and_save(self, reason, task_returncode):
        if self._cancel_started:
            return Result(False, "本轮已进入取消流程，不能保存", "canceled" if self._canceled else "failed",
                          self.episode_id)
        if self._save_result is not None:
            if not self._save_result.success:
                try:
                    self._stop_process()
                    self._release_handles()
                except Exception as exc:
                    return Result(False, f"保存失败且清理未完成: {exc}", "failed", self.episode_id)
            return self._save_result
        try:
            try:
                self.recorder.finish(reason, task_returncode)
            finally:
                self._stop_process()
                self._release_handles()
            self._save_result = self._validate_saved()
        except Exception as exc:
            self._save_result = Result(False, f"保存失败: {exc}", "failed",
                                       self.episode_id, str(self.bag_path or ""))
        return self._save_result

    def cancel(self, reason):
        if self._save_result is not None and self._save_result.success:
            return Result(False, "本轮已保存，取消不会删除已保存数据", "saved",
                          self.episode_id, str(self.bag_path))
        if self._canceled:
            return Result(True, "本轮已取消", "canceled", self.episode_id)
        self._cancel_started = True
        try:
            self._stop_process()
            if self.recorder.log is not None:
                self.recorder.log.close()
                self.recorder.log = None
            self._capture_paths()
            if self.directory is None:
                directory = self.recorder.directory
                if directory is not None and Path(directory).exists():
                    self._release_handles()
                    raise RuntimeError("无法确认部分启动产物的归属，保留文件")
            else:
                paths = (self.bag_path, Path(str(self.bag_path) + ".active"),
                         self.directory)
                for path in paths:
                    if path.is_symlink() or path.resolve() != path:
                        raise RuntimeError("本轮路径被替换，拒绝删除")
                for path in paths[:2]:
                    if path.exists():
                        path.unlink()
                if self.directory.exists():
                    shutil.rmtree(self.directory)
            self.recorder.closed = True
            self._release_handles()
            self._canceled = True
            return Result(True, "本轮录制已取消", "canceled", self.episode_id)
        except Exception as exc:
            return Result(False, f"取消未完成: {exc}", "failed", self.episode_id)
