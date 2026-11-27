# 录制 ROS 话题并导出采集元数据和人工介入标注。

import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass

DECISION_TOPIC = "/dagger/decision"
EPISODE_TOPIC = "/dagger/episode"


@dataclass(frozen=True)
class _RecordingLayout:
    which_arm: str = "both"
    lower_body_dof: int = 0
    base_velocity_dof: int = 0
    arm_dof: int = 7
    eef_dof: int = 1

    @classmethod
    def from_env(cls, env):
        return cls(env.which_arm, 4 if env.use_5w_wholebody else 0,
                   3 if env.use_5w_base_move else 0,
                   env.arm_dof_per_side, env.eef_dof_per_side)

    @classmethod
    def from_metadata(cls, metadata):
        return cls(*(metadata.get(key, default) for key, default in (
            ("which_arm", "both"), ("lower_body_dof", 0), ("base_velocity_dof", 0),
            ("arm_dof", 7), ("eef_dof", 1))))

    @property
    def sides(self):
        return ("left", "right") if self.which_arm == "both" else (self.which_arm,)

    def metadata(self):
        state_dim = (self.arm_dof + self.eef_dof) * len(self.sides) + self.lower_body_dof
        return dict(which_arm=self.which_arm, lower_body_dof=self.lower_body_dof,
                    base_velocity_dof=self.base_velocity_dof, arm_dof=self.arm_dof,
                    eef_dof=self.eef_dof, state_dim=state_dim,
                    action_dim=state_dim + self.base_velocity_dof,
                    active_mask=[side in self.sides for side in ("left", "right")],
                    action_layout="arms_lower_body_base_v3")

    def request_topics(self, inference):
        return {getattr(inference, f"dagger_{side}_intervention_topic"): side
                for side in self.sides}


def decision_event(message, *, expected_episode_id=None):
    from kuavo_deploy.utils.dagger_msgs import DaggerDecision
    if (message._type != DaggerDecision._type or message._md5sum != DaggerDecision._md5sum
            or message.schema_version != 4):
        raise ValueError("不支持的 DAgger 决策消息")
    if expected_episode_id is not None and message.episode_id and message.episode_id != expected_episode_id:
        return None
    stamp = message.header.stamp.to_nsec()
    if stamp <= 0 or not message.episode_id or not message.source:
        raise ValueError("决策缺少有效时间、本轮标识或控制来源")
    return dict(schema_version=4, episode_id=message.episode_id, stamp_ns=stamp,
                command_source=message.source,
                source="wait_fresh_policy" if message.source in ("paused", "stopped") else message.source,
                left_intervention=message.left_intervention, right_intervention=message.right_intervention,
                waist_intervention=message.waist_intervention,
                intervention=message.left_intervention or message.right_intervention or message.waist_intervention,
                phase="end", step_completed=True, step_id=str(message.header.seq), start_ros_ns=stamp, end_ros_ns=stamp)


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def recording_observations(config):
    return getattr(config.env, "recording_obs_key_map", None) or config.env.obs_key_map


def recording_camera_topics(config):
    return {key: spec["topic"] for key, spec in recording_observations(config).items()
            if spec.get("msg_type", "").rsplit("/", 1)[-1] in ("Image", "CompressedImage")}


def camera_info_topics(config):
    topics = []
    for topic in recording_camera_topics(config).values():
        for transport in ("/compressed", "/compressedDepth", "/theora"):
            if topic.endswith(transport):
                topic = topic[:-len(transport)]
                break
        topics.append(topic.rsplit("/", 1)[0] + "/camera_info")
    return sorted(set(topics))


def recording_topics(config):
    obs = [v["topic"] for v in recording_observations(config).values() if "topic" in v]
    inf = config.inference
    layout = _RecordingLayout.from_env(config.env)
    topics = obs + [
        "/kuavo_arm_traj", "/joint_cmd", "/kuavo/pause_state", "/kuavo/stop_state",
        inf.dagger_vr_candidate_topic, inf.dagger_vr_eef_topic,
        *layout.request_topics(inf),
        DECISION_TOPIC, EPISODE_TOPIC,
    ]
    topics.append({"qiangnao": "/control_robot_hand_position",
                   "leju_claw": "/leju_claw_command",
                   "rq2f85": "/gripper/command", "sg100": "/sg100_hand_command"}[config.env.eef_type])
    if layout.lower_body_dof:
        topics.append("/lb_leg_traj")
    if layout.base_velocity_dof:
        topics.append("/cmd_vel")
    if getattr(inf, "dagger_waist_on", False):
        topics.append("/dagger/vr/waist_config")
    topics += camera_info_topics(config)
    if layout.which_arm != "both":
        unknown = set(inf.rosbag_extra_topics) - set(topics)
        inactive_topic = getattr(inf, "dagger_right_intervention_topic" if layout.which_arm == "left"
                                 else "dagger_left_intervention_topic")
        forbidden = {inactive_topic, "/quest_joystick_data"}
        if unknown or forbidden.intersection(topics):
            raise ValueError("Single-arm recording excludes inactive grip/raw joystick and supports only standard topics")
    return sorted(set(topics + inf.rosbag_extra_topics)), sorted(set(obs))


def append_episode_boundaries(bag_path, metadata):
    import rosbag
    from genpy import Time
    from std_msgs.msg import String

    with rosbag.Bag(str(bag_path), "a", compression="lz4") as bag:
        record_ns = max(int(bag.get_end_time() * 10**9) + 1000,
                        metadata["stop_ros_ns"])
        for offset, (phase, key) in enumerate([("start", "start_ros_ns"),
                                             ("stop", "stop_ros_ns")]):
            ns = record_ns + offset
            event = {"schema_version": metadata.get("schema_version", 1), "episode_id": metadata["episode_id"],
                     "phase": phase, "stamp_ros_ns": metadata[key],
                     "record_stamp_ros_ns": ns,
                     "stop_reason": metadata.get("stop_reason"),
                     "request_topics": metadata["request_topics"]}
            if metadata.get("schema_version", 1) >= 2:
                event.update(_RecordingLayout.from_metadata(metadata).metadata())
                if metadata.get("schema_version", 1) >= 3:
                    event["waist_on"] = metadata.get("waist_on", False)
                    event["lower_body_lock_mask"] = metadata.get("lower_body_lock_mask", [0, 0, 0, 0])
                    event["waist_control_mask"] = metadata.get("waist_control_mask", [True] * 4)
            bag.write(EPISODE_TOPIC, String(data=json.dumps(event)),
                      t=Time(ns // 10**9, ns % 10**9))


def export_annotations(bag_path, metadata):
    import rosbag

    start = metadata["start_ros_ns"]
    stop = metadata["stop_ros_ns"]
    requested_topics = metadata["request_topics"]
    layout = _RecordingLayout.from_metadata(metadata)
    layout_fields = layout.metadata()
    marker = None
    last_stamp = None
    sides = layout.sides
    if metadata.get("waist_on", False):
        sides = (*sides, "waist")
    intervals = {side: [] for side in sides}
    requests = {side: [] for side in sides}
    open_requests = {}
    counts = {"completed_steps": 0, "unconfirmed_steps": 0}
    path = Path(metadata["episode_dir"]) / "interventions.jsonl"
    temp = path.with_suffix(".jsonl.tmp")

    def output(stream, event):
        a = max(start, event["start_ros_ns"])
        b = min(stop, event["end_ros_ns"])
        if b < a or event["start_ros_ns"] > stop:
            return
        event.update(start_ros_ns=a, end_ros_ns=b,
                     start_offset_s=(a - start) / 1e9,
                     end_offset_s=(b - start) / 1e9)
        counts["completed_steps"] += 1
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        for side in intervals:
            if event[side + "_intervention"] and b > a:
                intervals[side].append([a, b])

    with rosbag.Bag(str(bag_path)) as bag, temp.open("w", encoding="utf-8") as stream:
        topics = bag.get_type_and_topic_info().topics
        metadata["topic_counts"] = {name: info.message_count for name, info in topics.items()}
        for topic, msg, stamp in bag.read_messages(topics=[DECISION_TOPIC, *requested_topics]):
            t = stamp.to_nsec()
            if topic in requested_topics:
                side = requested_topics[topic]
                if t > stop:
                    continue
                if msg.data and side not in open_requests:
                    open_requests[side] = max(t, start)
                elif not msg.data and side in open_requests:
                    a = open_requests.pop(side)
                    if t > a:
                        requests[side].append([a, t])
                continue
            event = decision_event(msg, expected_episode_id=metadata["episode_id"])
            if event is None:
                continue
            stamp_ns = event["stamp_ns"]
            if stamp_ns > stop:
                continue
            if last_stamp is not None and stamp_ns < last_stamp:
                raise ValueError("Decision marker ROS time moved backwards")
            last_stamp = stamp_ns
            if marker is not None:
                marker["end_ros_ns"] = stamp_ns
                output(stream, marker)
                marker = None
            if event["command_source"] not in ("paused", "stopped"):
                event.update(layout_fields)
                marker = event
        if marker is not None:
            marker["end_ros_ns"] = stop
            output(stream, marker)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    for side, a in open_requests.items():
        if stop > a:
            requests[side].append([a, stop])
    metadata.update(counts)
    metadata["applied_intervention_intervals_ros_ns"] = intervals
    metadata["requested_intervention_intervals_ros_ns"] = requests
    metadata["missing_topics"] = [t for t in metadata["topics"]
                                  if metadata["topic_counts"].get(t, 0) == 0]
    metadata["missing_observation_topics"] = [t for t in metadata["observation_topics"]
                                              if t in metadata["missing_topics"]]
    metadata["missing_camera_topics"] = [t for t in metadata.get("recording_camera_topics", {}).values()
                                          if metadata["topic_counts"].get(t, 0) == 0]
    metadata["missing_required_topics"] = [t for t in metadata["required_topics"]
                                          if t in metadata["missing_topics"]]


class EpisodeRecorder:
    def __init__(self, config, repo_root):
        self.config = config
        self.repo_root = Path(repo_root)
        self.proc = None
        self.log = None
        self.lock = None
        self.directory = None
        self.metadata = None
        self.closed = False
        self.last_health_check = 0.0

    def start(self):
        import rospy
        import roslib.packages
        from dataclasses import asdict

        inf = self.config.inference
        root = Path(inf.rosbag_output_dir).expanduser()
        if not root.is_absolute():
            root = self.repo_root / root
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < inf.rosbag_min_free_gb * 1024**3:
            raise RuntimeError(f"录包目录不足 {inf.rosbag_min_free_gb} GiB 可用空间: {root}")
        self.lock = (root / ".recording.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            self.lock = None
            raise RuntimeError(f"另一个采集任务正在使用 {root}")
        now = datetime.datetime.now().astimezone()
        episode_id = now.strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
        self.directory = root / now.strftime("%Y%m%d") / episode_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.bag_path = self.directory.with_suffix(".bag")
        topics, obs = recording_topics(self.config)
        calibration = camera_info_topics(self.config)
        eef_command = {"qiangnao": "/control_robot_hand_position",
                       "leju_claw": "/leju_claw_command", "rq2f85": "/gripper/command",
                       "sg100": "/sg100_hand_command"}[self.config.env.eef_type]
        layout = _RecordingLayout.from_env(self.config.env)
        self.metadata = {
            "schema_version": 4,
            **layout.metadata(), "waist_on": inf.dagger_waist_on,
            "lower_body_lock_mask": self.config.env.lowerlock_5w,
            "waist_control_mask": [not locked for locked in self.config.env.lowerlock_5w],
            "episode_id": episode_id, "status": "starting",
            "episode_dir": str(self.directory), "bag_path": str(self.bag_path),
            "created_at": now.isoformat(), "host": os.uname().nodename,
            "topics": topics, "observation_topics": obs, "calibration_topics": calibration,
            "recording_camera_topics": recording_camera_topics(self.config),
            "policy_observation_topics": sorted({v["topic"] for v in self.config.env.obs_key_map.values()
                                                  if "topic" in v}),
            "required_topics": sorted(set(obs + calibration + ["/kuavo_arm_traj", "/joint_cmd", eef_command,
                                                  DECISION_TOPIC, EPISODE_TOPIC]
                                             + (["/lb_leg_traj"] if layout.lower_body_dof else [])
                                             + (["/cmd_vel"] if layout.base_velocity_dof else []))),
            "request_topics": layout.request_topics(inf),
            "clock": "ROS time on recording host; original message headers preserved",
            "interval_convention": "[start_ros_ns, stop_ros_ns); bag may include recorder pre/tail messages",
            "label_semantics": "v4 command-source windows run from a successful dispatch marker to the next marker or recording stop; pause/stop ends the window; no physical tracking confirmation",
            "config": asdict(self.config),
        }
        write_json(self.directory / "metadata.json", self.metadata)
        try:
            if not rospy.core.is_initialized():
                rospy.init_node("dagger_recording_launcher", anonymous=True, disable_signals=True)
            if rospy.Time.now().to_nsec() == 0:
                raise RuntimeError("ROS time is zero; refusing an untimestamped episode")
            publishers, _, _ = rospy.get_master().getSystemState()[2]
            available = {topic for topic, nodes in publishers if nodes}
            missing = sorted(set(obs + calibration) - available)
            if missing:
                raise RuntimeError(f"观测或相机标定话题没有发布者，未启动 run: {missing}")
            nodes = roslib.packages.find_node("rosbag", "record")
            if not nodes:
                raise RuntimeError("Cannot locate ROS1 rosbag record executable")
            name = "dagger_bag_" + uuid.uuid4().hex
            args = [nodes[0], "--lz4", "--buffsize", str(inf.rosbag_buffer_mb),
                    "--min-space", f"{int(inf.rosbag_min_free_gb * 1024)}M",
                    "-O", str(self.bag_path), "__name:=" + name, *topics]
            self.log = (self.directory / "recorder.log").open("w")
            self.proc = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                self.check_health()
                _, subscriptions, _ = rospy.get_master().getSystemState()[2]
                ready = {topic for topic, nodes in subscriptions if "/" + name in nodes}
                if set(topics) <= ready and Path(str(self.bag_path) + ".active").exists():
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError("rosbag recorder subscription startup timed out")
            self.metadata.update(status="recording", start_ros_ns=rospy.Time.now().to_nsec())
            write_json(self.directory / "metadata.json", self.metadata)
            print(f"🔴 本条数据: {self.directory}", flush=True)
            return episode_id
        except BaseException:
            self.finish("startup_error", None)
            raise

    def mark_stop(self, reason, *, persist=True):
        import rospy
        if self.metadata and "stop_ros_ns" not in self.metadata:
            self.metadata.update(stop_ros_ns=rospy.Time.now().to_nsec(), stop_reason=reason)
            if persist:
                write_json(self.directory / "metadata.json", self.metadata)

    def check_health(self):
        if self.proc is not None and self.proc.poll() is not None:
            raise RuntimeError(f"rosbag recorder exited ({self.proc.returncode}); see {self.directory}")
        if self.directory is not None and time.monotonic() - self.last_health_check >= 1.0:
            self.last_health_check = time.monotonic()
            if shutil.disk_usage(self.directory).free < self.config.inference.rosbag_min_free_gb * 1024**3:
                raise RuntimeError("录包剩余空间低于阈值，停止本条采集")

    def finish(self, reason, task_returncode):
        if self.closed:
            return
        self.closed = True
        try:
            try:
                self.mark_stop(reason)
            except OSError:
                pass
            if not self.metadata:
                return
            self.metadata["task_returncode"] = task_returncode
            if self.proc is not None and self.proc.poll() is None:
                self.proc.send_signal(signal.SIGINT)
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                    raise RuntimeError("rosbag close timed out; .active file retained for recovery")
            if self.log:
                self.log.close()
            self.metadata["recorder_returncode"] = self.proc.returncode if self.proc else None
            if not self.bag_path.exists() or Path(str(self.bag_path) + ".active").exists():
                raise RuntimeError("rosbag 未正常封包，保留现场文件")
            if "start_ros_ns" not in self.metadata:
                raise RuntimeError("录包未完成启动；不标记为有效数据")
            append_episode_boundaries(self.bag_path, self.metadata)
            export_annotations(self.bag_path, self.metadata)
            log_text = (self.directory / "recorder.log").read_text(errors="replace")
            self.metadata["recorder_warnings"] = [line for line in log_text.splitlines()
                                                   if any(w in line.lower() for w in ("warn", "error", "dropping"))]
            loss_terms = ("buffer exceeded", "buffer overflow", "dropping", "less than",
                          "insufficient disk", "disk is full", "error writing",
                          "failed to write", "no space left")
            self.metadata["data_loss_warnings"] = [line for line in self.metadata["recorder_warnings"]
                                                   if any(w in line.lower() for w in loss_terms)]
            good = (self.metadata["recorder_returncode"] == 0
                    and not self.metadata["missing_required_topics"]
                    and self.metadata["completed_steps"] > 0
                    and self.metadata["unconfirmed_steps"] == 0
                    and not self.metadata["data_loss_warnings"]
                    and task_returncode == 0)
            self.metadata["status"] = "complete" if good else "needs_review"
            self.metadata["bag_size_bytes"] = self.bag_path.stat().st_size
            print(f"💾 数据已封包 ({self.metadata['status']}): {self.bag_path}", flush=True)
            if not good:
                print(f"待检查: required_missing={self.metadata['missing_required_topics']}, "
                      f"completed_steps={self.metadata['completed_steps']}, "
                      f"unconfirmed_steps={self.metadata['unconfirmed_steps']}, "
                      f"task_exit={task_returncode}; 详情见 metadata.json", flush=True)
        except Exception as exc:
            if self.metadata:
                self.metadata.update(status="incomplete", recording_error=str(exc))
            print(f"❌ 录包未完整结束: {exc}; 目录: {self.directory}", flush=True)
        finally:
            if self.log and not self.log.closed:
                self.log.close()
            try:
                if self.metadata:
                    write_json(self.directory / "metadata.json", self.metadata)
            except OSError as exc:
                print(f"❌ 无法写入最终 metadata.json: {exc}", flush=True)
            finally:
                if self.lock:
                    self.lock.close()
                    self.lock = None
