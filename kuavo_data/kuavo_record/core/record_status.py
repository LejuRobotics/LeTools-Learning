# 从有效决策生成采集状态，累计左臂、右臂和腰部的接管总数。

from dataclasses import dataclass
import math
import threading
import time


WAITING = 0
MODEL_RUNNING = 1
HUMAN_INTERVENING = 2

PART_HOLD = 0
PART_MODEL = 1
PART_HUMAN = 2


@dataclass(frozen=True)
class StatusSnapshot:
    state: int
    count: int
    left_arm_hand: int = PART_HOLD
    right_arm_hand: int = PART_HOLD
    waist: int = PART_HOLD
    head: int = PART_HOLD
    base: int = PART_HOLD


class RecordStatus:
    def __init__(self, timeout=2.0, clock=time.monotonic):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("状态有效期必须为有限正数")
        self._lock = threading.Lock()
        self._clock, self._timeout = clock, timeout
        self._lifecycle = "idle"
        self._episode = ""
        self._count = 0
        self._left_control = PART_HOLD
        self._right_control = PART_HOLD
        self._waist_control = PART_HOLD
        self._latest = None
        self._last_end = -1
        self._last_step = ""
        self._received = float("-inf")
        self._which_arm = "both"
        self._lower_body_dof = 0
        self._waist_enabled = False
        self._waist_intervention_enabled = False

    def update_lifecycle(self, state):
        with self._lock:
            self._lifecycle = state
            if state == "starting":
                self._episode = ""
                self._count = 0
                self._left_control = PART_HOLD
                self._right_control = PART_HOLD
                self._waist_control = PART_HOLD
                self._latest = None
                self._last_end = -1
                self._last_step = ""
                self._received = float("-inf")

    def begin_episode(self, episode, which_arm="both", lower_body_dof=0,
                      waist_on=False, lower_body_lock_mask=(0, 0, 0, 0)):
        if (not episode or which_arm not in ("left", "right", "both")
                or type(lower_body_dof) is not int or lower_body_dof not in (0, 4)
                or type(waist_on) is not bool or (waist_on and not lower_body_dof)
                or len(lower_body_lock_mask) != 4
                or any(v not in (0, 1) for v in lower_body_lock_mask)):
            raise ValueError("无效的状态任务配置")
        with self._lock:
            self._episode = episode
            self._which_arm = which_arm
            self._lower_body_dof = lower_body_dof
            self._waist_enabled = bool(lower_body_dof and not all(lower_body_lock_mask))
            self._waist_intervention_enabled = waist_on and self._waist_enabled

    def on_decision(self, event, use_episode_layout=False):
        with self._lock:
            if (self._lifecycle not in ("starting", "recording") or not self._episode
                    or event.get("episode_id") != self._episode
                    or event.get("phase") != "end"
                    or event.get("step_completed") is not True):
                return
            step = event.get("step_id")
            start, end = event.get("start_ros_ns"), event.get("end_ros_ns")
            if (not isinstance(step, str) or not step or step == self._last_step
                    or type(start) is not int or type(end) is not int
                    or start < 0 or end < start or start < self._last_end
                    or end <= self._last_end):
                return
            source = event.get("source")
            mask = [self._which_arm in ("left", "both"),
                    self._which_arm in ("right", "both")]
            if use_episode_layout:
                event = dict(event, which_arm=self._which_arm, active_mask=mask,
                             lower_body_dof=self._lower_body_dof)
            actual_mask = event.get("active_mask")
            if (event.get("which_arm") != self._which_arm
                    or not isinstance(actual_mask, list) or len(actual_mask) != 2
                    or any(type(v) is not bool for v in actual_mask) or actual_mask != mask
                    or not isinstance(source, str)):
                return
            if (self._lower_body_dof and
                    (type(event.get("lower_body_dof")) is not int
                     or event["lower_body_dof"] != self._lower_body_dof
                     or type(event.get("waist_intervention")) is not bool)):
                return
            if not self._lower_body_dof and event.get("lower_body_dof", 0) != 0:
                return
            parts = source.split("+")
            allowed = {"policy", "wait_fresh_policy", "blend_to_policy",
                       "left_vr", "left_blend", "right_vr", "right_blend",
                       "waist_vr", "waist_blend"}
            if (not parts or any(p not in allowed for p in parts)
                    or len(parts) != len(set(parts))
                    or (any(p in parts for p in ("policy", "wait_fresh_policy"))
                        and len(parts) != 1)):
                return
            left = any(p in parts for p in ("left_vr", "left_blend"))
            right = any(p in parts for p in ("right_vr", "right_blend"))
            waist = any(p in parts for p in ("waist_vr", "waist_blend"))
            flags = (left, right, left or right or waist)
            if ((left and not mask[0]) or (right and not mask[1])
                    or (waist and not self._waist_intervention_enabled)
                    or event.get("waist_intervention", False) is not waist
                    or ("left_vr" in parts and "left_blend" in parts)
                    or ("right_vr" in parts and "right_blend" in parts)
                    or ("waist_vr" in parts and "waist_blend" in parts)
                    or any(event.get(k) is not v for k, v in zip(
                        ("left_intervention", "right_intervention", "intervention"), flags))):
                return
            self._last_step, self._last_end = step, end
            self._received = self._clock()
            if source == "wait_fresh_policy":
                self._latest = None
                return
            human = left or right or waist
            left_control = PART_HUMAN if left else (PART_MODEL if mask[0] else PART_HOLD)
            right_control = PART_HUMAN if right else (PART_MODEL if mask[1] else PART_HOLD)
            waist_control = PART_HUMAN if waist else (PART_MODEL if self._waist_enabled else PART_HOLD)
            takeovers = (int(self._left_control == PART_MODEL and left_control == PART_HUMAN)
                         + int(self._right_control == PART_MODEL and right_control == PART_HUMAN)
                         + int(self._waist_control == PART_MODEL and waist_control == PART_HUMAN))
            self._count = min(self._count + takeovers, 2**32 - 1)
            self._left_control, self._right_control = left_control, right_control
            self._waist_control = waist_control
            self._latest = StatusSnapshot(
                state=HUMAN_INTERVENING if human else MODEL_RUNNING,
                count=self._count,
                left_arm_hand=left_control,
                right_arm_hand=right_control,
                waist=waist_control)

    def snapshot(self):
        with self._lock:
            if self._lifecycle in ("idle", "saved", "canceled"):
                return StatusSnapshot(WAITING, self._count)
            if (self._lifecycle != "recording"
                    or self._clock() - self._received > self._timeout):
                return None
            return self._latest
