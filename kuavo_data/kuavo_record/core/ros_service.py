# 提供采集控制、资源准备和数据上传的 ROS 接口。

from kuavo_data.kuavo_record import REPO_ROOT, OUTPUTS

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import sys
import threading

from .episode_recorder import decision_event
from .record_controller import RecordController
from .record_data import ArtifactCatalog

SERVICES = {
    "/model_record/start": "start",
    "/model_record/stop": "stop",
    "/model_record/cancel": "cancel",
}
STATUS_TOPIC = "/model_record/status"
ARTIFACTS_SERVICE = "/model_record/artifacts"
HEARTBEAT_TOPIC = "/model_record/heartbeat"
STATUS_RATE_HZ = 10.0


def parse_data(text):
    def reject_constant(value):
        raise ValueError(f"JSON 不支持 {value}")
    data = json.loads(text or "{}", parse_constant=reject_constant)
    if not isinstance(data, dict):
        raise ValueError("data 必须是 JSON 对象")
    json.dumps(data, allow_nan=False)
    return data


def build_status_message(snapshot, status_type):
    message = status_type()
    message.current_state.state = snapshot.state
    message.takeover_count.count = snapshot.count
    for part in ("left_arm_hand", "right_arm_hand", "waist", "head", "base"):
        setattr(message.control_parts, part, getattr(snapshot, part))
    return message


class RosRecordService:
    def __init__(self, controller, ros, service_type, response_type, string_type,
                 status_type=None):
        from kuavo_deploy.utils.dagger_msgs import DaggerDecision

        self.controller = controller
        self.catalog = None
        self.upload_worker = None
        self.ros = ros
        self.response_type = response_type
        self.services = []
        self.status_type = status_type
        self.status_publisher = None
        self.status_timer = None
        self.heartbeat_subscriber = None
        self._closed = False
        self._close_lock = threading.Lock()
        self.subscriber = ros.Subscriber("/dagger/decision", DaggerDecision,
                                         self._on_decision, queue_size=100)
        try:
            self.heartbeat_subscriber = ros.Subscriber(
                HEARTBEAT_TOPIC, string_type, self._on_heartbeat, queue_size=1, tcp_nodelay=True)
            for name, action in SERVICES.items():
                self.services.append(ros.Service(name, service_type, self._callback(action)))
            self.services.append(ros.Service(ARTIFACTS_SERVICE, service_type,
                                             self._artifacts))
            self.services.append(ros.Service("/model_record/upload", service_type, self._upload))
            self.services.append(ros.Service("/model_record/resources", service_type, self._resources))
        except Exception:
            self.close()
            raise
        if status_type is not None:
            try:
                self.status_publisher = ros.Publisher(
                    STATUS_TOPIC, status_type, queue_size=1, latch=False)
                self.status_timer = ros.Timer(
                    ros.Duration(1.0 / STATUS_RATE_HZ), self._publish_status)
            except Exception as exc:
                ros.logerr("状态发布未就绪，采集服务继续运行: %s", exc)
                if self.status_publisher is not None:
                    try:
                        self.status_publisher.unregister()
                    except Exception as cleanup_error:
                        ros.logwarn("状态发布器清理失败: %s", cleanup_error)
                    else:
                        self.status_publisher = None

    def _callback(self, action):
        def handle(request):
            if self._closed:
                return self.response_type(success=False, message="采集接口已关闭")
            try:
                data = parse_data(request.data)
                structured = data.pop("_result_format", "") == "json"
                if action != "start":
                    data.pop("_recordContext", None)
                result = getattr(self.controller, action)(data)
                self.ros.loginfo("模型采集请求完成: action=%s success=%s status=%s episode=%s message=%s",
                                 action, result.success, result.status, result.episode_id, result.message)
                message = json.dumps(asdict(result), ensure_ascii=False) if structured else result.message
                return self.response_type(success=result.success, message=message)
            except Exception as exc:
                self.ros.logerr("模型采集请求失败: %s", exc)
                return self.response_type(success=False, message=str(exc))
        return handle

    def _resources(self, request):
        try:
            if self._closed:
                raise ValueError("采集接口已关闭")
            result = self.controller.prepare_resources(parse_data(request.data))
            return self.response_type(success=True, message=json.dumps(result, ensure_ascii=False))
        except Exception as exc:
            return self.response_type(success=False, message=str(exc))

    def _artifacts(self, request):
        if self._closed:
            return self.response_type(success=False, message="采集接口已关闭")
        try:
            request_data = parse_data(request.data)
            if request_data.get("action") == "lifecycle":
                return self.response_type(success=True, message=json.dumps(dict(
                    heartbeatVersion=1, lifecycle=self.controller.lifecycle_snapshot()),
                    ensure_ascii=False))
            if request_data.get("action") == "renew":
                accepted = self.controller.renew_lease(
                    request_data.get("_leaseToken"), request_data.get("taskId"))
                if not accepted:
                    self.ros.logwarn_throttle(5.0, "模型采集续期被拒绝: 本轮已超时或结束")
                return self.response_type(success=True, message=json.dumps(dict(
                    leaseAccepted=accepted, lifecycle=self.controller.lifecycle_snapshot()),
                    ensure_ascii=False))
            if self.catalog is None:
                self.catalog = ArtifactCatalog(self.controller.root / OUTPUTS)
            data = self.catalog.query(request_data)
            data["lifecycle"] = self.controller.lifecycle_snapshot()
            return self.response_type(success=True, message=json.dumps(data, ensure_ascii=False))
        except Exception as exc:
            return self.response_type(success=False, message=str(exc))

    def _upload(self, request):
        try:
            from .record_data import UploadWorker
            with self._close_lock:
                if self._closed:
                    raise RuntimeError("采集接口已关闭")
                if self.upload_worker is None:
                    self.upload_worker = UploadWorker(self.controller.root / OUTPUTS)
                worker = self.upload_worker
            result = worker.handle(parse_data(request.data))
            return self.response_type(success=True, message=json.dumps(result, ensure_ascii=False))
        except Exception as exc:
            return self.response_type(success=False, message=str(exc))

    def _on_heartbeat(self, message):
        if self._closed:
            return
        try:
            data = parse_data(message.data)
            if "_resourceIdentity" in data:
                self.controller.renew_resource(data["_resourceIdentity"])
            if "_leaseToken" not in data:
                return
            if not self.controller.renew_lease(data.get("_leaseToken"), data.get("taskId")):
                self.ros.logwarn_throttle(5.0, "模型采集心跳被拒绝: 本轮已超时或结束")
        except (ValueError, TypeError):
            self.ros.logwarn_throttle(5.0, "忽略无效或不属于本轮的模型采集心跳")

    def _on_decision(self, message):
        if self._closed:
            return
        try:
            self.controller.notify_decision(decision_event(message), use_episode_layout=True)
        except (ValueError, TypeError):
            self.ros.logwarn_throttle(5, "忽略无效的 /dagger/decision 消息")

    def _publish_status(self, _event):
        try:
            if self._closed or self.status_publisher is None:
                return
            snapshot = self.controller.status_snapshot()
            if snapshot is None:
                return
            message = build_status_message(snapshot, self.status_type)
            self.status_publisher.publish(message)
        except Exception as exc:
            self.ros.logwarn_throttle(5, "采集状态发布失败: %s" % exc)

    def close(self):
        with self._close_lock:
            self._closed = True
            if self.upload_worker is not None:
                self.upload_worker.close()
            for name, method in (("status_timer", "shutdown"),
                                 ("status_publisher", "unregister"),
                                 ("heartbeat_subscriber", "unregister")):
                resource = getattr(self, name)
                if resource is None:
                    continue
                try:
                    getattr(resource, method)()
                except Exception as exc:
                    self.ros.logwarn("状态资源 %s 关闭失败: %s", name, exc)
                else:
                    setattr(self, name, None)
            remaining = []
            for service in self.services:
                try:
                    service.shutdown("model record service shutdown")
                except Exception as exc:
                    self.ros.logwarn("采集服务关闭失败: %s", exc)
                    remaining.append(service)
            self.services = remaining
            if self.subscriber is not None:
                try:
                    self.subscriber.unregister()
                except Exception as exc:
                    self.ros.logwarn("决策订阅注销失败: %s", exc)
                else:
                    self.subscriber = None


def main(argv=None):
    parser = argparse.ArgumentParser(description="模型辅助采集 ROS 服务")
    parser.add_argument("--config", default="configs/deploy/deploy.yaml", help="本地模式的仓库内采集配置；平台模式从云端加载")
    parser.add_argument("--start-timeout", type=float, default=60,
                        help="启动推理后等待本轮执行确认的秒数，默认 60")
    if argv is None:
        argv = [arg for arg in sys.argv[1:] if ":=" not in arg]
    args = parser.parse_args(argv)
    root = REPO_ROOT
    config = Path(args.config).expanduser()
    config = (root / config if not config.is_absolute() else config).resolve()
    if root not in config.parents:
        parser.error("采集配置必须位于当前 LeTools-Learning 仓库内")
    from .platform_model_config import platform_only
    platform_mode = platform_only(root)
    if not platform_mode and not config.is_file():
        parser.error(f"配置文件不存在: {config}")
    import rospy
    from kuavo_humanoid_sdk.msg.kuavo_msgs.srv import SetString, SetStringResponse
    from std_msgs.msg import String

    logging.basicConfig(level=logging.INFO)
    rospy.init_node("model_record_service", anonymous=True)
    try:
        from kuavo_record_msgs.msg import ModelRecordStatus
    except ImportError as exc:
        ModelRecordStatus = None
        rospy.logerr("无法加载状态消息，请编译并 source kuavo_record_msgs；"
                     "采集服务继续运行，状态接口不可用: %s", exc)
    existing = {name for name, _ in rospy.get_master().getSystemState()[2][2]}
    if existing.intersection((*SERVICES, ARTIFACTS_SERVICE)):
        raise RuntimeError("模型采集服务已经注册，请勿重复启动节点")
    controller = RecordController(config, repo_root=root, start_timeout=args.start_timeout)
    rospy.on_shutdown(controller.shutdown)
    service = None
    try:
        service = RosRecordService(controller, rospy, SetString, SetStringResponse, String,
                                   ModelRecordStatus)
        controller.start_monitor()
        if platform_mode:
            rospy.loginfo("模型采集服务已就绪，等待平台模型选择及云端采集配置")
        else:
            rospy.loginfo("模型采集服务已就绪，配置: %s", config)
        rospy.spin()
    finally:
        try:
            if service is not None:
                service.close()
        finally:
            controller.shutdown()


if __name__ == "__main__":
    main()
