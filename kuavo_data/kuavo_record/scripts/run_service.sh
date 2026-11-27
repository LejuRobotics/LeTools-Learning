#!/usr/bin/env bash
# 加载运行环境，等待 ROS Master 就绪后启动采集节点。
set -eo pipefail

package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ -f "$package_dir/service_config.sh" ]] || { echo "缺少服务配置，请重新运行 deploy.sh（默认安装开机服务）" >&2; exit 1; }
repo_root=$(cd -- "$package_dir/../.." && pwd -P)
source "$package_dir/scripts/environment.sh"
current_master_uri=$(record_default_master_uri)
current_ros_ip=${ROS_IP:-}; current_ros_hostname=${ROS_HOSTNAME:-}
current_ros_setup=${ROS_SETUP:-/opt/ros/noetic/setup.bash}
record_read_service_config "$repo_root" "$package_dir/service_config.sh" || exit 1
[[ -z "${robot_setup:-}" ]] || { echo "旧配置绑定了其他机器人仓库，请重新部署" >&2; exit 1; }
if [[ "$saved_environment_matches" == false ]]; then
  model_python=""; model_path=""; model_pythonpath=""; model_ld_library_path=""
  ros_setup=$current_ros_setup
  ROS_MASTER_URI=$current_master_uri; ROS_IP=$current_ros_ip; ROS_HOSTNAME=$current_ros_hostname
fi
configured_master_uri=$(record_default_master_uri)
configured_ros_ip=${ROS_IP:-}
configured_ros_hostname=${ROS_HOSTNAME:-}

if [[ -n "$env_setup" ]]; then
  env_setup=$(realpath "$env_setup")
  [[ "$env_setup" == "$repo_root/"* ]] || { echo "环境脚本必须位于当前 Learning 仓库内" >&2; exit 1; }
  source "$env_setup"
fi
export PYTHONDONTWRITEBYTECODE=1
[[ -z "${model_pythonpath:-}" ]] || export PYTHONPATH="$model_pythonpath${PYTHONPATH:+:$PYTHONPATH}"
[[ -z "${model_ld_library_path:-}" ]] || export LD_LIBRARY_PATH="$model_ld_library_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PATH="${model_path:+$model_path:}$PATH"
source "$package_dir/scripts/environment.sh"
model_python=$(record_select_python "$model_python") || exit 1
PATH="$(dirname -- "$model_python"):$PATH"
record_isolate_ros_paths "$repo_root" "$(dirname -- "${ros_setup:-/opt/ros/noetic/setup.bash}")"
source "${ros_setup:-/opt/ros/noetic/setup.bash}" --extend
source "$package_dir/record_msgs_ws/devel/setup.bash" --extend
ROS_MASTER_URI=$configured_master_uri
ROS_IP=$configured_ros_ip
ROS_HOSTNAME=$configured_ros_hostname
if [[ -n "$ROS_IP" && -n "$ROS_HOSTNAME" ]]; then
  [[ "$ROS_IP" == "$ROS_HOSTNAME" ]] || { echo "ROS_IP 与 ROS_HOSTNAME 不一致" >&2; exit 1; }
  unset ROS_HOSTNAME
fi
if [[ -n "${ROS_IP:-}" ]]; then export ROS_IP; else unset ROS_IP; fi
if [[ -n "${ROS_HOSTNAME:-}" ]]; then export ROS_HOSTNAME; else unset ROS_HOSTNAME; fi
export PATH ROS_MASTER_URI
record_configure_ros_network "$model_python" "$repo_root" || exit 1
mkdir -p "$package_dir/log/ros"
export ROS_LOG_DIR="$package_dir/log/ros"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_root"

"$model_python" -B -c 'import rospy, yaml; from std_msgs.msg import String; from kuavo_deploy.utils.dagger_msgs import DaggerDecision; from kuavo_humanoid_sdk.msg.kuavo_msgs.srv import SetString, SetStringResponse; from kuavo_record_msgs.msg import ModelRecordStatus'
timeout 65s "$model_python" -B - <<'PY'
import os, socket, time, xmlrpc.client
socket.setdefaulttimeout(3)
uri = os.environ["ROS_MASTER_URI"]
deadline = time.monotonic() + 60
error = ""
while time.monotonic() < deadline:
    try:
        code, message, pid = xmlrpc.client.ServerProxy(uri).getPid("/model_record_startup")
        if code != 1:
            raise RuntimeError(message)
        break
    except Exception as exc:
        error = str(exc)
        print(f"等待 ROS Master: {uri}: {error}", flush=True)
        time.sleep(2)
else:
    raise SystemExit(f"ROS Master 等待超时: {uri}: {error}")
PY

exec "$model_python" -u -m kuavo_data.kuavo_record.core.ros_service --config "$model_config"
