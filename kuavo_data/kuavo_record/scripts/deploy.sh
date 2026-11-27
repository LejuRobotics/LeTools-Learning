#!/usr/bin/env bash
# 检查部署环境，准备状态消息并按参数启动或安装服务。
set -eo pipefail

usage() {
  cat <<'EOF'
用法：bash kuavo_data/kuavo_record/deploy.sh [--config PATH] [--python PATH] [--start | --build-only | --check-only] [--env-setup PATH] [--ros-setup PATH]

  --config PATH       当前仓库内的部署配置；相对路径以 Learning 根目录为基准。
                      本地模式未指定时沿用已保存配置；平台模式从云端加载采集配置。
  --python PATH       原 Python 脚本使用的解释器；未指定时复用已保存或当前环境。
  --check-only        仅检查 ROS 封装依赖和配置路径，不检查模型、不编译或启动。
  --start             部署完成后在前台启动服务，不安装开机服务。
  --build-only        仅检查并编译，不安装或启动服务。
  --install-service   显式选择默认行为：安装并启动 systemd 开机服务。
  --env-setup PATH    当前 Learning 仓库内的环境脚本，部署和开机时加载。
  --ros-setup PATH    ROS Noetic setup.bash；默认 /opt/ros/noetic/setup.bash。
EOF
}

fail() {
  printf '部署失败：%s\n' "$*" >&2
  exit 1
}

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
source "$repo_root/kuavo_data/kuavo_record/scripts/environment.sh"
config=configs/deploy/deploy.yaml
explicit_config=false
python=""
explicit_environment=false
ros_setup=${ROS_SETUP:-/opt/ros/noetic/setup.bash}
start=false
install_service=true
build_only=false
explicit_install=false
env_setup=""
check_only=false

while (($#)); do
  case "$1" in
    --config|--python|--env-setup|--ros-setup)
      (($# >= 2)) && [[ -n "$2" ]] || fail "$1 需要一个路径"
      case "$1" in
        --config) config=$2; explicit_config=true ;;
        --python) python=$2; explicit_environment=true ;;
        --env-setup) env_setup=$2; explicit_environment=true ;;
        --ros-setup) ros_setup=$2; explicit_environment=true ;;
      esac
      shift 2
      ;;
    --check-only) check_only=true; shift ;;
    --start) start=true; shift ;;
    --build-only) build_only=true; shift ;;
    --install-service) explicit_install=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; fail "未知参数：$1" ;;
  esac
done

[[ "$check_only" == false || ( "$start" == false && "$build_only" == false && "$explicit_install" == false ) ]] ||
  fail "--check-only 不能与启动、编译或安装选项同时使用"
[[ "$start" == false || "$build_only" == false ]] || fail "--start 和 --build-only 不能同时使用"
[[ "$explicit_install" == false || ( "$start" == false && "$build_only" == false ) ]] ||
  fail "--install-service 不能与 --start 或 --build-only 同时使用"
if [[ "$start" == true || "$build_only" == true || "$check_only" == true ]]; then
  install_service=false
fi
if [[ "$install_service" == true ]]; then
  command -v systemctl >/dev/null 2>&1 || fail "开机自启需要 systemd/systemctl"
  if systemctl is-active --quiet kuavo-model-record.service; then
    fail "开机服务仍在运行；先完成采集并 systemctl stop kuavo-model-record.service 后再更新"
  fi
fi
saved_configuration="$repo_root/kuavo_data/kuavo_record/service_config.sh"
if [[ "$explicit_config" == false && -f "$saved_configuration" ]]; then
  config=$(
    record_read_service_config "$repo_root" "$saved_configuration" || exit 1
    printf '%s' "$model_config"
  ) || fail "无法读取已保存的部署配置；请用 --config 指定原 Learning 配置"
  printf '沿用已保存的 Learning 配置：%s\n' "$config"
fi
reuse_saved_environment=false
if [[ -f "$saved_configuration" ]]; then
  if (
    record_read_service_config "$repo_root" "$saved_configuration" "$config" || exit 1
    [[ "$saved_environment_matches" == true ]]
  ); then
    reuse_saved_environment=true
  else
    printf '已忽略旧机器或失效的运行环境，将使用当前 Python 环境；ROS 网络参数使用当前终端设置。\n'
  fi
fi
if [[ "$reuse_saved_environment" == true && "$explicit_environment" == false &&
      -z "${ROS_SETUP:-}" ]]; then
  saved_master=${ROS_MASTER_URI:-}; saved_ip=${ROS_IP:-}; saved_hostname=${ROS_HOSTNAME:-}
  saved_environment=$(
    record_read_service_config "$repo_root" "$saved_configuration" "$config" || exit 1
    [[ -z "${robot_setup:-}" ]] || { printf '旧配置绑定了其他机器人仓库；请用 --python 指定 Learning 环境重新部署\n' >&2; exit 1; }
    [[ -n "${model_python:-}" ]] || exit 1
    printf 'python=%q\nenv_setup=%q\nros_setup=%q\n' \
      "$model_python" "${env_setup:-}" "${ros_setup:-/opt/ros/noetic/setup.bash}"
    printf 'export PATH=%q\nexport PYTHONPATH=%q\nexport LD_LIBRARY_PATH=%q\n' \
      "${model_path:-$PATH}" "${model_pythonpath:-}" "${model_ld_library_path:-}"
    printf 'export ROS_MASTER_URI=%q\nexport ROS_IP=%q\nexport ROS_HOSTNAME=%q\n' \
      "$(record_default_master_uri)" "${ROS_IP:-}" "${ROS_HOSTNAME:-}"
    if [[ -n "${ROBOT_VERSION:-}" ]]; then printf 'export ROBOT_VERSION=%q\n' "$ROBOT_VERSION"; fi
  ) || fail "无法复用已保存的环境；请用 --python 指定原脚本的解释器或使用仓库内 --env-setup"
  eval "$saved_environment"
  [[ -z "$saved_master" ]] || export ROS_MASTER_URI="$saved_master"
  [[ -z "$saved_ip" ]] || export ROS_IP="$saved_ip"
  [[ -z "$saved_hostname" ]] || export ROS_HOSTNAME="$saved_hostname"
  printf '复用已保存的运行环境：%s\n' "$python"
fi
if [[ "$reuse_saved_environment" == false && "$explicit_environment" == false && -f "$saved_configuration" ]]; then
  env_setup=$(
    record_read_service_config "$repo_root" "$saved_configuration" "$config" || exit 1
    printf '%s' "$env_setup"
  ) || fail "无法读取环境脚本；请显式指定 --env-setup"
fi
if [[ -n "$env_setup" ]]; then
  [[ -f "$env_setup" ]] || fail "环境脚本不存在：$env_setup"
  env_setup=$(realpath "$env_setup")
  [[ "$env_setup" == "$repo_root/"* ]] || fail "环境脚本必须位于当前 LeTools-Learning 仓库内：$env_setup"
  saved_master=${ROS_MASTER_URI:-}; saved_ip=${ROS_IP:-}; saved_hostname=${ROS_HOSTNAME:-}
  source "$env_setup"
  [[ -z "$saved_master" ]] || export ROS_MASTER_URI="$saved_master"
  [[ -z "$saved_ip" ]] || export ROS_IP="$saved_ip"
  [[ -z "$saved_hostname" ]] || export ROS_HOSTNAME="$saved_hostname"
fi
export PYTHONDONTWRITEBYTECODE=1
source "$repo_root/kuavo_data/kuavo_record/scripts/environment.sh"
python=$(record_select_python "$python") || fail "请激活原脚本的环境或用 --python 指定解释器"
export PATH="$(dirname -- "$python"):$PATH"

if [[ "$config" != /* ]]; then config="$repo_root/$config"; fi
config=$(realpath -m -- "$config")
[[ "$config" == "$repo_root/"* ]] || fail "采集配置必须位于当前 LeTools-Learning 仓库内：$config"
[[ -f "$repo_root/kuavo_deploy/src/scripts/script.py" ]] ||
  fail "缺少 kuavo_deploy；请部署匹配版本的完整 LeTools-Learning 仓库，不能只复制 kuavo_record"
[[ -f "$ros_setup" ]] || fail "ROS 环境脚本不存在：$ros_setup；请用 --ros-setup 指定"
ros_setup=$(realpath "$ros_setup")
record_isolate_ros_paths "$repo_root" "$(dirname -- "$ros_setup")"
source "$ros_setup" --extend
export ROS_MASTER_URI="$(record_default_master_uri)"
[[ "${ROS_DISTRO:-}" == noetic ]] || fail "需要 ROS Noetic，当前为 ${ROS_DISTRO:-未加载}"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_root"
collection_mode=$(record_collection_mode "$python" "$repo_root") || fail "无法读取采集配置来源"
[[ "$collection_mode" == platform || -f "$config" ]] || fail "配置文件不存在：$config"
if [[ "$collection_mode" == platform ]]; then
  printf '平台模式：采集配置随所选模型下载，本地 --config 路径不参与采集。\n'
fi
"$python" -B -c 'import rospy, yaml; from std_msgs.msg import String; from kuavo_deploy.utils.dagger_msgs import DaggerDecision; from kuavo_humanoid_sdk.msg.kuavo_msgs.srv import SetString, SetStringResponse' ||
  fail "ROS 服务依赖不可用；请用 --python 选择原脚本可运行的环境，按需传入仓库内 --env-setup；不需要其他机器人仓库"

if [[ "$check_only" == true ]]; then
  printf 'ROS 封装检查通过：Python=%s\n配置=%s\n未检查模型、推理依赖、配置内容及 ROS 在线状态。\n' "$python" "$config"
  exit 0
fi
workspace="$repo_root/kuavo_data/kuavo_record/record_msgs_ws"
[[ "$(realpath -m -- "$workspace")" == "$workspace" ]] || fail "消息工作空间不能指向仓库外或其他目录"
message_link="$workspace/src/kuavo_record_msgs"
if [[ -e "$message_link" && ! -L "$message_link" ]]; then
  fail "消息工作空间已有非软链接路径，拒绝覆盖：$message_link"
fi
mkdir -p "$workspace/src"
ln -sfnT "$repo_root/kuavo_data/kuavo_record/kuavo_record_msgs" "$message_link"
message_source="$repo_root/kuavo_data/kuavo_record/kuavo_record_msgs"
message_signature=$(sha256sum "$message_source/CMakeLists.txt" "$message_source/package.xml" "$message_source"/msg/*.msg) ||
  fail "本包消息源码不完整"
message_stamp="$workspace/.message_sources.sha256"
deployment_stamp="$workspace/.deployment_location"
deployment_location="$repo_root:$(record_host_id)"
if [[ "$build_only" == false && -f "$workspace/devel/setup.bash" && -f "$message_stamp" &&
      -f "$deployment_stamp" && "$(<"$deployment_stamp")" == "$deployment_location" &&
      "$(<"$message_stamp")" == "$message_signature" ]] &&
   (source "$workspace/devel/setup.bash" --extend &&
    "$python" -B -c 'from kuavo_record_msgs.msg import ModelRecordStatus') >/dev/null 2>&1; then
  printf '复用本机已编译的状态消息：%s\n' "$workspace"
else
  command -v catkin_make >/dev/null 2>&1 || fail "首次编译或消息更新需要 catkin_make，请安装/加载 ROS Noetic"
  [[ -x /usr/bin/python3 ]] || fail "找不到 ROS 消息生成所需的 /usr/bin/python3"
  [[ -x /usr/bin/cc && -x /usr/bin/c++ ]] || fail "ROS 消息编译需要系统 C/C++ 编译器，请安装 build-essential"
  catkin_command=$(command -v catkin_make)
  if [[ ! -f "$deployment_stamp" || "$(<"$deployment_stamp")" != "$deployment_location" ]]; then
    rm -rf -- "$workspace/build" "$workspace/devel"
  fi
  : > "$message_stamp"
  (
    unset PYTHONPATH LD_LIBRARY_PATH CMAKE_PREFIX_PATH ROS_PACKAGE_PATH
    unset CC CXX CPP AR AS LD NM RANLIB STRIP
    unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH
    unset CMAKE_ARGS CMAKE_TOOLCHAIN_FILE CONDA_BUILD_SYSROOT
    export PATH=/usr/bin:/bin
    source "$ros_setup"
    "$catkin_command" -C "$workspace" -DPYTHON_EXECUTABLE=/usr/bin/python3 \
      -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ -j2 -l2
  )
fi
source "$workspace/devel/setup.bash" --extend
"$python" -c 'import rospy; from kuavo_humanoid_sdk.msg.kuavo_msgs.srv import SetString; from kuavo_record_msgs.msg import ModelRecordStatus' ||
  fail "ROS 消息编译完成，但当前 Python 无法导入消息；请检查工作空间及 Python 版本"

printf '%s\n' "$message_signature" > "$message_stamp"
printf '%s\n' "$deployment_location" > "$deployment_stamp"

printf '消息准备和依赖检查完成：%s\n配置：%s\n' "$workspace" "$config"
printf '新终端需加载相同的 Learning Python/系统 ROS 环境，并运行：\n  source %q\n  cd %q\n  %q -m kuavo_data.kuavo_record.core.ros_service --config %q\n' \
  "$workspace/devel/setup.bash" "$repo_root" "$python" "$config"
if [[ "$start" == true ]]; then
  if [[ -n "${ROS_IP:-}" && -n "${ROS_HOSTNAME:-}" ]]; then
    [[ "$ROS_IP" == "$ROS_HOSTNAME" ]] || fail "ROS_IP 与 ROS_HOSTNAME 不一致，请仅保留一个"
    unset ROS_HOSTNAME
  fi
  [[ -n "${ROS_IP:-}" ]] || unset ROS_IP
  [[ -n "${ROS_HOSTNAME:-}" ]] || unset ROS_HOSTNAME
  record_configure_ros_network "$python" "$repo_root" || exit 1
  mkdir -p "$repo_root/kuavo_data/kuavo_record/log/ros"
  export ROS_LOG_DIR="$repo_root/kuavo_data/kuavo_record/log/ros"
  printf '正在前台启动采集服务；启动节点不会自动执行机器人动作。\n'
  exec "$python" -m kuavo_data.kuavo_record.core.ros_service --config "$config"
fi
if [[ "$install_service" == true ]]; then
  bash "$repo_root/kuavo_data/kuavo_record/service.sh" install \
    --config "$config" \
    --python "$(command -v "$python")" --env-setup "$env_setup" --ros-setup "$ros_setup"
fi
