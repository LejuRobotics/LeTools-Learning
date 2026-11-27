#!/usr/bin/env bash
# 安装、卸载或查询采集服务。
set -eo pipefail

package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
repo_root=$(cd -- "$package_dir/../.." && pwd -P)
service_name=kuavo-model-record.service
unit_file="${KUAVO_RECORD_UNIT_DIR:-/etc/systemd/system}/$service_name"
configuration="$package_dir/service_config.sh"

fail() { printf '服务管理失败：%s\n' "$*" >&2; exit 1; }
as_root() {
  if [[ "$(id -u)" == 0 ]]; then "$@"; else sudo "$@"; fi
}
unit_value() {
  local value=${1//%/%%}
  value=${value//\\/\\\\}
  value=${value//\"/\\\"}
  printf '"%s"' "$value"
}

if [[ ${1:-} == install || ${1:-} == uninstall ]]; then
  exec 9<"$package_dir"
  flock -n 9 || fail "本仓库的服务安装或卸载正在进行"
fi

case "${1:-}" in
  install)
    shift
    model_python=""; model_config=""; env_setup=""; ros_setup=/opt/ros/noetic/setup.bash
    while (($#)); do
      case "$1" in
        --config|--python|--env-setup|--ros-setup)
          (($# >= 2)) || fail "$1 需要路径"
          case "$1" in
            --config) model_config=$2 ;;
            --python) model_python=$2 ;;
            --env-setup) env_setup=$2 ;;
            --ros-setup) ros_setup=$2 ;;
          esac
          shift 2 ;;
        *) fail "未知参数：$1" ;;
      esac
    done
    [[ -n "$model_config" && -f "$package_dir/record_msgs_ws/devel/setup.bash" ]] ||
      fail "配置路径或本包消息工作空间未就绪"
    [[ -f "$ros_setup" ]] || fail "ROS 环境脚本不存在：$ros_setup"
    ros_setup=$(realpath "$ros_setup")
    [[ -z "$env_setup" || -f "$env_setup" ]] || fail "Python 环境脚本不存在：$env_setup"
    source "$package_dir/scripts/environment.sh"
    model_python=$(record_select_python "$model_python") || fail "请用 --python 指定原脚本的解释器"
    export PATH="$(dirname -- "$model_python"):$PATH"
    collection_mode=$(record_collection_mode "$model_python" "$repo_root") || fail "无法读取采集配置来源"
    [[ "$collection_mode" == platform || -f "$model_config" ]] || fail "配置文件不存在：$model_config"
    [[ "$(id -u)" == 0 ]] || command -v sudo >/dev/null || fail "需要 sudo 安装开机服务"
    [[ "$model_python" == /* ]] || model_python="$PWD/$model_python"
    model_config=$(realpath -m -- "$model_config")
    [[ "$model_config" == "$repo_root/"* ]] || fail "采集配置必须位于当前 LeTools-Learning 仓库内"
    if [[ -n "$env_setup" ]]; then
      env_setup=$(realpath "$env_setup")
      [[ "$env_setup" == "$repo_root/"* ]] || fail "环境脚本必须位于当前 LeTools-Learning 仓库内"
    fi
    ros_master_uri=$(record_default_master_uri)
    ros_ip=${ROS_IP:-}
    ros_hostname=${ROS_HOSTNAME:-}
    record_isolate_ros_paths "$repo_root" "$(dirname -- "$ros_setup")"
    model_path=$PATH
    if [[ -n "$ros_ip" && -n "$ros_hostname" ]]; then
      [[ "$ros_ip" == "$ros_hostname" ]] || fail "ROS_IP 与 ROS_HOSTNAME 不一致，请仅保留一个"
      ros_hostname=""
    fi
    [[ "$ros_master_uri" != *$'\n'* && "$ros_ip" != *$'\n'* && "$ros_hostname" != *$'\n'* ]] ||
      fail "ROS 地址不能包含换行符"
    umask 077
    mkdir -p "$package_dir/runtime"
    staging=$(mktemp -d "$package_dir/runtime/service-install.XXXXXXXX")
    step=""
    finish_install() {
      if [[ $? == 0 || -z "$step" ]]; then
        rm -rf -- "$staging"
      else
        printf '服务安装失败于%s。安装现场及已有备份保存在 %s\n' "$step" "$staging" >&2
      fi
    }
    trap finish_install EXIT
    ROS_MASTER_URI=$ros_master_uri ROS_IP=$ros_ip ROS_HOSTNAME=$ros_hostname \
      record_write_service_config "$repo_root" > "$staging/new-config"
    {
      printf '[Unit]\nDescription=Kuavo model-assisted recording ROS service\nWants=network-online.target\nAfter=network-online.target\n\n'
      printf 'ConditionPathExists=%s/run_service.sh\n\n' "${package_dir//%/%%}"
      printf '[Service]\nType=simple\nUser=%s\n' "$(id -un)"
      printf 'ExecStart=/bin/bash %s\n' "$(unit_value "$package_dir/run_service.sh")"
      printf 'Restart=always\nRestartSec=3\nKillMode=mixed\nTimeoutStopSec=120\n\n'
      printf '[Install]\nWantedBy=multi-user.target\n'
    } > "$staging/new-unit"
    if [[ -f "$configuration" ]]; then cp -- "$configuration" "$staging/previous-config"; fi
    query_rc=0
    state=$(systemctl show -p LoadState -p ActiveState -p FragmentPath -- "$service_name") || query_rc=$?
    load_state=""; active_state=""; fragment=""
    while IFS='=' read -r key value; do
      case "$key" in
        LoadState) load_state=$value ;;
        ActiveState) active_state=$value ;;
        FragmentPath) fragment=$value ;;
      esac
    done <<< "$state"
    if [[ -e "$unit_file" || -L "$unit_file" ]]; then
      [[ $query_rc == 0 && "$load_state" == loaded && "$active_state" == inactive && "$fragment" == "$unit_file" ]] ||
        fail "无法确认本机 unit 已停止，取消重装"
      installed_start=$(awk '
        /^\[/ { in_service = ($0 == "[Service]") }
        in_service && /^[[:blank:]]*ExecStart[[:blank:]]*=/ { print }
      ' "$unit_file")
      current_start="ExecStart=/bin/bash $(unit_value "$package_dir/run_service.sh")"
      legacy_start="ExecStart=/bin/bash $(unit_value "$repo_root/kuavo_record/run_service.sh")"
      [[ "$installed_start" == "$current_start" || "$installed_start" == "$legacy_start" ]] ||
        fail "同名 systemd 服务属于其他目录，拒绝覆盖：$unit_file"
      cp -- "$unit_file" "$staging/previous-unit"
      step="禁用旧服务"
      as_root systemctl --no-reload disable "$service_name"
      step="移除旧 unit"
      as_root rm -- "$unit_file"
      step="卸载后重载 systemd"
      as_root systemctl daemon-reload
    elif [[ "$load_state:$active_state" != not-found:inactive || -n "$fragment" ||
            ( $query_rc != 0 && $query_rc != 4 ) ]]; then
      fail "无法确认是首次安装，取消安装"
    fi
    step="安装新 unit"
    as_root install -m 0644 "$staging/new-unit" "$unit_file"
    step="安装服务配置"
    mv -fT -- "$staging/new-config" "$configuration"
    step="安装后重载 systemd"
    as_root systemctl daemon-reload
    step="启用并启动新服务"
    as_root systemctl enable --now "$service_name"
    printf '开机自启已安装（ROS 接口就绪状态请单独检查）：%s\n检查：systemctl status %s\n' "$unit_file" "$service_name"
    ;;
  uninstall)
    [[ $# == 1 ]] || fail "卸载不接受其他参数"
    [[ -e "$unit_file" ]] || fail "未找到已安装的服务：$unit_file"
    [[ $(<"$unit_file") == *"ExecStart=/bin/bash $(unit_value "$package_dir/run_service.sh")"* ]] ||
      fail "同名 systemd 服务属于其他目录，拒绝删除：$unit_file"
    as_root systemctl disable --now "$service_name"
    as_root rm "$unit_file"
    as_root systemctl daemon-reload
    rm -f "$configuration"
    printf '已卸载开机自启；如需保留录制数据，请先备份 outputs/ 再移除 kuavo_record。\n'
    ;;
  status)
    [[ $# == 1 ]] || fail "status 不接受其他参数"
    systemctl status "$service_name"
    ;;
  *) fail '用法：bash kuavo_data/kuavo_record/service.sh install|uninstall|status' ;;
esac
