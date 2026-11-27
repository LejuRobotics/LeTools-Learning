#!/usr/bin/env bash
# 处理可迁移的仓库路径和本机运行环境。
record_default_master_uri() {
  printf '%s\n' 'http://kuavo_master:11311'
}

record_configure_ros_network() {
  local network_exports
  network_exports=$("$1" -B "$2/kuavo_data/kuavo_record/core/ros_network.py") || return 1
  eval "$network_exports"
  printf 'ROS 网络：Master=%s，本机=%s\n' "$ROS_MASTER_URI" "${ROS_IP:-${ROS_HOSTNAME:-}}"
}

record_host_id() {
  { cat /etc/machine-id; id -u; printf '%s\n' "$HOME"; } | sha256sum | cut -d ' ' -f 1
}

record_portable_paths() {
  local root=$1 entry joined=""
  local -a entries
  IFS=: read -ra entries <<< "${2:-}"
  for entry in "${entries[@]}"; do
    [[ -n "$entry" ]] || continue
    if [[ "$entry" == "$root" || "$entry" == "$root/"* ]]; then
      entry='${REPO_ROOT}'"${entry#"$root"}"
    elif [[ "$entry" == "$HOME" || "$entry" == "$HOME/"* ]]; then
      entry='${HOME}'"${entry#"$HOME"}"
    fi
    joined="${joined:+$joined:}$entry"
  done
  printf '%s\n' "$joined"
}

record_expand_paths() {
  local value=${2:-}
  value=${value//'${REPO_ROOT}'/"$1"}
  value=${value//'${HOME}'/"$HOME"}
  printf '%s\n' "$value"
}

record_repo_file() {
  local root=$1 value=$2 old_root=${3:-}
  [[ -n "$value" ]] || { printf '仓库文件路径不能为空\n' >&2; return 1; }
  if [[ "$value" == /* && "$value" != "$root/"* && -n "$old_root" && "$value" == "$old_root/"* ]]; then
    value=${value#"$old_root/"}
  fi
  [[ "$value" == /* ]] || value="$root/$value"
  value=$(realpath -m -- "$value") || return 1
  [[ "$value" == "$root/"* ]] || { printf '文件必须位于当前 Learning 仓库内：%s\n' "$value" >&2; return 1; }
  [[ "${4:-false}" == true || -f "$value" ]] || { printf '仓库文件不存在：%s\n' "$value" >&2; return 1; }
  printf '%s\n' "$value"
}

record_read_service_config() {
  local learning_root=$1 configuration=$2 old_root
  service_config_version=1; repo_root=""; model_host=""
  model_config=""; model_python=""; env_setup=""; robot_setup=""
  model_path=""; model_pythonpath=""; model_ld_library_path=""
  ros_setup=/opt/ros/noetic/setup.bash
  source "$configuration" || return 1
  old_root=$repo_root
  repo_root=$learning_root
  [[ "$service_config_version" == 1 || "$service_config_version" == 2 ]] || return 1
  if [[ -n "${3:-}" ]]; then
    model_config=$3
  else
    [[ "$service_config_version" == 2 || "$model_config" == /* ]] || return 1
  fi
  model_config=$(record_repo_file "$learning_root" "$model_config" "$old_root" true) || return 1
  if [[ -n "$env_setup" ]]; then
    env_setup=$(record_repo_file "$learning_root" "$env_setup" "$old_root") || return 1
  fi
  saved_environment_matches=false
  if [[ "$service_config_version" == 2 ]]; then
    [[ -n "$model_host" && "$model_host" == "$(record_host_id)" ]] && saved_environment_matches=true
  elif [[ -z "$old_root" || "$old_root" == "$learning_root" ]]; then
    saved_environment_matches=true
  fi
  if [[ "$saved_environment_matches" == true ]]; then
    model_python=$(record_expand_paths "$learning_root" "$model_python")
    model_path=$(record_expand_paths "$learning_root" "$model_path")
    model_pythonpath=$(record_expand_paths "$learning_root" "$model_pythonpath")
    model_ld_library_path=$(record_expand_paths "$learning_root" "$model_ld_library_path")
    ros_setup=$(record_expand_paths "$learning_root" "$ros_setup")
    [[ -x "$model_python" ]] || saved_environment_matches=false
  fi
  return 0
}

record_collection_mode() {
  PYTHONPATH="$2${PYTHONPATH:+:$PYTHONPATH}" "$1" -B -c '
import sys
from kuavo_data.kuavo_record.core.platform_model_config import platform_only
print("platform" if platform_only(sys.argv[1]) else "local")
' "$2"
}

record_write_service_config() {
  local root=$1
  printf '# 自动生成：仓库文件使用相对路径；环境提示只在原机器和用户下复用。\n'
  printf 'service_config_version=2\nmodel_config=%q\nenv_setup=%q\n' \
    "${model_config#"$root/"}" "${env_setup#"$root/"}"
  printf 'model_host=%q\nmodel_python=%q\nros_setup=%q\n' "$(record_host_id)" \
    "$(record_portable_paths "$root" "$model_python")" "$(record_portable_paths "$root" "$ros_setup")"
  printf 'ROS_MASTER_URI=%q\nROS_IP=%q\nROS_HOSTNAME=%q\n' \
    "$(record_default_master_uri)" "${ROS_IP:-}" "${ROS_HOSTNAME:-}"
  printf 'model_path=%q\nmodel_pythonpath=%q\nmodel_ld_library_path=%q\n' \
    "$(record_portable_paths "$root" "$PATH")" \
    "$(record_portable_paths "$root" "${PYTHONPATH:-}")" \
    "$(record_portable_paths "$root" "${LD_LIBRARY_PATH:-}")"
  if [[ -n "${ROBOT_VERSION:-}" ]]; then printf 'export ROBOT_VERSION=%q\n' "$ROBOT_VERSION"; fi
}

record_select_python() {
  local requested=${1:-} prefix
  if [[ -z "$requested" ]]; then
    for prefix in "${VIRTUAL_ENV:-}" "${CONDA_PREFIX:-}"; do
      if [[ -n "$prefix" ]]; then
        requested="$prefix/bin/python"
        break
      fi
    done
  fi
  if [[ -z "$requested" ]]; then
    requested=$(command -v python || command -v python3) || {
      printf '找不到 Python；请激活原脚本的环境或使用 --python 指定解释器\n' >&2
      return 1
    }
  fi
  if [[ "$requested" != */* ]]; then
    requested=$(command -v -- "$requested") || {
      printf '找不到指定的 Python；请检查 --python 参数\n' >&2
      return 1
    }
  fi
  [[ -f "$requested" && -x "$requested" ]] || {
    printf 'Python 不存在或不可执行：%s；请激活原脚本的环境或使用 --python 指定\n' "$requested" >&2
    return 1
  }
  printf '%s/%s\n' "$(cd -- "$(dirname -- "$requested")" && pwd -P)" "$(basename -- "$requested")"
}

record_isolate_ros_paths() {
  local learning_root=$1 ros_prefix=$2 name entry resolved parent prefix blocked joined
  local -a prefixes entries
  IFS=: read -ra prefixes <<< "${CMAKE_PREFIX_PATH:-}"
  for name in PATH PYTHONPATH LD_LIBRARY_PATH CMAKE_PREFIX_PATH ROS_PACKAGE_PATH; do
    IFS=: read -ra entries <<< "${!name:-}"
    joined=""
    for entry in "${entries[@]}"; do
      [[ -n "$entry" ]] || continue
      resolved=$(realpath -m -- "$entry")
      blocked=false
      if [[ "$resolved" != "$learning_root" && "$resolved" != "$learning_root/"* &&
            "$resolved" != "$ros_prefix" && "$resolved" != "$ros_prefix/"* ]]; then
        for prefix in "${prefixes[@]}"; do
          [[ -n "$prefix" ]] || continue
          prefix=$(realpath -m -- "$prefix")
          [[ "$prefix" != "$learning_root" && "$prefix" != "$learning_root/"* && "$prefix" != "$ros_prefix" ]] || continue
          if [[ "$resolved" == "$prefix" || "$resolved" == "$prefix/"* ]]; then blocked=true; fi
          if [[ "$prefix" == */devel || "$prefix" == */install ]]; then
            [[ "$resolved" != "${prefix%/*}/src" && "$resolved" != "${prefix%/*}/src/"* ]] || blocked=true
          fi
        done
        parent=$resolved
        while [[ "$parent" != / ]]; do
          if [[ -f "$parent/.catkin" ]]; then blocked=true; break; fi
          parent=${parent%/*}
          [[ -n "$parent" ]] || break
        done
      fi
      [[ "$blocked" == false ]] || continue
      joined="${joined:+$joined:}$entry"
    done
    printf -v "$name" '%s' "$joined"
    export "$name"
  done
}
