#!/usr/bin/env bash
# 转发服务管理参数。
set -eo pipefail
package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec bash "$package_dir/scripts/service.sh" "$@"
