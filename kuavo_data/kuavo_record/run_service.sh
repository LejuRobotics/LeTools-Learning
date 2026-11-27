#!/usr/bin/env bash
# 启动采集服务。
set -eo pipefail
package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec bash "$package_dir/scripts/run_service.sh" "$@"
