# 选择 ROS Master 地址并确定本机 ROS 网络变量。

import ipaddress
import json
import os
import shlex
import socket
import subprocess
import sys


DEFAULT_MASTER_URI = "http://kuavo_master:11311"
FALLBACK_MASTER_URI = "http://192.168.26.1:11311"


def resolve_network(environment):
    local_ip = environment.get("ROS_IP", "")
    hostname = environment.get("ROS_HOSTNAME", "")
    if local_ip and hostname:
        if local_ip != hostname:
            raise ValueError("ROS_IP 与 ROS_HOSTNAME 不一致，请仅保留一个")
        hostname = ""
    uri = DEFAULT_MASTER_URI
    try:
        addresses = socket.getaddrinfo("kuavo_master", 11311,
                                       socket.AF_INET, socket.SOCK_STREAM)
    except socket.gaierror:
        addresses = []
    if not addresses:
        uri = FALLBACK_MASTER_URI
        addresses = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.26.1", 11311))]
        print("kuavo_master 无法解析到 IPv4，使用备用 Master：" + uri, file=sys.stderr)
    if not local_ip and not hostname:
        errors = []
        for address in dict.fromkeys(item[4][0] for item in addresses):
            try:
                result = subprocess.run(
                    ["ip", "-4", "-j", "route", "get", address],
                    check=True, capture_output=True, text=True, timeout=3)
                routes = json.loads(result.stdout)
                source = routes[0].get("prefsrc", "") if routes else ""
                candidate = ipaddress.IPv4Address(source)
                if candidate.is_unspecified or (candidate.is_loopback
                        and not ipaddress.IPv4Address(address).is_loopback):
                    raise ValueError("路由源地址不可用于连接机器人")
                local_ip = str(candidate)
                break
            except (OSError, subprocess.SubprocessError, ValueError, TypeError,
                    KeyError, AttributeError) as exc:
                errors.append(str(exc))
        if not local_ip:
            raise ValueError("无法获取到 ROS Master 的本机路由地址：" + "; ".join(errors))
    return {"ROS_MASTER_URI": uri, "ROS_IP": local_ip, "ROS_HOSTNAME": hostname}


def main():
    try:
        network = resolve_network(os.environ)
    except (OSError, ValueError) as exc:
        print(f"ROS 网络配置失败：{exc}；请检查 Master 主机名解析和机器人网络连接", file=sys.stderr)
        return 1
    for name, value in network.items():
        print(f"export {name}={shlex.quote(value)}" if value else f"unset {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
