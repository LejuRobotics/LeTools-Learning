# 校验平台模型参数并生成模型启动配置。

from kuavo_data.kuavo_record import MODEL_CONFIG
import copy
import math
from pathlib import Path
import re

import yaml


class ModelConfigError(ValueError):
    pass


def load_model_server_settings(root):
    path = Path(root) / MODEL_CONFIG
    value = yaml.safe_load(path.read_text()) if path.is_file() else {}
    if not isinstance(value, dict):
        raise ModelConfigError("model_server.yaml 必须是对象")
    if value.get("selection_source", "local") not in ("local", "platform"):
        raise ModelConfigError("selection_source 必须是 local 或 platform")
    return value


def platform_only(root):
    return load_model_server_settings(root).get("selection_source", "local") == "platform"


def resolve_local_init_bag_override(root):
    local = load_model_server_settings(root)
    if "local_init_bag" not in local:
        return False, None
    value = local["local_init_bag"]
    if value is None:
        return True, None
    if not isinstance(value, str) or not value.strip():
        raise ModelConfigError("local_init_bag 必须是仓库相对路径，或显式设为 null")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ModelConfigError("local_init_bag 必须是 kuavo_data/kuavo_record/ 下的仓库相对路径")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if root / "kuavo_data/kuavo_record" not in path.parents:
        raise ModelConfigError("local_init_bag 必须位于当前仓库 kuavo_data/kuavo_record/ 内")
    if not path.is_file() or path.stat().st_size == 0:
        raise ModelConfigError("本地初始化轨迹不存在或为空: " + str(path))
    return True, path


def parse_platform_model_config(text):
    value = yaml.safe_load(text)
    if not isinstance(value, dict) or not value:
        raise ModelConfigError("平台模型配置必须是非空 JSON/YAML 对象")
    return value


def resolve_platform_deploy_config(root, request, raw):
    if any(key in raw for key in ("env", "inference", "policy_type")):
        return None
    settings = load_model_server_settings(root)
    bindings = settings.get("model_bindings", {})
    if not isinstance(bindings, dict):
        raise ModelConfigError("model_bindings 必须是对象")
    versions = bindings.get(request.get("modelId"), {})
    if (not any(key in raw for key in ("adapters", "args", "model_server", "policy_config_name"))
            and not (isinstance(versions, dict) and request.get("versionId") in versions)):
        return None
    resolve_model_server_selection(root, request, raw)
    configured = settings.get("deploy_config")
    if not isinstance(configured, str) or not configured.strip():
        raise ModelConfigError("平台仅提供模型参数，请在 model_server.yaml 中设置本机 deploy_config")
    root = Path(root).resolve()
    path = (root / configured).resolve()
    if root not in path.parents or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ModelConfigError("平台模型使用的本机 deploy_config 必须是仓库内有效的采集 YAML")
    return path


def resolve_model_server_selection(root, request, raw):
    bindings = load_model_server_settings(root).get("model_bindings", {})
    if not isinstance(bindings, dict):
        raise ModelConfigError("model_bindings 必须是对象")
    versions = bindings.get(request["modelId"], {})
    if not isinstance(versions, dict):
        raise ModelConfigError("模型绑定必须按版本 ID 配置")
    binding = versions.get(request["versionId"], {})
    if not isinstance(binding, dict) or set(binding) - {"profile", "args", "config_fields"}:
        raise ModelConfigError("模型版本绑定只允许 profile、args、config_fields")
    profile = request.get("runtimeProfile") or binding.get("profile", "")
    if request.get("runtimeProfile") and binding.get("profile") not in (None, profile):
        raise ModelConfigError("请求 runtimeProfile 与模型版本绑定不一致")
    defaults = binding.get("args", {})
    if not isinstance(defaults, dict):
        raise ModelConfigError("模型版本绑定 args 必须是对象")
    if "model_server" in raw or "args" in raw:
        selected = raw["model_server"] if "model_server" in raw else raw
        if not isinstance(selected, dict) or set(selected) - {"profile", "args"}:
            raise ModelConfigError("模型服务配置只允许 profile 和 args")
        remote_profile, args = selected.get("profile", ""), selected.get("args")
    elif "adapters" in raw:
        adapters = raw["adapters"]
        if not isinstance(adapters, dict) or not adapters:
            raise ModelConfigError("平台 adapters 必须是非空对象")
        remote_profile = profile or (next(iter(adapters)) if len(adapters) == 1 else "")
        block = adapters.get(remote_profile)
        if not isinstance(block, dict):
            raise ModelConfigError("平台配置包含多个适配器或缺少所选适配器，请明确 runtimeProfile")
        args = block.get("args")
        if isinstance(args, dict):
            args = {k: v for k, v in args.items() if k != "model_repo_root"}
    else:
        remote_profile = ""
        fields = binding.get("config_fields")
        if fields is None and profile == "openpi":
            names = ("policy_config_name", "asset_id", "which_arm", "eef_dof",
                     "execution_horizon", "arm_joint_dim", "end_effector_dim", "device")
            fields = {name: name for name in names if name in raw}
        if not isinstance(fields, dict) or not fields:
            raise ModelConfigError("无法解析平台模型配置；请为该模型和版本配置 config_fields 字段映射")
        args = {}
        for name, field in fields.items():
            if not isinstance(field, str) or not field or any(not part for part in field.split(".")):
                raise ModelConfigError("config_fields 必须映射到非空字段路径")
            value = raw
            for part in field.split("."):
                if not isinstance(value, dict) or part not in value:
                    raise ModelConfigError("平台模型配置缺少映射字段: " + field)
                value = value[part]
            args[name] = value
    if not isinstance(args, dict):
        raise ModelConfigError("平台模型 args 必须是对象")
    if remote_profile and profile and remote_profile != profile:
        raise ModelConfigError("平台模型 profile 与请求或本机版本绑定不一致")
    return validate_model_server_selection({"profile": remote_profile or profile, "args": {**defaults, **args}})


def validate_model_server_selection(value):
    if not isinstance(value, dict) or set(value) != {"profile", "args"}:
        raise ModelConfigError("平台 model_server 必须且只能包含 profile 和 args")
    profile, args = value["profile"], value["args"]
    if not isinstance(profile, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", profile):
        raise ModelConfigError("平台 model_server.profile 无效")
    if not isinstance(args, dict):
        raise ModelConfigError("平台 model_server.args 必须是对象")
    for key, arg in args.items():
        if (not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", key)
                or key in {"adapter", "host", "port", "api_token", "model_repo_root"}):
            raise ModelConfigError("平台模型参数不能指定服务入口或本机代码路径")
        if not (arg is None or type(arg) in (str, bool, int, float)):
            raise ModelConfigError("平台模型参数必须是标量")
        if isinstance(arg, float) and not math.isfinite(arg):
            raise ModelConfigError("平台模型参数不能是非有限数值")
        if isinstance(arg, str) and (len(arg) > 4096 or any(ord(c) < 32 for c in arg)):
            raise ModelConfigError("平台模型参数字符串无效")
    if profile == "openpi":
        if not isinstance(args.get("policy_config_name"), str) or not args["policy_config_name"].strip():
            raise ModelConfigError("平台 OpenPI 配置缺少 policy_config_name")
        if args.get("which_arm") not in ("left", "right", "both"):
            raise ModelConfigError("平台 OpenPI 配置必须明确 which_arm")
        if type(args.get("eef_dof")) is not int or args["eef_dof"] <= 0:
            raise ModelConfigError("平台 OpenPI 配置必须明确正整数 eef_dof")
    return copy.deepcopy(value)


def write_frozen_model_server_config(root, directory, request_profile, selected, model, effective):
    local = load_model_server_settings(root)
    if selected is None and local.get("selection_source") == "platform":
        raise ModelConfigError("平台 client 部署配置缺少 model_server，不能沿用本机模型参数")
    selected = validate_model_server_selection(selected) if selected is not None else None
    profile = selected["profile"] if selected else request_profile
    if request_profile and request_profile != profile:
        raise ModelConfigError("请求 runtimeProfile 与平台 model_server.profile 不一致")
    launcher = yaml.safe_load((Path(root) / "configs/server/launcher.yaml").read_text())
    if not profile or not isinstance(launcher, dict) or profile not in (launcher.get("adapters") or {}):
        raise ModelConfigError("client 模式必须选择 launcher.yaml 中的 runtimeProfile")
    block = copy.deepcopy(launcher["adapters"][profile])
    if selected:
        install_args = {k: v for k, v in block.get("args", {}).items() if k == "model_repo_root"}
        block["args"] = dict(install_args, **selected["args"])
        arm = getattr(getattr(effective, "env", None), "which_arm", None)
        if profile == "openpi" and arm is not None and block["args"]["which_arm"] != arm:
            raise ModelConfigError("平台模型 which_arm 与部署配置不一致")
    block.setdefault("args", {})["checkpoint"] = str(model)
    frozen = {"common": launcher.get("common", {}), "adapters": {profile: block}}
    if local.get("profile") == profile:
        if "env" in local:
            if not isinstance(local["env"], dict):
                raise ModelConfigError("本机模型 env 必须是对象")
            block["env"] = copy.deepcopy(local["env"])
        environment = local.get("environment", {})
        if (not isinstance(environment, dict) or any(
                not isinstance(k, str) or not k or "=" in k or "\x00" in k
                or not isinstance(v, str) or "\x00" in v for k, v in environment.items())):
            raise ModelConfigError("本机 environment 必须是字符串环境变量对象")
        frozen["record_environment"] = environment
    (directory / "launcher.yaml").write_text(yaml.safe_dump(frozen, allow_unicode=True))
    return profile
