"""Load the strongly typed DAgger ROS messages.

The official definitions belong in the shared ``kuavo_msgs`` package used by
KRC.  Repository-local specifications provide the same wire types while an
updated SDK is being deployed, following the existing SG100 adapter pattern.
"""

from functools import lru_cache
from importlib import import_module
from pathlib import Path


_MSG_DIR = Path(__file__).resolve().parents[1] / "msg"
_HEADER_TEXT = "uint32 seq\ntime stamp\nstring frame_id\n"
_SEPARATOR = "=" * 80 + "\n"
_EXPECTED_MD5 = {
    "kuavo_msgs/DaggerArmCandidate": "f172986a90f62d32791d9f28992663fa",
    "kuavo_msgs/DaggerWaistCandidate": "c901154ee9f9f9b3069cd0ab13e0515c",
    "kuavo_msgs/DaggerWaistConfig": "975e3a81dee84bb32f7c146ba60c09bd",
    "kuavo_msgs/DaggerDecision": "2a016b07426b3bca5a38d7a7eb217756",
}


def _definition(filename: str) -> str:
    return (_MSG_DIR / filename).read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _load_messages():
    for module_name in ("kuavo_humanoid_sdk.msg.kuavo_msgs.msg", "kuavo_msgs.msg"):
        try:
            module = import_module(module_name)
            classes = tuple(
                getattr(module, name)
                for name in (
                    "DaggerArmCandidate",
                    "DaggerWaistCandidate",
                    "DaggerWaistConfig",
                    "DaggerDecision",
                )
        )
        except (ImportError, AttributeError):
            continue
        for message_class in classes:
            expected = _EXPECTED_MD5[message_class._type]
            if message_class._md5sum != expected:
                raise RuntimeError(
                    f"{message_class._type} MD5 mismatch: expected {expected}, "
                    f"got {message_class._md5sum}"
                )
        return classes

    import genpy.dynamic

    arm_text = (
        _definition("DaggerArmCandidate.msg")
        + "\n"
        + _SEPARATOR
        + "MSG: std_msgs/Header\n"
        + _HEADER_TEXT
        + "\n"
        + _SEPARATOR
        + "MSG: kuavo_msgs/DaggerWaistCandidate\n"
        + _definition("DaggerWaistCandidate.msg")
    )
    arm_classes = genpy.dynamic.generate_dynamic(
        "kuavo_msgs/DaggerArmCandidate", arm_text
    )

    def generate_with_header(filename: str, ros_type: str):
        full_text = (
            _definition(filename)
            + "\n"
            + _SEPARATOR
            + "MSG: std_msgs/Header\n"
            + _HEADER_TEXT
        )
        return genpy.dynamic.generate_dynamic(ros_type, full_text)[ros_type]

    return (
        arm_classes["kuavo_msgs/DaggerArmCandidate"],
        arm_classes["kuavo_msgs/DaggerWaistCandidate"],
        generate_with_header("DaggerWaistConfig.msg", "kuavo_msgs/DaggerWaistConfig"),
        generate_with_header("DaggerDecision.msg", "kuavo_msgs/DaggerDecision"),
    )


(
    DaggerArmCandidate,
    DaggerWaistCandidate,
    DaggerWaistConfig,
    DaggerDecision,
) = _load_messages()

__all__ = [
    "DaggerArmCandidate",
    "DaggerWaistCandidate",
    "DaggerWaistConfig",
    "DaggerDecision",
]
