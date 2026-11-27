# Kuavo 模型辅助采集

`kuavo_record` 在 ROS Noetic 推理机上运行 DAgger 推理，录制 rosbag 和人工介入标注，并向端侧提供采集控制、状态查询和上传接口。默认由平台选择模型、采集配置和初始化轨迹。

以下命令均在 **LeTools-Learning 仓库根目录**执行。

## 安装与检查

部署需要完整仓库。先激活能运行真机推理脚本的 Python 环境。预检会检查 `rospy`、`yaml`、`std_msgs`、DAgger 决策消息和 `kuavo_humanoid_sdk` 的 `SetString` 服务。首次编译状态消息还需要 `catkin_make`、系统 Python 和 C/C++ 编译器。

```bash
bash kuavo_data/kuavo_record/deploy.sh --python "$(command -v python)" --check-only
```

预检通过后，使用同一解释器安装服务。安装需要 root 或 sudo 权限，默认启动服务并设置开机自启。

```bash
bash kuavo_data/kuavo_record/deploy.sh --python "$(command -v python)"
systemctl status kuavo-model-record.service --no-pager
journalctl -u kuavo-model-record.service -n 50 --no-pager
```

在新终端中激活同一 Python 环境，加载 ROS 和本包的消息，再查询接口。使用自定义 ROS 环境时，将第一行替换为部署时的环境脚本。

```bash
source /opt/ros/noetic/setup.bash
source kuavo_data/kuavo_record/record_msgs_ws/devel/setup.bash --extend
ros_network_exports=$(python kuavo_data/kuavo_record/core/ros_network.py) && eval "$ros_network_exports"
rosservice type /model_record/start
rosservice type /model_record/resources
rostopic type /model_record/status
```

前两条类型查询应返回 `kuavo_msgs/SetString`，最后一条应返回 `kuavo_record_msgs/ModelRecordStatus`。预检只检查部署依赖和路径，实际权重在准备模型时加载。

| 其他部署选项 | 用途 |
| --- | --- |
| `--build-only` | 强制构建状态消息后退出 |
| `--start` | 前台运行采集节点 |
| `--config PATH` | 指定本地模式的采集 YAML，路径须位于当前仓库内 |
| `--env-setup PATH` | 加载当前仓库内的环境脚本 |
| `--ros-setup PATH` | 指定 ROS 环境脚本，默认使用 `/opt/ros/noetic/setup.bash` |

启动脚本优先使用 `kuavo_master:11311`，主机名无法解析到 IPv4 时使用 `192.168.26.1:11311`。若 `ROS_IP` 和 `ROS_HOSTNAME` 均为空，脚本根据到 Master 的路由选择本机地址；若同时设置两者，值须一致。

## 平台采集

默认配置为 `selection_source: platform`。服务按本轮选择下载资源，并在缓存校验通过后复用。平台自动下载时无需填写手动导入脚本。[模式配置](model_server.yaml)

| 资源 | 下载字段 | 用法 |
| --- | --- | --- |
| 模型权重 | `modelUrl` | 解包后使用缓存中的权重。无法唯一识别权重时，由平台指定包内的 `modelEntry`。 |
| 配置文件 | `configUrl` | 独立的 YAML 或 JSON 缓存为 `deploy.yaml`。配置随模型包分发时，用 `deployConfigPath` 指定包内文件。 |
| 初始化 bag | `initBagUrl` | 选中轨迹时使用缓存中的 bag；未选时禁用本轮初始化轨迹。 |

**平台 YAML 有两种用途。** 如果包含 `env`、`inference` 等采集参数，服务使用平台采集配置。`configFormat: profile` 可合并基础配置，`full` 使用完整配置。`client` 策略还需提供含 `profile`、`args` 的 `model_server`。

如果 YAML 只包含模型服务参数（如 `adapters` 或 `profile` 与 `args`），机器人、手臂、末端和相机参数取自本机的 `deploy_config`。仓库默认模板使用真机 5W、双臂、强脑末端，全身控制关闭。`beta` 的通用模板默认关闭 `direct_to_wbc`，用于采集时请在实际采集 YAML 中设为 `true`，并核对机器人、相机和末端配置。[通用部署模板](../../configs/deploy/deploy.yaml) · [DAgger 配置说明](../../README_DAGGER.md)

模型服务的 `profile` 须存在于本机启动配置中。与本包配置的 `profile` 匹配时，服务使用其中的 `env` 和 `environment`。平台 OpenPI 模型须提供 `policy_config_name`、`which_arm` 和 `eef_dof`，手臂选择须与采集配置一致。[模型启动配置](../../configs/server/launcher.yaml)

### 一轮采集

端侧按资源协议 `resourceProtocol=2` 调用 ROS 服务。各服务类型均为 `kuavo_msgs/SetString`，请求的 `data` 是 JSON 对象字符串，响应字段为 `success`、`message`。

1. 调用 `/model_record/resources`，发送 `action: prepare` 和本轮的 `requestId`、`taskId`、`deviceSn`、`modelId`、`versionId`（也接受 `modelVersionId`）。需要初始化轨迹时可显式设置 `useInitBag: true`。
2. 使用相同的请求、任务和设备标识查询 `status`。若响应返回 `missing`，通过 `action: supply` 提交本轮的 `resourceToken` 和所缺资源的下载地址。托管模型服务在准备阶段启动。
3. 资源状态为 `ready`，且机器人已就位、运控和相机就绪后，调用 `/model_record/start`。沿用 `taskId`、`deviceSn`，将 `preparationId` 设为准备时的 `requestId`。启动采集不会执行 `go` 就位动作。启用两秒续期保护时，首次有效心跳后才开始录制和推理，续期超时会取消本轮。
4. 调用 `/model_record/stop` 停止并保存，或调用 `/model_record/cancel` 取消未保存的本轮。开始、停止和取消请求均可附带 `"_result_format": "json"` 获取结构化结果。下一轮准备使用新的 `requestId`。

权重、配置和轨迹分别使用 `modelHash`、`configHash`（别名 `modelConfigFileHash`）、`initBagHash` 标识。64 位十六进制标记按 SHA-256 校验，也可显式提供 `modelSha256`、`configSha256`、`initBagSha256`。服务按资源检查缓存：只更新配置时可复用原权重；缺少标记和摘要的资源会重新下载比较。

### 采集状态

| 话题 | 类型 | 用途 |
| --- | --- | --- |
| `/dagger/decision` | `kuavo_msgs/DaggerDecision` | 接收 `schema_version=4` 的决策，决策时刻取 `header.stamp` |
| `/model_record/heartbeat` | `std_msgs/String` | 接收端侧心跳 |
| `/model_record/status` | `kuavo_record_msgs/ModelRecordStatus` | 以 10 Hz 检查并发布有效状态 |

`current_state.state` 的 0、1、2 分别表示待采集、模型执行和人工介入。`control_parts` 的 0、1、2 分别表示保持、模型控制和人工控制，头部和底盘固定为保持。`takeover_count.count` 每轮清零，左臂、右臂和腰部各自从模型切换到人工时分别加一。[消息定义](kuavo_record_msgs/msg/ModelRecordStatus.msg)

录制中尚无有效决策、等待新策略或决策超过默认两秒有效期时，服务暂停发布状态。启动、保存、取消处理中及失败阶段也暂停发布。端侧可通过 `/model_record/artifacts` 查询生命周期。

## 录包、日志与上传

下列目录均位于 `kuavo_data/kuavo_record/` 下。

| 位置 | 内容 |
| --- | --- |
| `outputs/dagger/` | 按日期保存原始 bag。与 bag 同级的同名目录中存放 `metadata.json` 和 `interventions.jsonl`。 |
| `cache/` | 已校验的模型、配置和初始化轨迹 |
| `runtime/resources/`、`runtime/local_models/` | 平台或本机模型的运行配置，托管服务日志为 `server.log` |
| `log/`、`log/ros/` | 每轮推理日志和 ROS 日志 |
| `record_msgs_ws/`、`service_config.sh` | 本机编译的消息工作空间和部署保存的服务配置 |

保存时检查 bag 封包、文件大小及元数据。已保存的轮次仍可能标记为 `needs_review`。端侧通过 `/model_record/artifacts` 查询文件或分块读取原始 bag，通过 `/model_record/upload` 生成 `.c.bag` 预览并上传原始 bag、预览、元数据和介入标注。文件清单、上传版本、回执和端侧确认均匹配后才可清理。

## 手动导入平台缓存

### 使用 create_cache.py 导入

本地已有模型、配置或轨迹时，可用 [create_cache.py](scripts/create_cache.py) 导入。脚本读取最近一次平台选择，无需另建 `model-selection.json`。

1. **记录选择。** 在服务运行时，从平台选择目标模型版本、配置和所需轨迹，发起资源准备。核对 `kuavo_data/kuavo_record/runtime/platform_selection.json` 中的模型、版本和资源标识。记录生成后即可取消准备；如果已开始采集，先结束或取消本轮并等待清理完成。

2. **停止服务。** 前台部署在对应终端退出。systemd 部署执行：

   ```bash
   sudo systemctl stop kuavo-model-record.service
   ```

3. **填写本地文件。** 在脚本顶部设置以下变量。跳过的项填 `None`，至少填写一项。每个导入项须有与平台记录一致的资源标记或摘要。

   ```python
   MODEL_PATH = Path("/path/to/model.zip")
   CONFIG_PATH = Path("/path/to/model_config.yaml")
   BAG_PATH = Path("/path/to/init.bag")
   ```

   `MODEL_PATH` 可填模型 ZIP 或解压后的模型包根目录。导入目录时需为临时 ZIP 预留空间；平台指定 ZIP 的 SHA-256 时须使用原始 ZIP。`CONFIG_PATH` 填独立采集配置或模型服务参数文件，配置随包分发时填 `None`。`BAG_PATH` 填本轮选中的轨迹，未选轨迹时填 `None`。

4. **导入资源。** 在项目 Python 环境中执行：

   ```bash
   python kuavo_data/kuavo_record/scripts/create_cache.py
   ```

5. **恢复服务。** 看到“缓存已生成”后按原方式启动服务。systemd 部署执行以下命令，随后回到平台，使用相同的模型版本和资源标识重新发起准备。

   ```bash
   sudo systemctl start kuavo-model-record.service
   ```

也可用命令行代替第 3、4 步，按需传入 `--model`、`--config` 或 `--bag`。例如，只导入模型时执行：

```bash
python -m kuavo_data.kuavo_record.core.resource_cache \
  --selection kuavo_data/kuavo_record/runtime/platform_selection.json \
  --model /path/to/model.zip
```

## 本地模式

将 `model_server.yaml` 中的 `selection_source` 设为 `local`。首次部署默认读取 `configs/deploy/deploy.yaml`，再次部署沿用已保存的配置，可用 `--config` 指定已启用 `env.direct_to_wbc` 的采集 YAML。[模型服务配置](model_server.yaml)

- **本机托管模型**：设置 `enabled: true`。`deploy_config` 须与部署的 `--config` 指向同一份采集 YAML，策略为 `client`。`server_config` 指定本机模型启动配置，其中 `adapters.<profile>.args.checkpoint` 须指向实际权重。关闭托管后，使用 `client` 且未准备平台模型时，需单独启动模型服务。
- **本地采集配置搭配平台模型**：优先使用平台选中的轨迹。未选轨迹时，`local_init_bag` 可指定采集包内的非空 bag，默认指向包内的 `init.bag`。设为 `null` 禁用轨迹，删除该项则沿用采集 YAML。

## 5W 腰部接管

5W 双臂全身模式下，两侧手臂及末端共 16 维，加上四个下半身关节后状态为 20 维。启用腰部接管须至少解锁一个下半身关节。将以下片段合并到实际采集配置，并核对末端、相机、控制频率及模型维度。[DAgger 配置说明](../../README_DAGGER.md)

```yaml
env:
  inference_env: real
  platform_type: "5w"
  which_arm: both
  5w_wholebody: true
  5w_base_move: false
  5w_lowerlock: [0, 0, 0, 0]
inference:
  dagger_waist_on: true
```

## 更新与卸载

更新前从平台结束或取消采集，等待保存或清理完成，然后执行 `sudo systemctl stop kuavo-model-record.service`。同步源码后重新运行安装命令。

同一仓库内从旧目录 `kuavo_record/` 迁移时，安装脚本会核对旧服务的启动入口。确认归属且 unit 已处于 `inactive` 后，脚本备份并移除旧 unit，安装并启动新服务。替换失败时，终端会显示失败步骤和保留备份的位置。若同名服务属于其他仓库，须先在原仓库卸载。

卸载当前服务：

```bash
bash kuavo_data/kuavo_record/service.sh uninstall
```

卸载会停用服务并移除 unit 和 `service_config.sh`，保留录包、缓存和日志。迁移到其他推理机时，在目标机重新部署并构建消息，单独备份和传输需要保留的数据。
