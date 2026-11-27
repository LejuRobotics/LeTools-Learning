# 采集服务对外发布的整体状态。
# idle、saved、canceled 阶段均发布 WAITING。
uint8 WAITING=0
# 录制中，最新有效决策的参与部位均由模型控制。
uint8 MODEL_RUNNING=1
# 录制中，最新有效决策中至少一侧参与手臂或腰部由人工控制。
uint8 HUMAN_INTERVENING=2

# 取以上三个常量之一。录制中尚无有效决策、正在等待新策略或决策已过期时，服务暂停发布整条状态消息。
# starting、saving、canceling 和 failed 阶段也暂停发布；接收端应通过生命周期接口判断这些阶段。
uint8 state
