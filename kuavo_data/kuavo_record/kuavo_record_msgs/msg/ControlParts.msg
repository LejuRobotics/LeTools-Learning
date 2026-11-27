# 各部位在最近一条有效采集决策中的控制来源；待采集时所有部位均为 hold。
uint8 hold=0
uint8 model=1
uint8 manual=2

# 左臂及其末端共用一个状态。左臂未参与时为 hold，来源含 left_vr 或 left_blend 时为 manual，否则参与时为 model。
uint8 left_arm_hand
# 右臂及其末端共用一个状态。右臂未参与时为 hold，来源含 right_vr 或 right_blend 时为 manual，否则参与时为 model。
uint8 right_arm_hand
# 全身模式下至少一个下半身关节解锁时，腰部参与控制；其余情况为 hold。
# 腰部参与时默认为 model；启用腰部接管且来源含 waist_vr 或 waist_blend 时为 manual。
uint8 waist
# 当前发布器固定填 hold。
uint8 head
# 当前发布器固定填 hold，包括启用底盘移动的任务。
uint8 base
