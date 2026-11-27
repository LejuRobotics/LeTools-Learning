cmake_minimum_required(VERSION 3.0.2)
project(kuavo_record_msgs)

find_package(catkin REQUIRED COMPONENTS message_generation)

add_message_files(FILES
  RecordState.msg
  TakeoverCount.msg
  ControlParts.msg
  ModelRecordStatus.msg
)

generate_messages()
catkin_package(CATKIN_DEPENDS message_runtime)
