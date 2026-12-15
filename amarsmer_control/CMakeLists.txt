cmake_minimum_required(VERSION 3.5)
project(amarsmer_control)

find_package(ament_cmake REQUIRED)

find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

install(PROGRAMS src/control_manager.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/simulation_interface.py
        DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS src/AI/AI_run_plasmar.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/AI/online_training_plasmar.py
        DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS src/AI/AI_run.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/AI/online_training.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/AI/backprop.py
        DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS src/MPC/mpc_control_plasmar.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/MPC/mpc_plasmar.py
        DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS src/MPC/mpc_control.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/MPC/mpc.py
        DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS src/MPC/planar_mpc_control.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/MPC/planar_mpc.py
        DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS src/PID/PID_control.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/PID/PID.py
        DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS src/_custom_libraries/path_publisher.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/_custom_libraries/path_generation.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/_custom_libraries/custom_functions.py
        DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS src/_OR_interaction/input_computation.py
        DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS src/_OR_interaction/comm.py
        DESTINATION lib/${PROJECT_NAME})

ament_python_install_package(${PROJECT_NAME})

ament_package()
