# ROB 550 Botlab Report - group 3


## Checkpoint 1

1) Cycle Task: Teach your robot to cycle swapping blocks at locations (-100, 225) and (100, 225) through an intermediate location at (250,75). Coordinates are in mm, relative to the world frame. See the board diagram.

2) Report how many times you can cycle (if you can do 10, feel free to stop) and include a plot of joint angles over time for 1 cycle. Hint: Use ros2 bag to record the /rx200/joint_states topic and the rosbags python module to parse the recorded bag.

Optional: include a 3D plot of the end effector position by sending recorded joint angles through your FK equations.

![Joint States Graph](CP1.3_joint_states_graph.png)

Record your average intrinsic calibration after performing the checkerboard calibration 3-5 times. Compare it to the factory calibration.

Factory Calibration:
[   912.4883422851562,               0.0,   635.947021484375;
                  0.0, 912.5896606445312, 375.47601318359375;
                  0.0,               0.0,                 1.0]

Own Calibration 1:
[994.697450, 0.000000, 599.458879,
0.000000, 991.674226, 389.788610
0.000000, 0.000000, 1.000000
]

Own Calibration 2:
[897.550033, 0.000000, 645.090019
0.000000 893.461015 412.239458
0.000000 0.000000 1.000000
]


Own Calibration 3:
[917.046761 0.000000 627.582422
0.000000 914.221973 326.615997
0.000000 0.000000 1.000000]


Own Calibration 4:
[897.955355 0.000000 623.711993
0.000000 901.148385 361.359548
0.000000 0.000000 1.000000
]


Own Calibration 5:
[931.447633 0.000000 596.244280
0.000000 933.078448 364.455271
0.000000 0.000000 1.000000
]

Average Calibration:
[927.739446, 0 ,618.417519,
 0, 926.716809, 370.891777,
 0, 0, 1.0]

Question to consider:
1) How do the matrices compare?
2) Do you trust your own calibration or the factory calibration more?
3) What are the sources of error and how large are they?

Record your extrinsic matrix

## Checkpoint 2
## Checkpoint 3
## Checkpoint 4
