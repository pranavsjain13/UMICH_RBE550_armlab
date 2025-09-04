# ROB 550 Botlab Report - group 3

## Checkpoint 1

### Joint States for Cycle Task

![Joint States Graph](CP1.3_joint_states_graph.png)

### Calibration

Factory Calibration:
$$
\begin{bmatrix}
912.4883422851562 & 0.0               & 635.947021484375; \\
0.0               & 912.5896606445312 & 375.47601318359375 \\
0.0               &               0.0 &                 1.0
\end{bmatrix}
$$

Our Calibration 1:
$$
\begin{bmatrix}
994.697450 & 0.0        & 599.458879 \\
0.0        & 991.674226 & 389.788610 \\
0.0        & 0.0        & 1.0
\end{bmatrix}
$$

Our Calibration 2:
$$
\begin{bmatrix}
897.550033 & 0.0        & 645.090019 \\
0.0        & 893.461015 & 412.239458 \\
0.0        & 0.0        & 1.0
\end{bmatrix}
$$

Our Calibration 3:
$$
\begin{bmatrix}
917.046761 & 0.0        & 627.582422 \\
0.0        & 914.221973 & 326.615997 \\
0.0        & 0.0        & 1.0
\end{bmatrix}
$$

Our Calibration 4:
$$
\begin{bmatrix}
897.955355 & 0.0        & 623.711993 \\
0.0        & 901.148385 & 361.359548 \\
0.0        & 0.0        & 1.0
\end{bmatrix}
$$

Our Calibration 5:
$$
\begin{bmatrix}
931.447633 & 0.0        & 596.244280 \\
0.0        & 933.078448 & 364.455271 \\
0.0        & 0.0        & 1.0
\end{bmatrix}
$$

Average Calibration:
$$
\begin{bmatrix}
927.739446 & 0.0        & 618.417519 \\
0.0        & 926.716809 & 370.891777 \\
0.0        & 0.0        & 1.0
\end{bmatrix}
$$

(a) Both are very close. The factory calibration has focal lengths around 912 px, while the one we measured gives around 927 px. Principal points (cx, cy) also differ slightly. Overall they are consistent.

(b) Usually factory calibration is more precise.

(c) Errors might come from imperfect corner detection, lens distortion not fully corrected, noise, and so on. As stated in (a), the differences here are small (≈1–2% in focal length, ≈10–20 pixels in principal point)

### Extrinsic calibration

Extrinsic matrix:


## Checkpoint 2

## Checkpoint 3

## Checkpoint 4
