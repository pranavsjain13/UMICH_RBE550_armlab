# ROB 550 Botlab Report - group 3

## Checkpoint 1

### Teach-And-Repeat

Video: https://drive.google.com/file/d/1F_DkhIZXKCSVanIfo5zCgXr0tdaaLNcB/view?usp=share_link
Joint States for Cycle Task:
![Joint States Graph](CP1.3_joint_states_graph.png)

### Intrinsics Calibration

Factory Calibration:
$$
\begin{bmatrix}
912.488 & 0.000 & 635.947 \\
0.000 & 912.590 & 375.476 \\
0.000 & 0.000 & 1.000
\end{bmatrix}
$$

Our Calibration 1:
$$
\begin{bmatrix}
994.697 & 0.000 & 599.459 \\
0.000 & 991.674 & 389.789 \\
0.000 & 0.000 & 1.000
\end{bmatrix}
$$

Our Calibration 2:
$$
\begin{bmatrix}
897.550 & 0.000 & 645.090 \\
0.000 & 893.461 & 412.239 \\
0.000 & 0.000 & 1.000
\end{bmatrix}
$$

Our Calibration 3:
$$
\begin{bmatrix}
917.047 & 0.000 & 627.582 \\
0.000 & 914.222 & 326.616 \\
0.000 & 0.000 & 1.000
\end{bmatrix}
$$

Our Calibration 4:
$$
\begin{bmatrix}
897.955 & 0.000 & 623.712 \\
0.000 & 901.148 & 361.360 \\
0.000 & 0.000 & 1.000
\end{bmatrix}
$$

Our Calibration 5:
$$
\begin{bmatrix}
931.448 & 0.000 & 596.244 \\
0.000 & 933.078 & 364.455 \\
0.000 & 0.000 & 1.000
\end{bmatrix}
$$

Average Calibration:
$$
\begin{bmatrix}
927.739 & 0.000 & 618.418 \\
0.000 & 926.717 & 370.892 \\
0.000 & 0.000 & 1.000
\end{bmatrix}
$$

(a) Both are very close. The factory calibration has focal lengths around 912 px, while the one we measured gives around 927 px. Principal points (cx, cy) also differ slightly. Overall they are consistent.

(b) Usually factory calibration is more precise.

(c) Errors might come from imperfect corner detection, lens distortion not fully corrected, noise, and so on. As stated in (a), the differences here are small (≈1–2% in focal length, ≈10–20 pixels in principal point)

### Extrinsic calibration

Extrinsic matrix:

$$
\begin{bmatrix}
\\
\\
\\
\end{bmatrix}
$$


## Checkpoint 2

## Checkpoint 3

## Checkpoint 4
