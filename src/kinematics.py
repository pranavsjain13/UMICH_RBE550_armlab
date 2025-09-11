"""!
Implements Forward and Inverse kinematics with DH parametrs and product of exponentials

TODO: Here is where you will write all of your kinematics functions
There are some functions to start with, you may need to implement a few more
"""

import numpy as np
# expm is a matrix exponential function
from scipy.linalg import expm


def clamp(angle):
    """!
    @brief      Clamp angles between (-pi, pi]

    @param      angle  The angle

    @return     Clamped angle
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle <= -np.pi:
        angle += 2 * np.pi
    return angle


def FK_dh(dh_params, joint_angles, link):
    """!
    @brief      Get the 4x4 transformation matrix from link to world

                TODO: implement this function

                Calculate forward kinematics for rexarm using DH convention

                return a transformation matrix representing the pose of the desired link

                note: phi is the euler angle about the y-axis in the base frame

    @param      dh_params     The dh parameters as a 2D list each row represents a link and has the format [a, alpha, d,
                              theta]
    @param      joint_angles  The joint angles of the links
    @param      link          The link to transform from

    @return     a transformation matrix representing the pose of the desired link
    """
    pass


def get_transform_from_dh(a, alpha, d, theta):
    """!
    @brief      Gets the transformation matrix T from dh parameters.

    TODO: Find the T matrix from a row of a DH table

    @param      a      a meters
    @param      alpha  alpha radians
    @param      d      d meters
    @param      theta  theta radians

    @return     The 4x4 transformation matrix.
    """
    pass


def get_euler_angles_from_T(T):
    """!
    @brief      Gets the euler angles from a transformation matrix.

                TODO: Implement this function return the 3 Euler angles from a 4x4 transformation matrix T
                If you like, add an argument to specify the Euler angles used (xyx, zyz, etc.)

    @param      T     transformation matrix

    @return     The euler angles from T.
    """
    pass


def get_pose_from_T(T):
    """!
    @brief      Gets the pose from T.

                TODO: implement this function return the 6DOF pose vector from a 4x4 transformation matrix T

    @param      T     transformation matrix

    @return     The pose vector from T.
    """
    return [0, 0, 0, 0, 0, 0]

def hat_omega(omega: np.ndarray) -> np.ndarray:
    """Return [ω]^ for ω=(3,)."""
    wx, wy, wz = omega
    return np.array([[0, -wz,  wy],
                     [wz,  0, -wx],
                     [-wy, wx,  0]], dtype=float)

def exp_so3(omega: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues' formula for R = exp([ω]θ). Accepts ω not-necessarily unit; uses ||ω||."""
    wnorm = np.linalg.norm(omega)
    if wnorm < 1e-12:
        return np.eye(3)
    w = omega / wnorm
    th = theta * wnorm
    W = hat_omega(w)
    return np.eye(3) + np.sin(th) * W + (1 - np.cos(th)) * (W @ W)

def V_matrix(omega: np.ndarray, theta: float) -> np.ndarray:
    """
    Compute V(θ) so that p = V(θ) v for revolute twist.
    V(θ) = I*θ + (1 - cosθ)[ω] + (θ - sinθ)[ω]^2  (with unit ω; we scale if ω not unit)
    """
    wnorm = np.linalg.norm(omega)
    if wnorm < 1e-12:  # prismatic case will not use this path
        return theta * np.eye(3)
    w = omega / wnorm
    th = theta * wnorm
    W = hat_omega(w)
    return (np.eye(3) * th) + (1 - np.cos(th)) * W + (th - np.sin(th)) * (W @ W)

def exp_se3_from_twist(omega: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    """
    exp([S]θ) for S = (ω, v).
    - Revolute: ω != 0 -> R = exp([ω]θ), p = V(θ) v
    - Prismatic: ω = 0 -> R = I, p = v * θ
    """
    T = np.eye(4)
    
    R = exp_so3(omega, theta)
    p = V_matrix(omega, theta) @ v
    T[:3, :3] = R
    T[:3, 3] = p
    
    return T

def fkine_poe(M: np.ndarray, S_list: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    Forward kinematics: T(q) = (∏_i exp([S_i] q_i)) M
    S_list shape: (n, 6) with rows [ωx, ωy, ωz, vx, vy, vz]
    q shape: (n,)
    """
    assert M.shape == (4, 4)
    n = S_list.shape[0]
    assert S_list.shape == (n, 6)
    assert q.shape == (n,)

    T = np.eye(4)
    for i in range(n):
        omega = S_list[i, :3]
        v = S_list[i, 3:]
        T = T @ exp_se3_from_twist(omega, v, float(q[i]))
    return T @ M

def FK_pox(joint_angles, m_mat, s_lst):
    """!
    @brief      Get a  representing the pose of the desired link

                TODO: implement this function, Calculate forward kinematics for rexarm using product of exponential
                formulation return a 4x4 homogeneous matrix representing the pose of the desired link

    @param      joint_angles  The joint angles
                m_mat         The M matrix
                s_lst         List of screw vectors

    @return     a 4x4 homogeneous matrix representing the pose of the desired link
    """
    n = s_lst.shape[0]

    T = np.eye(4)

    for i in range(n):
        omega = s_lst[i, :3]
        v = s_lst[i, 3:]
        T = T @ exp_se3_from_twist(omega, v, float(joint_angles[i]))
    return T @ M


def to_s_matrix(w, v):
    """!
    @brief      Convert to s matrix.

    TODO: implement this function
    Find the [s] matrix for the POX method e^([s]*theta)

    @param      w     { parameter_description }
    @param      v     { parameter_description }

    @return     { description_of_the_return_value }
    """
    pass


def IK_geometric(dh_params, pose):
    """!
    @brief      Get all possible joint configs that produce the pose.

                TODO: Convert a desired end-effector pose vector as np.array to joint angles

    @param      dh_params  The dh parameters
    @param      pose       The desired pose vector as np.array 

    @return     All four possible joint configurations in a numpy array 4x4 where each row is one possible joint
                configuration
    """
    pass