"""!
The state machine that implements the logic.
"""
from PyQt5.QtCore import QThread, Qt, pyqtSignal, pyqtSlot, QTimer
import time
import numpy as np
import rclpy
from rxarm import RXArm
import cv2
from kinematics import *

class StateMachine():
    """!
    @brief      This class describes self.camera.camera_calibrateda state machine.

                TODO: Add states and state functions to this class to implement all of the required logic for the armlab
    """

    def __init__(self, rxarm, camera):
        """!
        @brief      Constructs a new instance.

        @param      rxarm   The rxarm
        @param      planner  The planner
        @param      camera   The camera
        """
        self.rxarm = rxarm
        self.camera = camera
        self.status_message = "State: Idle"
        self.current_state = "idle"
        self.next_state = "idle"
        self.waypoints = [
            [-np.pi/2,       -0.5,      -0.3,          0.0,        0.0,     0.0],
            [0.75*-np.pi/2,   0.5,       0.3,     -np.pi/3,    np.pi/2,     0.0],
            [0.5*-np.pi/2,   -0.5,      -0.3,      np.pi/2,        0.0,     0.0],
            [0.25*-np.pi/2,   0.5,       0.3,     -np.pi/3,    np.pi/2,     0.0],
            [0.0,             0.0,       0.0,          0.0,        0.0,     0.0],
            [0.25*np.pi/2,   -0.5,      -0.3,          0.0,    np.pi/2,     0.0],
            [0.5*np.pi/2,     0.5,       0.3,     -np.pi/3,        0.0,     0.0],
            [0.75*np.pi/2,   -0.5,      -0.3,          0.0,    np.pi/2,     0.0],
            [np.pi/2,         0.5,       0.3,     -np.pi/3,        0.0,     0.0],
            [0.0,             0.0,       0.0,          0.0,        0.0,     0.0]]

        self.remap_pts = [ 
            [350, 540],  
            [900, 540],
            [900, 230], 
            [350, 230],
        ]

    def set_waypoints(self, waypoints):
        self.waypoints = waypoints
        print(waypoints)

    def set_waypoints(self, waypoints):
        self.waypoints = waypoints
        print(waypoints)

    def set_next_state(self, state):
        """!
        @brief      Sets the next state.

            This is in a different thread than run so we do nothing here and let run handle it on the next iteration.

        @param      state  a string representing the next state.
        """
        self.next_state = state

    def run(self):
        """!
        @brief      Run the logic for the next state

                    This is run in its own thread.

                    TODO: Add states and functions as needed.
        """

        # IMPORTANT: This function runs in a loop. If you make a new state, it will be run every iteration.
        #            The function (and the state functions within) will continuously be called until the state changes.

        if self.next_state == "initialize_rxarm":
            self.initialize_rxarm()

        if self.next_state == "idle":
            self.idle()

        if self.next_state == "estop":
            self.estop()

        if self.next_state == "execute":
            self.execute()

        if self.next_state == "calibrate":
            self.calibrate()

        if self.next_state == "detect":
            self.detect()

        if self.next_state == "manual":
            self.manual()
        
        if self.next_state == "pick":
            self.pick()

        if self.next_state == "place":
            self.place()

    """Functions run for each state"""

    def manual(self):
        """!
        @brief      Manually control the rxarm
        """
        self.status_message = "State: Manual - Use sliders to control arm"
        self.current_state = "manual"

    def idle(self):
        """!
        @brief      Do nothing
        """
        self.status_message = "State: Idle - Waiting for input"
        self.current_state = "idle"

    def estop(self):
        """!
        @brief      Emergency stop disable torque.
        """
        self.status_message = "EMERGENCY STOP - Check rxarm and restart program"
        self.current_state = "estop"
        self.rxarm.disable_torque()

    def execute(self):
        """!
        @brief      Go through all waypoints
        TODO: Implement this function to execute a waypoint plan
              Make sure you respect estop signal
        """
        self.status_message = "State: Execute - Executing motion plan"
        self.current_state = "execute"
        
        #self.rxarm = RXArm()
        self.rxarm.estop = False
        self.rxarm.enable_torque()
        for point in self.waypoints:
            self.rxarm.set_positions(point[:5])
            print("Going to position: ", point[:5])
            time.sleep(2)
            if self.next_state == "estop":
                break
        self.rxarm.sleep()
        if not self.next_state == "estop":
            self.next_state = "idle"

    def get_block_xyz_from_click(self, click_uvd):
        click_xyz = self.camera.coord_pixel_to_world(click_uvd[0], click_uvd[1], click_uvd[2]).flatten().tolist()
        return click_xyz

    def pick(self):
        self.status_message = "State: Pick - Click to pick"
        self.current_state = "pick"
        print("************Picking************")


        self.camera.new_click = False
        while not self.camera.new_click:
            time.sleep(0.1)
        
        self.camera.new_click = False
        pt = self.camera.last_click
        z = self.camera.DepthFrameRaw[pt[1]][pt[0]]
        click_uvd = np.append(pt, z)

        target_world_pos = self.get_block_xyz_from_click(click_uvd)

        #self.rxarm.go_to_home_pose(moving_time=2, accel_time=0.5, blocking=True)

        """
        pose1 = [100, 225, 30, 0]
        import copy
        angles1 = IK_geometric2(copy.deepcopy(self.rxarm.dh_params), pose1)
        reqAngles1 = np.array([angles1[0],angles1[1],angles1[2],angles1[3],angles1[4]])
        print("Moving to above pick position: ", reqAngles1)
        self.rxarm.set_positions(reqAngles1)
        """

        pose1 = [target_world_pos[0], target_world_pos[1], target_world_pos[2], np.pi/2]
        move_time = 3

        # IK GEOMETRIC 3
        # target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2]), (pose1[3]), 0])
        # target_angle = IK_geometric3(self.rxarm.dh_params, target_position)
        # self.rxarm.set_positions(target_angle)
        # time.sleep(move_time)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 50), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(move_time)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] - 15), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(move_time)
        self.rxarm.gripper.grasp()
        time.sleep(0.5)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 50), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(move_time)

        point = [0.0,       0.0,      0.0,          0.0,        0.0]
        self.rxarm.set_positions(point)
        time.sleep(move_time)
        
        if not self.next_state == "estop":
            self.next_state = "idle"

    def place(self):
        self.status_message = "State: Place - Click to place"
        self.current_state = "place"
        print("************Placing************")

        self.camera.new_click = False
        while not self.camera.new_click:
            time.sleep(0.1)
        
        self.camera.new_click = False
        pt = self.camera.last_click
        z = self.camera.DepthFrameRaw[pt[1]][pt[0]]
        click_uvd = np.append(pt, z)

        target_world_pos = self.get_block_xyz_from_click(click_uvd)

        pose1 = [target_world_pos[0], target_world_pos[1], target_world_pos[2], 0]
        move_time = 3

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 150), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(move_time)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 0), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(move_time)
        self.rxarm.gripper.release()
        time.sleep(0.5)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 150), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(move_time)

        point = [0.0,       0.0,      0.0,          0.0,        0.0]
        self.rxarm.set_positions(point)

        if not self.next_state == "estop":
            self.next_state = "idle"

    def calibrate(self):
        """!
        @brief      Gets the user input to perform the calibration
        """

        
        self.current_state = "calibrate"


        if len(self.camera.tag_detections.detections) < 4:
            self.next_state = "idle"
            self.camera.camera_calibrated = False
            print("Calibration failed: less than 4 tags detected.")
            return False

        detectionPoints = np.zeros((4, 3), dtype=np.float32)
        detectionPoints_xy = np.zeros((4, 2), dtype=np.float32)

        fx = self.camera.intrinsic_matrix[0, 0]
        fy = self.camera.intrinsic_matrix[1, 1]
        cx = self.camera.intrinsic_matrix[0, 2]
        cy = self.camera.intrinsic_matrix[1, 2]

        for detection in self.camera.tag_detections.detections:
            detectionPoints_xy[detection.id - 1, 0] = detection.centre.x
            detectionPoints_xy[detection.id - 1, 1] = detection.centre.y

            detectionPoints[detection.id - 1, 2] = self.camera.DepthFrameRaw[int(detectionPoints_xy[detection.id - 1, 1]), int(detectionPoints_xy[detection.id - 1, 0])]
            detectionPoints[detection.id - 1, 0] = (detectionPoints_xy[detection.id - 1, 0] - cx) / fx
            detectionPoints[detection.id - 1, 1] = (detectionPoints_xy[detection.id - 1, 1] - cy) / fy
             

        objectPoints = np.array(
            [[-250, -25, 0],
             [250, -25, 0], 
            [250, 275, 0],
            [-250, 275, 0]], dtype=np.float32)+0

        print("Detected points (2D): ", detectionPoints_xy)
        print("Detected points (2D+d): ", detectionPoints)
        print("Object points (3D): ", objectPoints)
        
        retval, rvec, tvec = cv2.solvePnP(objectPoints, detectionPoints_xy, self.camera.intrinsic_matrix, None)#, flags=cv2.SOLVEPNP_IPPE)
        rmat, _ = cv2.Rodrigues(rvec)
        tvec = tvec.astype(np.float32)

        theta = -np.arctan2(18, 670)
        Rot_x = np.array([[1, 0, 0],
                           [0, np.cos(theta), -np.sin(theta)],
                           [0, np.sin(theta), np.cos(theta)]])
        
        psi = np.arctan2(15, 670)
        Rot_y = np.array([[np.cos(psi), 0, np.sin(psi)],
                           [0, 1, 0],
                           [-np.sin(psi), 0, np.cos(psi)]])
        
        rmat = rmat @ Rot_x.T @ Rot_y.T
        extrinsic_temp = np.column_stack((rmat.astype(np.float32), tvec))    # 3x4
        extrinsic_pad  = np.array([0, 0, 0, 1], dtype=np.float32)
        self.camera.extrinsic_matrix = np.row_stack((extrinsic_temp, extrinsic_pad))  # 4x4
        self.camera.extrinsic_matrix_inv = np.linalg.pinv(self.camera.extrinsic_matrix)
        


        self.camera.camera_calibrated = True

        print("Extrinsic matrix: ", self.camera.extrinsic_matrix)

        remap_pts_np = np.array(self.remap_pts, dtype=np.float32)

        h, status = cv2.findHomography(detectionPoints_xy, remap_pts_np)
        self.camera.homography = h
        print("Homography matrix: ", h)

        self.next_state = "idle"
        self.status_message = "Calibration successed: Completed Calibration"

    """ TODO """
    def detect(self):
        """!
        @brief      Detect the blocks
        """
        time.sleep(1)

    def initialize_rxarm(self):
        """!
        @brief      Initializes the rxarm.
        """
        self.current_state = "initialize_rxarm"
        self.status_message = "RXArm Initialized!"
        if not self.rxarm.initialize():
            print('Failed to initialize the rxarm')
            self.status_message = "State: Failed to initialize the rxarm!"
            time.sleep(5)
        self.next_state = "idle"

    def set_gripper_angle(self):
        if self.rxarm.check_gripper_state():
            gripper_angle = 20
        elif not self.rxarm.check_gripper_state():
            gripper_angle = -60
        else:
            gripper_angle = 0
        return gripper_angle
class StateMachineThread(QThread):
    """!
    @brief      Runs the state machine
    """
    updateStatusMessage = pyqtSignal(str)
    
    def __init__(self, state_machine, parent=None):
        """!
        @brief      Constructs a new instance.

        @param      state_machine  The state machine
        @param      parent         The parent
        """
        QThread.__init__(self, parent=parent)
        self.sm=state_machine

    def run(self):
        """!
        @brief      Update the state machine at a set rate
        """
        while True:
            self.sm.run()
            self.updateStatusMessage.emit(self.sm.status_message)
            time.sleep(0.05)
