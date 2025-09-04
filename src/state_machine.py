"""!
The state machine that implements the logic.
"""
from PyQt5.QtCore import QThread, Qt, pyqtSignal, pyqtSlot, QTimer
import time
import numpy as np
import rclpy
from rxarm import RXArm

class StateMachine():
    """!
    @brief      This class describes a state machine.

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
            self.rxarm.set_positions(point)
            print("Going to position: ", point)
            time.sleep(2)
            if self.next_state == "estop":
                break
        self.rxarm.sleep()
        if not self.next_state == "estop":
            self.next_state = "idle"


    def calibrate(self):
        """!
        @brief      Gets the user input to perform the calibration
        """

        self.current_state = "calibrate"

        if len(camera.tag_detections.detections) < 4:
            self.next_state = "idle"
            self.camera.isCalibrated = False
            print("Calibration failed: less than 4 tags detected.")
            return False


        detectionPoints = np.zeros((4, 3), dtype=np.float32)

        for detection in self.camera.tag_detections.detections:
            detectionPoints[detection.id[0] - 1, 0] = detection.pose.pose.pose.position.x * 1000
            detectionPoints[detection.id[0] - 1, 1] = detection.pose.pose.pose.position.y * 1000
            detectionPoints[detection.id[0] - 1, 2] = detection.pose.pose.pose.position.z * 1000

        imagePoints = np.matmul(self.camera.extrinsic_matrix, detectionPoints.T).T
        
        imagePoints = imagePoints[:, 0:2] / imagePoints[:, 2].reshape((4, 1))
        objectPoints = np.array([[-250, -25, 0], [250, -25, 0], [250, 275, 0], [-250, 275, 0]], dtype=float32)

        retval, rvec, tvec = cv2.solvePnP(objectPoints, imagePoints, self.camera.intrinsic_matrix, None)
        rmat, _ = cv2.Rodrigues(rvec)
        tvec = tvec.astype(np.float32)
        tvec = tvec + np.array([0, 0, -25], dtype=np.float32).reshape(3, 1)

        extrinsic_temp = np.column_stack((rmat.astype(np.float32), tvec))    # 3x4
        extrinsic_pad  = np.array([0, 0, 0, 1], dtype=np.float32)
        self.camera.extrinsic_matrix = np.row_stack((extrinsic_temp, extrinsic_pad))  # 4x4
        self.camera.extrinsic_matrix_inv = np.linalg.pinv(self.camera.extrinsic_matrix)
        
        self.camera.isCalibrated = True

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
