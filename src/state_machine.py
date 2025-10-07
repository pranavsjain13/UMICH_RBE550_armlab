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

        if self.next_state == "event1":
            self.event1()

        if self.next_state == "event2":
            self.event2()

        if self.next_state == "event3":
            self.event3()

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
        sleep_time = 3

        # # IK GEOMETRIC 3
        # target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2]), (pose1[3]), 0])
        # target_angle = IK_geometric3(self.rxarm.dh_params, target_position)
        # print("Target Position: ", target_position)
        # # while(True):
        # #     print("Target Angle: ", target_angle)
        # #     print("EE POSE: ", ee_pose) 
        # target_angle_deg = np.zeros(5)
        # for i in range(5):
        #     target_angle_deg[i] = target_angle[i] * 180.0 / np.pi
        # print("Target Angle: ", target_angle_deg)
        # self.rxarm.set_positions(target_angle)
        # time.sleep(sleep_time)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 50), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(sleep_time)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] - 15), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(sleep_time)
        self.rxarm.gripper.grasp()
        time.sleep(0.5)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 50), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(sleep_time)

        point = [0.0,       0.0,      0.0,          0.0,        0.0]
        self.rxarm.set_positions(point)
        time.sleep(sleep_time)
        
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
        sleep_time = 3

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 150), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(sleep_time)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 0), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(sleep_time)
        self.rxarm.gripper.release()
        time.sleep(0.5)

        target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 150), (pose1[3]), np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(sleep_time)

        point = [0.0,       0.0,      0.0,          0.0,        0.0]
        self.rxarm.set_positions(point)

        if not self.next_state == "estop":
            self.next_state = "idle"

    # def event1(self):#3 large blocks (R G and B), not stacked / large ones to the right of the arm in the negative half plane (negative y coordinates)
    #     self.status_message = "State: Event1 - Click to pick"
    #     self.current_state = "event1"
    #     print("************Event 1************")


    #     self.camera.blockDetector_for_event()
    #     print(self.camera.block_detections)
        
    #     point = [0.0,       0.0,      0.0,          0.0,        0.0]
    #     self.rxarm.set_positions(point)
    #     time.sleep(2)

    #     destination_points_small = [-300.0,       -70.0,      5.0,          0.0,        0.0]
    #     destination_points_large = [200.0,       -40.0,      10.0,          0.0,        0.0]
    #     drifting_index = 0

    #     #detection => world_xyz[0], world_xyz[1], world_xyz[2], theta, w*h, color
    #     for detection in self.camera.block_detections:
    #         print(detection)
    #         print(type(detection[4]))
    #         detection[0] = float(detection[0])
    #         detection[1] = float(detection[1])
    #         detection[2] = float(detection[2])
    #         detection[3] = float(detection[3])
    #         detection[4] = float(detection[4])

    #         drifting_index += 1
    #         if float(detection[4]) < 1000.0:
    #             destination_points_small[0] += drifting_index + 50
    #             destination_points_small[1] += drifting_index 
    #             destination_points = destination_points_small 
    #         else:
    #             destination_points_large[0] -= drifting_index - 50
    #             destination_points_large[1] += drifting_index 
    #             destination_points = destination_points_large
            
    #         #pose1 = [detection[0], detection[1], detection[2], np.pi/2]
    #         pose1 = [float(detection[0]), float(detection[1]), float(detection[2]), float(detection[3])]
    #         sleep_time = 2

    #         target_position = np.array([(pose1[0]+10), (pose1[1]), (pose1[2] + 50), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)

    #         target_position = np.array([(pose1[0]+10), (pose1[1]), (pose1[2] - 40), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)
    #         self.rxarm.gripper.grasp()
    #         time.sleep(0.5)

    #         target_position = np.array([(pose1[0]+10), (pose1[1]), (pose1[2] + 50), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)

    #         point = [0.0,       0.0,      0.0,          0.0,        0.0]
    #         self.rxarm.set_positions(point)
    #         time.sleep(sleep_time)
            
    #         pose1 = [destination_points[0], destination_points[1], destination_points[2], 0]
    #         sleep_time = 3

    #         target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 150), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)

    #         target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2]), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)
    #         self.rxarm.gripper.release()
    #         time.sleep(0.5)

    #         target_position = np.array([(pose1[0]), (pose1[1]), (pose1[2] + 150), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)

    #         point = [0.0,       0.0,      0.0,          0.0,        0.0]
    #         self.rxarm.set_positions(point)
    #         time.sleep(2)

    #     if not self.next_state == "estop":
    #         self.next_state = "idle"
    def get_color_priority(detection):
        color = detection[5]
        color_order = ["red", "orange", "yellow", "green", "blue", "violet"]
        return color_order.index(color)
    
    # def event1(self):#3 large blocks (R G and B), not stacked / large ones to the right of the arm in the negative half plane (negative y coordinates)
    #     self.status_message = "State: Event1 - Click to pick"
    #     self.current_state = "event1"
    #     print("************Event 1************")


    #     self.camera.blockDetector_for_event()
    #     print(self.camera.block_detections)
    #     color_order = ["red", "orange", "yellow", "green", "blue", "violet"]
    #     self.camera.block_detections = sorted(self.camera.block_detections, key=lambda detection: color_order.index(detection[5]))
        
    #     point = [0.0,       0.0,      0.0,          0.0,        0.0]
    #     self.rxarm.set_positions(point)
    #     time.sleep(2)

    #     destination_points_small = [-150.0,       -30.0,      5.0,          0.0,        0.0]
    #     destination_points_large = [150.0,       -30.0,      10.0,          0.0,        0.0]
    #     drifting_index_small = 0
    #     drifting_index_large = 0

    #     color_idx = ["red", "orange", "yellow", "green", "blue", "violet"]
    #     detections_by_color = {}
    #     for detection in self.camera.block_detections:
    #         color = detection[5]
    #         if color not in detections_by_color:
    #             detections_by_color[color] = []     
    #         detections_by_color[color].append(detection)

    #     #detection => world_xyz[0], world_xyz[1], world_xyz[2], theta, w*h, color
    #     for target_color in color_idx:
    #         print(f"Detections for color {target_color}:")
    #         for detection in detections_by_color.get(target_color, []):
    #             print(detection)
    #             print(type(detection[4]))
    #             detection[0] = float(detection[0])
    #             detection[1] = float(detection[1])
    #             detection[2] = float(detection[2])
    #             detection[3] = float(detection[3])
    #             detection[4] = float(detection[4])
                
    #             if float(detection[4]) < 1500.0:
    #                 destination_points_small[2] -= drifting_index_small * 35
    #                 destination_points = destination_points_small
    #                 drifting_index_small += 1
    #             else:
    #                 destination_points_large[2] += drifting_index_large * 35
    #                 destination_points = destination_points_large
    #                 drifting_index_large += 1

    #             x_offset = 20
    #             y_offset = -5
    #             #pose1 = [detection[0], detection[1], detection[2], np.pi/2]
    #             pose1 = [float(detection[0]), float(detection[1]), float(detection[2]), float(detection[3])]
    #             sleep_time = 2

    #             target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] + 50), (pose1[3]), np.pi/2])
    #             init_angle = self.rxarm.get_positions()
    #             target_angle = IK_numerical(target_position, init_angle[1:4])
    #             self.rxarm.set_positions(target_angle)
    #             time.sleep(sleep_time)

    #             target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] - 30), (pose1[3]), np.pi/2])
    #             init_angle = self.rxarm.get_positions()
    #             target_angle = IK_numerical(target_position, init_angle[1:4])
    #             self.rxarm.set_positions(target_angle)
    #             time.sleep(sleep_time)
    #             self.rxarm.gripper.grasp()
    #             time.sleep(0.5)

    #             target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] + 50), (pose1[3]), np.pi/2])
    #             init_angle = self.rxarm.get_positions()
    #             target_angle = IK_numerical(target_position, init_angle[1:4])
    #             self.rxarm.set_positions(target_angle)
    #             time.sleep(sleep_time)

    #             point = [0.0,       0.0,      0.0,          0.0,        0.0]
    #             self.rxarm.set_positions(point)
    #             time.sleep(sleep_time)
                
    #             pose1 = [destination_points[0], destination_points[1], destination_points[2], 0]
    #             sleep_time = 3

    #             target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] + 150), (pose1[3]), np.pi/2])
    #             init_angle = self.rxarm.get_positions()
    #             target_angle = IK_numerical(target_position, init_angle[1:4])
    #             self.rxarm.set_positions(target_angle)
    #             time.sleep(sleep_time)

    #             target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2]), (pose1[3]), np.pi/2])
    #             init_angle = self.rxarm.get_positions()
    #             target_angle = IK_numerical(target_position, init_angle[1:4])
    #             self.rxarm.set_positions(target_angle)
    #             time.sleep(sleep_time)
    #             self.rxarm.gripper.release()
    #             time.sleep(0.5)

    #             target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] + 150), (pose1[3]), np.pi/2])
    #             init_angle = self.rxarm.get_positions()
    #             target_angle = IK_numerical(target_position, init_angle[1:4])
    #             self.rxarm.set_positions(target_angle)
    #             time.sleep(sleep_time)

    #             point = [0.0,       0.0,      0.0,          0.0,        0.0]
    #             self.rxarm.set_positions(point)
    #             time.sleep(2)

    #         if not self.next_state == "estop":
    #             self.next_state = "idle"

    def event1(self):#3 large blocks (R G and B), not stacked / large ones to the right of the arm in the negative half plane (negative y coordinates)
        self.status_message = "State: Event1 - Click to pick"
        self.current_state = "event1"
        print("************Event 1************")


        self.camera.blockDetector_for_event()
        print(self.camera.block_detections)
        color_order = ["red", "orange", "yellow", "green", "blue", "violet"]
        self.camera.block_detections = sorted(self.camera.block_detections, key=lambda detection: color_order.index(detection[5]))
        
        point = [0.0,       0.0,      0.0,          0.0,        0.0]
        self.rxarm.set_positions(point)
        time.sleep(2)

        destination_points_small = [-130.0,       -10.0,      5.0,          0.0,        0.0]
        destination_points_large = [150.0,       -60.0,      10.0,          0.0,        0.0]
        drifting_index_small = 0
        drifting_index_large = 0

        color_idx = ["red", "orange", "yellow", "green", "blue", "violet"]
        detections_by_color = {}
        for detection in self.camera.block_detections:
            color = detection[5]
            if color not in detections_by_color:
                detections_by_color[color] = []     
            detections_by_color[color].append(detection)

        #detection => world_xyz[0], world_xyz[1], world_xyz[2], theta, w*h, color
        for target_color in color_idx:
            print(f"Detections for color {target_color}:")
            for detection in detections_by_color.get(target_color, []):
                print(detection)
                print(type(detection[4]))
                detection[0] = float(detection[0])
                detection[1] = float(detection[1])
                detection[2] = float(detection[2])
                detection[3] = float(detection[3])
                detection[4] = float(detection[4])
                
                if float(detection[4]) < 1500.0:
                    destination_points_small[2] += drifting_index_small * 15
                    destination_points = destination_points_small
                    drifting_index_small += 1
                else:
                    destination_points_large[2] += drifting_index_large * 30
                    destination_points = destination_points_large
                    drifting_index_large += 1

                # OFFSET
                x_offset_left = 20
                y_offset_left = -2
                x_offset_right = 25
                y_offset_right = -2
                if float(detection[0]) < 0:
                    x_offset = x_offset_left
                    y_offset = y_offset_left
                else:
                    x_offset = x_offset_right
                    y_offset = y_offset_right
                
                #pose1 = [detection[0], detection[1], detection[2], np.pi/2]
                pose1 = [float(detection[0]), float(detection[1]), float(detection[2]), float(detection[3])]
                sleep_time = 5

                target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] + 50), (pose1[3]), np.pi/2])
                init_angle = self.rxarm.get_positions()
                target_angle = IK_numerical(target_position, init_angle[1:4])
                self.rxarm.set_positions(target_angle)
                time.sleep(sleep_time)

                target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] - 30), (pose1[3]), np.pi/2])
                init_angle = self.rxarm.get_positions()
                target_angle = IK_numerical(target_position, init_angle[1:4])
                self.rxarm.set_positions(target_angle)
                time.sleep(sleep_time)
                self.rxarm.gripper.grasp()
                time.sleep(0.5)

                target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] + 50), (pose1[3]), np.pi/2])
                init_angle = self.rxarm.get_positions()
                target_angle = IK_numerical(target_position, init_angle[1:4])
                self.rxarm.set_positions(target_angle)
                time.sleep(sleep_time)

                point = [0.0,       0.0,      0.0,          0.0,        0.0]
                self.rxarm.set_positions(point)
                time.sleep(sleep_time)
                
                pose1 = [destination_points[0], destination_points[1], destination_points[2], 0]
                # sleep_time = 5

                target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] + 150), np.pi/2, np.pi/2])
                init_angle = self.rxarm.get_positions()
                target_angle = IK_numerical(target_position, init_angle[1:4])
                self.rxarm.set_positions(target_angle)
                time.sleep(sleep_time)

                target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2]), np.pi/2, np.pi/2])
                init_angle = self.rxarm.get_positions()
                target_angle = IK_numerical(target_position, init_angle[1:4])
                self.rxarm.set_positions(target_angle)
                time.sleep(sleep_time)
                self.rxarm.gripper.release()
                time.sleep(0.5)

                target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] + 150), np.pi/2, np.pi/2])
                init_angle = self.rxarm.get_positions()
                target_angle = IK_numerical(target_position, init_angle[1:4])
                self.rxarm.set_positions(target_angle)
                time.sleep(sleep_time)

                point = [0.0,       0.0,      0.0,          0.0,        0.0]
                self.rxarm.set_positions(point)
                time.sleep(2)

            if not self.next_state == "estop":
                self.next_state = "idle"

    # def event2(self):#Blocks will be placed in a specific configuration based on your selected level, and your team must arrange them in rainbow color order horizontally.
    #     self.status_message = "State: Event2 - Click to pick"
    #     self.current_state = "event2"
    #     print("************Event 2************")
    #     point = [0.0,       0.0,      0.0,          0.0,        0.0]
    #     self.rxarm.set_positions(point)
    #     time.sleep(2)

    #     self.camera.blockDetector_for_event()
    #     print(self.camera.block_detections)

    #     destination_1 = [-200.0,       170.0,      10.0,          0.0,        0.0]
    #     destination_2 = [-150.0,       170.0,      10.0,          0.0,        0.0]
    #     destination_3 = [-100.0,       170.0,      10.0,          0.0,        0.0]
    #     destination_4 = [-50.0,       170.0,      10.0,          0.0,        0.0]
    #     destination_5 = [0.0,       170.0,      10.0,          0.0,        0.0]

    #     # Create color-to-destination mapping for ROYGBV order
    #     color_destinations = {
    #         "red": destination_1,
    #         "orange": destination_2,
    #         "yellow": destination_3,
    #         "green": destination_4,
    #         "blue": destination_5,
    #     }

    #     for detection in self.camera.block_detections:
    #         #ROYGBV
    #         block_color = detection[5]
    #         destination_points = color_destinations[block_color]

    #         # PICK sequence
    #         pose1 = [float(detection[0]), float(detection[1]), float(detection[2]), float(detection[3])]
    #         sleep_time = 3

    #         # Move above the block
    #         target_position = np.array([(pose1[0]+10), (pose1[1]), (pose1[2] + 50), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)

    #         # Move down to the block
    #         target_position = np.array([(pose1[0] + 10), (pose1[1]), (pose1[2] - 40), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)
            
    #         # Grasp the block
    #         self.rxarm.gripper.grasp()
    #         time.sleep(0.5)

    #         # Move up with the block
    #         target_position = np.array([(pose1[0]+10), (pose1[1]), (pose1[2] + 50), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)

    #         # Go to home position
    #         point = [0.0, 0.0, 0.0, 0.0, 0.0]
    #         self.rxarm.set_positions(point)
    #         time.sleep(sleep_time)

    #         # PLACE sequence
    #         pose1 = [destination_points[0], destination_points[1], destination_points[2], 0]
    #         sleep_time = 2

    #         # Move above the destination
    #         target_position = np.array([(pose1[0]+10), (pose1[1]), (pose1[2] + 150), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)

    #         # Move down to place
    #         target_position = np.array([(pose1[0]+10), (pose1[1]), (pose1[2] + 0), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)
            
    #         # Release the block
    #         self.rxarm.gripper.release()
    #         time.sleep(0.5)

    #         # Move up after placing
    #         target_position = np.array([(pose1[0]+10), (pose1[1]), (pose1[2] + 150), (pose1[3]), np.pi/2])
    #         init_angle = self.rxarm.get_positions()
    #         target_angle = IK_numerical(target_position, init_angle[1:4])
    #         self.rxarm.set_positions(target_angle)
    #         time.sleep(sleep_time)

    #         # Return to home position
    #         point = [0.0, 0.0, 0.0, 0.0, 0.0]
    #         self.rxarm.set_positions(point)
    #         time.sleep(2)
            
    #         print(f"Placed {block_color} block at destination")

    #     if not self.next_state == "estop":
    #         self.next_state = "idle"

    def sweep(self):
        target_position = np.array([0, 0, 50, 0, np.pi/2])
        init_angle = self.rxarm.get_positions()
        target_angle = IK_numerical(target_position, init_angle[1:4])
        self.rxarm.set_positions(target_angle)
        time.sleep(5)




    def event2(self):#Blocks will be placed in a specific configuration based on your selected level, and your team must arrange them in rainbow color order horizontally.
        self.status_message = "State: Event2 - Click to pick"
        self.current_state = "event2"
        print("************Event 2************")
        self.camera.blockDetector_for_event()
        point = [0.0,       0.0,      0.0,          0.0,        0.0]
        self.rxarm.set_positions(point)
        time.sleep(2)

        
        color_order = ["red", "orange", "yellow", "green", "blue", "violet"]
        self.camera.block_detections = sorted(self.camera.block_detections, key=lambda detection: color_order.index(detection[5]))
        print(self.camera.block_detections)
        # destination_1 = [-200.0,       170.0,      10.0,          0.0,        0.0]
        # destination_2 = [-150.0,       170.0,      10.0,          0.0,        0.0]
        # destination_3 = [-100.0,       170.0,      10.0,          0.0,        0.0]
        # destination_4 = [-50.0,       170.0,      10.0,          0.0,        0.0]
        # destination_5 = [0.0,       170.0,      10.0,          0.0,        0.0]
        # destination_6 = [50.0,       170.0,      10.0,          0.0,        0.0]

        # Create color-to-destination mapping for ROYGBV order
        # color_destinations = {
        #     "red": destination_1,
        #     "orange": destination_2,
        #     "yellow": destination_3,
        #     "green": destination_4,
        #     "blue": destination_5,
        #     "violet": destination_6
        # }
        start_destination_large = [-200.0,       250.0,      10.0,          0.0,        0.0]
        start_destination_small = [-200.0,       180.0,      10.0,          0.0,        0.0]

        
        color_idx = ["red", "orange", "yellow", "green", "blue", "violet"]
        detections_by_color = {}
        for detection in self.camera.block_detections:
            #ROYGBV
            block_color = detection[5]
            # destination_points = color_destinations[block_color]
            color_idx = ["red", "orange", "yellow", "green", "blue", "violet"].index(block_color)
            if float(detection[4]) < 1500.0:
                destination_points = [start_destination_small[0] + color_idx * 45, start_destination_small[1], start_destination_small[2], 0.0, 0.0]
            else:
                destination_points = [start_destination_large[0] + color_idx * 50, start_destination_large[1], start_destination_large[2], 0.0, 0.0]

            # OFFSET
            x_offset_left = 20
            y_offset_left = -2
            x_offset_right = 25
            y_offset_right = -2
            if float(detection[0]) < 0:
                x_offset = x_offset_left
                y_offset = y_offset_left
            else:
                x_offset = x_offset_right
                y_offset = y_offset_right

            # PICK sequence
            pose1 = [float(detection[0]), float(detection[1]), float(detection[2]), float(detection[3])]
            sleep_time = 5

            # Move above the block
            target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (pose1[2] + 50), (pose1[3]), np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)

            # Move down to the block
            target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] - 40), (pose1[3]), np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)
            
            # Grasp the block
            self.rxarm.gripper.grasp()
            time.sleep(0.5)

            # Move up with the block
            target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (pose1[2] + 50), (pose1[3]), np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)

            # Go to home position
            point = [0.0, 0.0, 0.0, 0.0, 0.0]
            self.rxarm.set_positions(point)
            time.sleep(sleep_time)

            # PLACE sequence
            pose1 = [destination_points[0], destination_points[1], destination_points[2], 0]
            # sleep_time = 5

            # Move above the destination
            target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (pose1[2] + 150),  np.pi/2, np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)

            # Move down to place
            target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (pose1[2] + 0),  np.pi/2, np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)
            
            # Release the block
            self.rxarm.gripper.release()
            time.sleep(0.5)

            # Move up after placing
            target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (pose1[2] + 150),  np.pi/2, np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)

            # Return to home position
            point = [0.0, 0.0, 0.0, 0.0, 0.0]
            self.rxarm.set_positions(point)
            time.sleep(2)
            
            print(f"Placed {block_color} block at destination")

        if not self.next_state == "estop":
            self.next_state = "idle"

    def event3(self):#Stacking as many as possible 
        self.status_message = "State: Event3 - Click to pick"
        self.current_state = "event3"
        print("************Event 3************")
        
        self.camera.blockDetector_for_event()
        point = [0.0,       0.0,      0.0,          0.0,        0.0]
        self.rxarm.set_positions(point)
        time.sleep(2)

        
        print(self.camera.block_detections)

        # destination_1 = [200.0,       -25.0,      0.0,          0.0,        0.0]
        destination_1 = [325.0,       -25.0,      0.0,          0.0,        0.0]
        iter = 0
        for detection in self.camera.block_detections:
            destination_1[2] += 40
            pose1 = [float(detection[0]), float(detection[1]), float(detection[2]), float(detection[3])]
            sleep_time = 5
            
            # OFFSET
            x_offset_left = 20
            y_offset_left = -2
            x_offset_right = 20
            y_offset_right = -2
            if float(detection[0]) < 0:
                x_offset = x_offset_left
                y_offset = y_offset_left
            else:
                x_offset = x_offset_right
                y_offset = y_offset_right
            
            # z_offset = 5
            # iter = iter + 1
            # z_offset = z_offset * iter
            # Move above the block
            target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (pose1[2] + 50), (pose1[3]), np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)

            # Move down to the block
            target_position = np.array([(pose1[0] + x_offset), (pose1[1] + y_offset), (pose1[2] - 30), (pose1[3]), np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)
            
            # Grasp the block
            self.rxarm.gripper.grasp()
            time.sleep(2)
            
            # Move up with the block
            target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (pose1[2] + 50), pose1[3], np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)
            
            # # Move above the destination
            # target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (pose1[2] + 150), pose1[3], np.pi/2])
            # init_angle = self.rxarm.get_positions()
            # target_angle = IK_numerical(target_position, init_angle[1:4])
            # self.rxarm.set_positions(target_angle)
            # time.sleep(sleep_time)

            # Go to home position
            point = [0.0, 0.0, 0.0, 0.0, 0.0]
            self.rxarm.set_positions(point)
            time.sleep(sleep_time)
            
            
            # PLACE sequence
            pose1 = [destination_1[0], destination_1[1], destination_1[2], 0]
            # sleep_time = 5
            
            
            # Move above the destination
            target_position = np.array([(pose1[0]+30), (pose1[1]+y_offset), (pose1[2]),  np.pi/2, np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)
            
            
            # Move down to place
            target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (pose1[2] - 35),  np.pi/2, np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)

            # Release the block
            self.rxarm.gripper.release()
            time.sleep(2)
            
            # Move up after placing
            target_position = np.array([(pose1[0]+x_offset), (pose1[1]+y_offset), (500), np.pi/2, np.pi/2])
            init_angle = self.rxarm.get_positions()
            target_angle = IK_numerical(target_position, init_angle[1:4])
            self.rxarm.set_positions(target_angle)
            time.sleep(sleep_time)

            # Return to home position
            point = [0.0, 0.0, 0.0, 0.0, 0.0]
            self.rxarm.set_positions(point)
            time.sleep(2)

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

        theta = -np.arctan2(21, 670)
        Rot_x = np.array([[1, 0, 0],
                           [0, np.cos(theta), -np.sin(theta)],
                           [0, np.sin(theta), np.cos(theta)]])
        
        psi = np.arctan2(13, 670)
        Rot_y = np.array([[np.cos(psi), 0, np.sin(psi)],
                           [0, 1, 0],
                           [-np.sin(psi), 0, np.cos(psi)]])
        

        offset = [-15, 7, 25]

        #offset[2] += (720 - u) * 0.01 #7~0 should fixed in theta!

        offset[0] = -offset[0]
        offset[1] = -offset[1]
        offset[2] = -offset[2]

        rmat = rmat @ Rot_x.T @ Rot_y.T

        offset_vec = np.array(offset, dtype=np.float32).reshape(3, 1)
        offset_in_camera = rmat @ offset_vec
        tvec = tvec + offset_in_camera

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
