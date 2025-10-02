#!/usr/bin/env python3

"""!
Class to represent the camera.
"""
 
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor, MultiThreadedExecutor

import cv2
import time
import numpy as np
from PyQt5.QtGui import QImage
from PyQt5.QtCore import QThread, pyqtSignal, QTimer
from std_msgs.msg import String
from sensor_msgs.msg import Image, CameraInfo
from apriltag_msgs.msg import *
from cv_bridge import CvBridge, CvBridgeError

class Camera():
    """!
    @brief      This class describes a camera.
    """

    def __init__(self):
        """!
        @brief      Construcfalsets a new instance.
        """
        self.VideoFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.GridFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.DetectFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.TagImageFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.DepthFrameRaw = np.zeros((720,1280)).astype(np.uint16)
        """ Extra arrays for colormaping the depth image"""
        self.DepthFrameHSV = np.zeros((720,1280, 3)).astype(np.uint8)
        self.DepthFrameRGB = np.zeros((720,1280, 3)).astype(np.uint8)


        # mouse clicks & calibration variables
        self.camera_calibrated = False
        self.intrinsic_matrix = np.eye(3)
        self.extrinsic_matrix = np.eye(4)
        self.extrinsic_matrix_inv = np.eye(4)
        self.last_click = np.array([0, 0]) # This contains the last clicked position
        self.new_click = False # This is automatically set to True whenever a click is received. Set it to False yourself after processing a click
        self.rgb_click_points = np.zeros((5, 2), int)
        self.depth_click_points = np.zeros((5, 2), int)
        self.grid_x_points = np.arange(-450, 500, 50)
        self.grid_y_points = np.arange(-175, 525, 50)
        self.grid_points = np.array(np.meshgrid(self.grid_x_points, self.grid_y_points))
        self.tag_detections = np.array([])
        self.tag_locations = [[-250, -25], [250, -25], [250, 275], [-250, 275]]
        """ block info """
        self.block_contours = np.array([])
        self.block_detections = np.array([])

        self.loadCameraCalibration()
        self.homography = None

    def processVideoFrame(self):
        """!
        @brief      Process a video frame
        """
        cv2.drawContours(self.VideoFrame, self.block_contours, -1,
                         (255, 0, 255), 3)

    def ColorizeDepthFrame(self):
        """!
        @brief Converts frame to colormaped formats in HSV and RGB
        """
        self.DepthFrameHSV[..., 0] = self.DepthFrameRaw >> 1
        self.DepthFrameHSV[..., 1] = 0xFF
        self.DepthFrameHSV[..., 2] = 0x9F
        self.DepthFrameRGB = cv2.cvtColor(self.DepthFrameHSV,
                                          cv2.COLOR_HSV2RGB)

    def loadVideoFrame(self):
        """!
        @brief      Loads a video frame.
        """
        self.VideoFrame = cv2.cvtColor(
            cv2.imread("data/rgb_image.png", cv2.IMREAD_UNCHANGED),
            cv2.COLOR_BGR2RGB)

    def loadDepthFrame(self):
        """!
        @brief      Loads a depth frame.
        """
        self.DepthFrameRaw = cv2.imread("data/raw_depth.png",
                                        0).astype(np.uint16)

    def convertQtVideoFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.VideoFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None

    def convertQtGridFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.GridFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None
    def convertQtDetectFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.DetectFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None


    def convertQtDepthFrame(self):
        """!
       @brief      Converts colormaped depth frame to format suitable for Qt

       @return     QImage
       """
        try:
            img = QImage(self.DepthFrameRGB, self.DepthFrameRGB.shape[1],
                         self.DepthFrameRGB.shape[0], QImage.Format_RGB888)
            return img
        except:
            return None

    def convertQtTagImageFrame(self):
        """!
        @brief      Converts tag image frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.TagImageFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None

    def getAffineTransform(self, coord1, coord2):
        """!
        @brief      Find the affine matrix transform between 2 sets of corresponding coordinates.

        @param      coord1  Points in coordinate frame 1
        @param      coord2  Points in coordinate frame 2

        @return     Affine transform between coordinates.
        """
        pts1 = coord1[0:3].astype(np.float32)
        pts2 = coord2[0:3].astype(np.float32)
        print(cv2.getAffineTransform(pts1, pts2))
        return cv2.getAffineTransform(pts1, pts2)

    def loadCameraCalibration(self):
        """!
        @brief      Load camera intrinsic matrix from file.

                    TODO: use this to load in any calibration files you need to

        @param      file  The file
        """
        self.intrinsic_matrix = np.array([927.739446, 0 ,618.417519,
                                             0, 926.716809, 370.891777,
                                             0, 0, 1.0], dtype=np.float32).reshape((3, 3))
        if not self.camera_calibrated:
            self.extrinsic_matrix_inv = np.array([   1,  0.0000000,  0,    0,
                                                0.0000000,  -0.9848077, -0.1736482,  325,
                                                0,  0.1736482, -0.9848077, 990,
                                                0,          0,          0,          1      ], dtype=np.float32).reshape((4, 4))

            self.extrinsic_matrix = np.linalg.pinv(self.extrinsic_matrix_inv)
        
        self.intrinsic_matrix_inv = np.linalg.pinv(self.intrinsic_matrix)

    def coord_pixel_to_world(self, u, v, z):
        #offset = [-19, -8, -24]
        #offset[2] += (720 - u) * 0.01
        offset = [0, 0, 0]
        index = np.array([u, v, 1]).reshape((3,1))
        pos_camera = z * np.matmul(self.intrinsic_matrix_inv, index)
        temp_pos = np.array([pos_camera[0][0]+offset[0], pos_camera[1][0]+offset[1], pos_camera[2][0]+offset[2], 1]).reshape((4,1))
        world_pos = np.matmul(self.extrinsic_matrix_inv, temp_pos)
        return world_pos.flatten()[:3]


    def blockDetector(self):
        """!
        @brief      Detect blocks from rgb

                    TODO: Implement your block detector here. You will need to locate blocks in 3D space and put their XYZ
                    locations in self.block_detections
        """
        blockDetections = np.array([])
        colors = list((
            {'id': 'red', 'color': (19, 15, 110)},
            {'id': 'red', 'color': (46, 23, 183)},
            {'id': 'red', 'color': (62, 41, 134)},
            {'id': 'red', 'color': (64, 54, 187)},
            {'id': 'red', 'color': (52, 40, 86)},
            {'id': 'orange', 'color': (25, 80, 170)},
            {'id': 'orange', 'color': (63, 90, 209)},
            {'id': 'orange', 'color': (58, 75, 173)},
            {'id': 'orange', 'color': (23, 68, 150)},
            {'id': 'yellow', 'color': (30, 150, 200)},
            {'id': 'green', 'color': (89, 124, 48)}, 
            {'id': 'green', 'color': (118, 131, 83)},
            {'id': 'green', 'color': (74, 85, 25)},
            {'id': 'green', 'color': (48, 74, 33)},
            {'id': 'blue', 'color': (116, 83, 38)},
            {'id': 'blue', 'color': (110, 64, 2)},
            {'id': 'violet', 'color': (118, 70, 52)}, 
            {'id': 'violet', 'color': (100, 40, 80)}, 
            {'id': 'violet', 'color': (47, 35, 40)}, 
            {'id': 'violet', 'color': (72, 57, 65)}, 
        ))

        def get_color(data, contour, labels):
            mask = np.zeros(data.shape[:2], dtype="uint8")
            cv2.drawContours(mask, [contour], -1, 255, -1)
            # cv2.drawContours(data,[box],0,(200,200,200),2)
            mean = cv2.mean(data, mask=mask)[:3]
            # cv2.putText(self.VideoFrame, str(mean), (conX, conY), font, 0.5, (255,255,255), thickness=1)
            min_dist = (np.inf, None)
            for label in labels:
                d = np.linalg.norm(label["color"] - np.array(mean))
                if d < min_dist[0]:
                    min_dist = (d, label["id"])
            return min_dist[1] 


        if not self.camera_calibrated:
            print("Camera not calibrated. Block detecting unable to proceed.")
            return
        rgbImage = cv2.cvtColor(self.VideoFrame, cv2.COLOR_BGR2RGB)
        depthImage = self.DepthFrameRaw
        cnt_image = rgbImage.copy()

        u, v = np.meshgrid(np.arange(depthImage.shape[1]), np.arange(depthImage.shape[0]))  
        pixel_coords = np.stack([u, v, np.ones_like(u)], axis=0).reshape(3, -1)
        
        depths = depthImage.reshape(-1)  
        camera_points = np.linalg.inv(self.intrinsic_matrix) @ pixel_coords  
        camera_points *= depths  
        camera_projected_point = np.vstack([camera_points, np.ones((1, camera_points.shape[1]))])
        
        world_points = np.linalg.inv(self.extrinsic_matrix) @ camera_projected_point

        world_points = world_points[:3] / world_points[3]
        
        world_points = world_points.T.reshape(rgbImage.shape[0], rgbImage.shape[1], 3)
        depth_points = world_points[:, :, 2] 

        depth_points = cv2.warpPerspective(depth_points, self.homography, (rgbImage.shape[1], rgbImage.shape[0]))
        world_points = cv2.warpPerspective(world_points, self.homography, (rgbImage.shape[1], rgbImage.shape[0]))
        
        mask = np.zeros_like(depth_points, dtype=np.uint8)
        cv2.rectangle(mask, (119,0),(1147,713), 255, cv2.FILLED) # outer boundary
        cv2.rectangle(mask, (510,363),(720,713), 0, cv2.FILLED) # robo arm space

        contours, _ = cv2.findContours(cv2.bitwise_and(cv2.inRange(depth_points, -10, 160), mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        H, W = depth_points.shape
        FONT = cv2.FONT_HERSHEY_SIMPLEX

        for contour in contours:
            if contour.shape[0] < 3:
                continue
            pts = contour.reshape(-1, 2)
            pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)

            depth_values = depth_points[pts[:, 1], pts[:, 0]]
            if depth_values.size == 0:
                continue
            k = min(20, depth_values.size)
            z_ref = float(np.median(np.partition(depth_values, depth_values.size - k)[-k:]))

            M = cv2.moments(contour)
            if M["m00"] == 0:
                continue
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])

            circ_mask = np.zeros_like(depth_points, dtype=np.uint8)
            cv2.circle(circ_mask, (cX, cY), 10, 255, -1)
            local_vals = depth_points[circ_mask == 255]
            if local_vals.size > 0:
                k_loc = min(20, local_vals.size)
                z_loc = float(np.median(np.partition(local_vals, local_vals.size - k_loc)[-k_loc:]))
            else:
                z_loc = z_ref

            in_range = (depth_values >= (z_ref - 5.0)) & (depth_values <= z_ref + 1e-6)
            filt_pts = pts#[in_range]
            if filt_pts.shape[0] < 3:
                continue
            if not np.array_equal(filt_pts[0], filt_pts[-1]):
                filt_pts = np.vstack([filt_pts, filt_pts[0]])
            contour = filt_pts.reshape((-1, 1, 2)).astype(np.int32)

            cv2.drawContours(cnt_image, [contour], -1, (0, 255, 255), 1)

            (rcx, rcy), (w, h), theta = cv2.minAreaRect(contour)
            area = cv2.contourArea(contour)
            if area < 10:
                continue
            
            # if abs(w - h) / max(w, h) > 0.2:
            #     continue
            # rect_area = max(w * h, 1e-6)
            # if area / rect_area < 0.8:
            #     continue

            fill_mask = np.zeros_like(depth_points, dtype=np.uint8)
            cv2.drawContours(fill_mask, [contour], -1, 255, cv2.FILLED)
            region_vals = depth_points[fill_mask == 255]
            #if region_vals.size > 0:
            #    med_region = float(np.median(region_vals))
            #    if med_region / max(z_ref, 1e-6) < 0.95:
            #        continue

            xi, yi = int(round(rcx)), int(round(rcy))
            #if not (0 <= xi < W and 0 <= yi < H):
            #    continue
            world_xyz = world_points[yi, xi, :].astype(np.float32)
            world_xyz[2] = z_loc  


            color = get_color(rgbImage, contour, colors)

            cv2.putText(cnt_image, color, (cX - 30, cY + 40), FONT, 0.8, (0, 0, 0), 2)
            cv2.putText(cnt_image, f"{world_xyz[0]:.1f}, {world_xyz[1]:.1f}, {world_xyz[2]:.1f}, {theta:.1f}, {w*h:.1f}",
                        (cX - 30, cY - 20), FONT, 0.5, (255, 255, 255), 2)
            blockDetections = np.append(blockDetections, np.array([world_xyz[0], world_xyz[1], world_xyz[2], theta, w*h, color]))
            #theta : angle 
            #sizerect: w*h
        self.block_detections = blockDetections.reshape((blockDetections.shape[0]/6, 6))
        
        cnt_image = cv2.cvtColor(cnt_image, cv2.COLOR_RGB2BGR)
        self.DetectFrame = cnt_image
        pass

        def blockDetector_for_event(self):
            """!
            @brief      Detect blocks from rgb

                        TODO: Implement your block detector here. You will need to locate blocks in 3D space and put their XYZ
                        locations in self.block_detections
            """
            blockDetections = np.array([])
            colors = list((
                {'id': 'red', 'color': (19, 15, 110)},
                {'id': 'red', 'color': (46, 23, 183)},
                {'id': 'red', 'color': (62, 41, 134)},
                {'id': 'red', 'color': (64, 54, 187)},
                {'id': 'red', 'color': (52, 40, 86)},
                {'id': 'orange', 'color': (25, 80, 170)},
                {'id': 'orange', 'color': (63, 90, 209)},
                {'id': 'orange', 'color': (58, 75, 173)},
                {'id': 'orange', 'color': (23, 68, 150)},
                {'id': 'yellow', 'color': (30, 150, 200)},
                {'id': 'green', 'color': (89, 124, 48)}, 
                {'id': 'green', 'color': (118, 131, 83)},
                {'id': 'green', 'color': (74, 85, 25)},
                {'id': 'green', 'color': (48, 74, 33)},
                {'id': 'blue', 'color': (116, 83, 38)},
                {'id': 'blue', 'color': (110, 64, 2)},
                {'id': 'violet', 'color': (118, 70, 52)}, 
                {'id': 'violet', 'color': (100, 40, 80)}, 
                {'id': 'violet', 'color': (47, 35, 40)}, 
                {'id': 'violet', 'color': (72, 57, 65)}, 
            ))

            def get_color(data, contour, labels):
                mask = np.zeros(data.shape[:2], dtype="uint8")
                cv2.drawContours(mask, [contour], -1, 255, -1)
                # cv2.drawContours(data,[box],0,(200,200,200),2)
                mean = cv2.mean(data, mask=mask)[:3]
                # cv2.putText(self.VideoFrame, str(mean), (conX, conY), font, 0.5, (255,255,255), thickness=1)
                min_dist = (np.inf, None)
                for label in labels:
                    d = np.linalg.norm(label["color"] - np.array(mean))
                    if d < min_dist[0]:
                        min_dist = (d, label["id"])
                return min_dist[1] 


            if not self.camera_calibrated:
                print("Camera not calibrated. Block detecting unable to proceed.")
                return
            rgbImage = cv2.cvtColor(self.VideoFrame, cv2.COLOR_BGR2RGB)
            depthImage = self.DepthFrameRaw
            cnt_image = rgbImage.copy()

            u, v = np.meshgrid(np.arange(depthImage.shape[1]), np.arange(depthImage.shape[0]))  
            pixel_coords = np.stack([u, v, np.ones_like(u)], axis=0).reshape(3, -1)
            
            depths = depthImage.reshape(-1)  
            camera_points = np.linalg.inv(self.intrinsic_matrix) @ pixel_coords  
            camera_points *= depths  
            camera_projected_point = np.vstack([camera_points, np.ones((1, camera_points.shape[1]))])
            
            world_points = np.linalg.inv(self.extrinsic_matrix) @ camera_projected_point

            world_points = world_points[:3] / world_points[3]
            
            world_points = world_points.T.reshape(rgbImage.shape[0], rgbImage.shape[1], 3)
            depth_points = world_points[:, :, 2] 

            depth_points = cv2.warpPerspective(depth_points, self.homography, (rgbImage.shape[1], rgbImage.shape[0]))
            world_points = cv2.warpPerspective(world_points, self.homography, (rgbImage.shape[1], rgbImage.shape[0]))
            
            mask = np.zeros_like(depth_points, dtype=np.uint8)
            cv2.rectangle(mask, (119,0),(1147,713), 255, cv2.FILLED) # outer boundary
            cv2.rectangle(mask, (510,363),(720,713), 0, cv2.FILLED) # robo arm space

            contours, _ = cv2.findContours(cv2.bitwise_and(cv2.inRange(depth_points, -10, 160), mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            H, W = depth_points.shape
            FONT = cv2.FONT_HERSHEY_SIMPLEX

            for contour in contours:
                if contour.shape[0] < 3:
                    continue
                pts = contour.reshape(-1, 2)
                pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)

                depth_values = depth_points[pts[:, 1], pts[:, 0]]
                if depth_values.size == 0:
                    continue
                k = min(20, depth_values.size)
                z_ref = float(np.median(np.partition(depth_values, depth_values.size - k)[-k:]))

                M = cv2.moments(contour)
                if M["m00"] == 0:
                    continue
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])

                circ_mask = np.zeros_like(depth_points, dtype=np.uint8)
                cv2.circle(circ_mask, (cX, cY), 10, 255, -1)
                local_vals = depth_points[circ_mask == 255]
                if local_vals.size > 0:
                    k_loc = min(20, local_vals.size)
                    z_loc = float(np.median(np.partition(local_vals, local_vals.size - k_loc)[-k_loc:]))
                else:
                    z_loc = z_ref

                in_range = (depth_values >= (z_ref - 5.0)) & (depth_values <= z_ref + 1e-6)
                filt_pts = pts#[in_range]
                if filt_pts.shape[0] < 3:
                    continue
                if not np.array_equal(filt_pts[0], filt_pts[-1]):
                    filt_pts = np.vstack([filt_pts, filt_pts[0]])
                contour = filt_pts.reshape((-1, 1, 2)).astype(np.int32)

                cv2.drawContours(cnt_image, [contour], -1, (0, 255, 255), 1)

                (rcx, rcy), (w, h), theta = cv2.minAreaRect(contour)
                area = cv2.contourArea(contour)
                if area < 10:
                    continue
                
                # if abs(w - h) / max(w, h) > 0.2:
                #     continue
                # rect_area = max(w * h, 1e-6)
                # if area / rect_area < 0.8:
                #     continue

                fill_mask = np.zeros_like(depth_points, dtype=np.uint8)
                cv2.drawContours(fill_mask, [contour], -1, 255, cv2.FILLED)
                region_vals = depth_points[fill_mask == 255]
                #if region_vals.size > 0:
                #    med_region = float(np.median(region_vals))
                #    if med_region / max(z_ref, 1e-6) < 0.95:
                #        continue

                xi, yi = int(round(rcx)), int(round(rcy))
                #if not (0 <= xi < W and 0 <= yi < H):
                #    continue
                world_xyz = world_points[yi, xi, :].astype(np.float32)
                world_xyz[2] = z_loc  


                color = get_color(rgbImage, contour, colors)

                cv2.putText(cnt_image, color, (cX - 30, cY + 40), FONT, 0.8, (0, 0, 0), 2)
                cv2.putText(cnt_image, f"{world_xyz[0]:.1f}, {world_xyz[1]:.1f}, {world_xyz[2]:.1f}, {theta:.1f}, {w*h:.1f}",
                            (cX - 30, cY - 20), FONT, 0.5, (255, 255, 255), 2)
                blockDetections = np.append(blockDetections, np.array([world_xyz[0], world_xyz[1], world_xyz[2], theta, w*h, color]))
                #theta : angle 
                #sizerect: w*h
            self.block_detections = blockDetections.reshape((blockDetections.shape[0]/6, 6))
            
            #cnt_image = cv2.cvtColor(cnt_image, cv2.COLOR_RGB2BGR)
            pass


    def detectBlocksInDepthImage(self):
        """!
        @brief      Detect blocks from depth

                    TODO: Implement a blob detector to find blocks in the depth image
        """
        pass

    def projectGridInRGBImage(self):
        """!
        @brief      projects

                    TODO: Use the intrinsic and extrinsic matricies to project the gridpoints 
                    on the board into pixel coordinates. copy self.VideoFrame to self.GridFrame
                    and draw on self.GridFrame the grid intersection points from self.grid_points
                    (hint: use the cv2.circle function to draw circles on the image)
        """
        img = self.VideoFrame
        if img is None:
            self.GridFrame = None
            return
        modified = img.copy()

        if self.camera_calibrated == False:
            self.GridFrame = modified
            return

        K = self.intrinsic_matrix                       # 3x3
        ext = self.extrinsic_matrix                     # 3x4  [R|t]

        X, Y = np.meshgrid(self.grid_x_points, self.grid_y_points)
        grid_xy = np.stack([X.ravel(), Y.ravel()], axis=-1).astype(np.float64)    # (N,2)
        grid_xyz = np.concatenate([grid_xy, np.zeros((grid_xy.shape[0], 1), dtype=np.float64)], axis=1)  # (N,3)

        dist = None #TODO: should be added after?

        if dist is None:
            dist = np.zeros((5, 1), dtype=np.float64)

        # For cv2.projectPoints
        R = ext[:3, :3]
        t = ext[:3, 3].reshape(3, 1)
        
        rvec, _ = cv2.Rodrigues(R)
        tvec = t.astype(np.float32)

        proj, _ = cv2.projectPoints(grid_xyz, rvec, tvec, K, dist)  # (N,1,2)
        pts = proj.reshape(-1, 2)  # (N,2)

        H = self.homography
        if self.homography is not None:
            homog = np.concatenate([pts.astype(np.float64), np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)            # (N,3)
            warped = (H @ homog.T).T                                                   # (N,3)
            w = np.where(warped[:, 2] != 0, warped[:, 2], 1e-8).reshape(-1, 1)
            pts = (warped[:, :2] / w).astype(np.float32)                

        h, w = modified.shape[:2]
        mask = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        draw_pts = pts[mask]

        for x, y in draw_pts:
            cv2.circle(modified, (int(x), int(y)), 3, (0, 255, 0), thickness=-1)

        self.GridFrame = modified

     
    def drawTagsInRGBImage(self, msg):
        """
        @brief      Draw tags from the tag detection

                    TODO: Use the tag detections output, to draw the corners/center/tagID of
                    the apriltags on the copy of the RGB image. And output the video to self.TagImageFrame.
                    Message type can be found here: /opt/ros/humble/share/apriltag_msgs/msg

                    center of the tag: (detection.centre.x, detection.centre.y) they are floats
                    id of the tag: detection.id
        """
        modified_image = self.VideoFrame.copy()
        # Write your code here
        for det in msg.detections:
            tag_id = int(det.id)
            c = det.centre
        
            if c is not None:
                cx, cy = int(round(c.x)), int(round(c.y))
                # cv2.drawMarker(modified_image, (cx, cy), (0, 255, 0),
                #             markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2)
                cv2.circle(modified_image, (cx, cy), 3, (0, 255, 0), -1)
                cv2.putText(modified_image, f"ID:{tag_id}", (cx + 20, cy - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)

            corners = det.corners
            if len(corners) >= 4:
                pts = np.array([[int(round(p.x)), int(round(p.y))] for p in corners[:4]], dtype=np.int32)
                cv2.polylines(modified_image, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
                    
        self.TagImageFrame = modified_image

class ImageListener(Node):
    def __init__(self, topic, camera):
        super().__init__('image_listener')
        self.topic = topic
        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(Image, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, data.encoding)
        except CvBridgeError as e:
            print(e)
        self.camera.VideoFrame = cv_image
        # print(self.camera.homography)
        # print(self.camera.camera_calibrated)
        if self.camera.homography is None or not self.camera.camera_calibrated:
            return
        # print("homography")
        height, width = cv_image.shape[:2]
        transformed_image = cv2.warpPerspective(cv_image, self.camera.homography, (width, height))
        self.camera.VideoFrame = transformed_image

class TagDetectionListener(Node):
    def __init__(self, topic, camera):
        super().__init__('tag_detection_listener')
        self.topic = topic
        self.tag_sub = self.create_subscription(
            AprilTagDetectionArray,
            topic,
            self.callback,
            10
        )
        self.camera = camera

    def callback(self, msg):
        self.camera.tag_detections = msg
        if np.any(self.camera.VideoFrame != 0):
            self.camera.drawTagsInRGBImage(msg)


class CameraInfoListener(Node):
    def __init__(self, topic, camera):
        super().__init__('camera_info_listener')  
        self.topic = topic
        self.tag_sub = self.create_subscription(CameraInfo, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        self.camera.intrinsic_matrix = np.reshape(data.k, (3, 3))
        # print(self.camera.intrinsic_matrix)


class DepthListener(Node):
    def __init__(self, topic, camera):
        super().__init__('depth_listener')
        self.topic = topic
        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(Image, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        try:
            cv_depth = self.bridge.imgmsg_to_cv2(data, data.encoding)
            # cv_depth = cv2.rotate(cv_depth, cv2.ROTATE_180)
        except CvBridgeError as e:
            print(e)
        self.camera.DepthFrameRaw = cv_depth
        # self.camera.DepthFrameRaw = self.camera.DepthFrameRaw / 2
        self.camera.ColorizeDepthFrame()


class VideoThread(QThread):
    updateFrame = pyqtSignal(QImage, QImage, QImage, QImage, QImage)

    def __init__(self, camera, parent=None):
        QThread.__init__(self, parent=parent)
        self.camera = camera
        image_topic = "/camera/color/image_raw"
        depth_topic = "/camera/aligned_depth_to_color/image_raw"
        camera_info_topic = "/camera/color/camera_info"
        tag_detection_topic = "/detections"
        detection_topic = "/boxdetections"
        image_listener = ImageListener(image_topic, self.camera)
        depth_listener = DepthListener(depth_topic, self.camera)
        camera_info_listener = CameraInfoListener(camera_info_topic,
                                                  self.camera)
        tag_detection_listener = TagDetectionListener(tag_detection_topic,
                                                      self.camera)
        
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(image_listener)
        self.executor.add_node(depth_listener)
        self.executor.add_node(camera_info_listener)
        self.executor.add_node(tag_detection_listener)

    def run(self):
        if __name__ == '__main__':
            cv2.namedWindow("Image window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Depth window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Tag window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Grid window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Detech window", cv2.WINDOW_NORMAL)
            time.sleep(0.5)
        try:
            while rclpy.ok():
                start_time = time.time()
                rgb_frame = self.camera.convertQtVideoFrame()
                depth_frame = self.camera.convertQtDepthFrame()
                tag_frame = self.camera.convertQtTagImageFrame()
                self.camera.projectGridInRGBImage()
                grid_frame = self.camera.convertQtGridFrame()
                self.camera.blockDetector()
                detect_frame = self.camera.convertQtDetectFrame()
                if ((rgb_frame != None) & (depth_frame != None)):
                    self.updateFrame.emit(
                        rgb_frame, depth_frame, tag_frame, grid_frame, detect_frame)
                self.executor.spin_once() # comment this out when run this file alone.
                elapsed_time = time.time() - start_time
                sleep_time = max(0.03 - elapsed_time, 0)
                time.sleep(sleep_time)

                if __name__ == '__main__':
                    cv2.imshow(
                        "Image window",
                        cv2.cvtColor(self.camera.VideoFrame, cv2.COLOR_RGB2BGR))
                    cv2.imshow("Depth window", self.camera.DepthFrameRGB)
                    cv2.imshow(
                        "Tag window",
                        cv2.cvtColor(self.camera.TagImageFrame, cv2.COLOR_RGB2BGR))
                    cv2.imshow("Detect window",
                        cv2.cvtColor(self.camera.DetectFrame, cv2.COLOR_RGB2BGR))
                    cv2.imshow("Grid window",
                        cv2.cvtColor(self.camera.GridFrame, cv2.COLOR_RGB2BGR))
                    cv2.waitKey(3)
                    time.sleep(0.03)
        except KeyboardInterrupt:
            pass
        
        self.executor.shutdown()
        

def main(args=None):
    rclpy.init(args=args)
    try:
        camera = Camera()
        videoThread = VideoThread(camera)
        videoThread.start()
        try:
            videoThread.executor.spin()
        finally:
            videoThread.executor.shutdown()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()