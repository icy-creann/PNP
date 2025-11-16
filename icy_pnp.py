import cv2
import numpy as np
import matplotlib.pyplot as plt


class IcyPnP:
    def __init__(self, camera_matrix):
        print("IcyPnP init")
        #相机内参
        self.cx = camera_matrix[0, 2]
        self.cy = camera_matrix[1, 2]
        self.fx = camera_matrix[0, 0]
        self.fy = camera_matrix[1, 1]

        

    