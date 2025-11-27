import cv2
import numpy as np
import matplotlib.pyplot as plt

"""
使用前需先获得相机的内参矩阵和畸变参数和检测物体的3D尺寸
先调用process函数检测物体的4个角点，再调用solve_pnp函数求解位姿
"""
class IcyPnP:
    def __init__(self, obj_pts, camera_matrix, dist):
        print("IcyPnP init")
        #相机内参
        self.camera_matrix = camera_matrix
        self.dist = dist
        self.obj_pts = obj_pts
        self.img_pts = None

    def process(self,frame):
        img = frame.copy()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_canny = cv2.Canny(gray, 50, 150)
        kernel = np.ones((5,5), np.uint8)
        img_canny = cv2.morphologyEx(img_canny, cv2.MORPH_CLOSE, kernel, iterations=3)
        #提取长方形的四个角点
        contours, _ = cv2.findContours(img_canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        img_pts = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:
                peri = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
                if len(approx) == 4:
                    img_pts.append(approx)
                    cv2.drawContours(img, [approx], -1, (0,255,0), 2)
                    for i in range(4):
                        cv2.putText(img, str(i), tuple(approx[i][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)
        self.img_pts = np.array([pt[0] for pt in img_pts[0]], dtype=np.float32) if img_pts else None
        return img

    def solve_pnp(self, flags=cv2.SOLVEPNP_ITERATIVE):
        if self.img_pts is None or len(self.img_pts) != len(self.obj_pts):
            return False, None, None
        # 使用OpenCV的solvePnP函数计算位姿
        ret, rvec, tvec = cv2.solvePnP(self.obj_pts, self.img_pts, self.camera_matrix, self.dist, flags=flags)
        return ret, rvec, tvec







if __name__ == "__main__":
    # 示例3D点和对应的2D图像点
    obj_pts = np.array([[-60,-60,0],[60,-60,0],[60,60,0],[-60,60,0]], dtype=np.float32)
    img_pts = np.array([[320,240],[400,240],[400,320],[320,320]], dtype=np.float32)

    camera_matrix = np.array([[387.283, 0, 323.176],
                    [0, 386.254, 240.113],
                    [0, 0, 1]])
    dist = np.array([-0.0548253,0.0644105,-0.00033454,-0.000269087,-0.0210212])

    PNP_master = IcyPnP(obj_pts, camera_matrix, dist)
    # PNP_master.process(frame)
    PNP_master.img_pts = img_pts
    ret,rvec,tvec = PNP_master.solve_pnp()

    print("旋转向量:\n", rvec)
    print("平移向量:\n", tvec)

