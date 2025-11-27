import cv2
import numpy as np
from icy_pnp import IcyPnP
import time

#定义相机内参和畸变参数和检测物体的3D尺寸
camera_matrix = np.array([[800, 0, 320],
                           [0, 800, 240],
                           [0,  0,  1]], dtype=np.float64)
dist = np.zeros(5, dtype=np.float64)  # 假设无畸变
obj_pts = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], dtype=np.float32)




def main():
    cap = cv2.VideoCapture(0)
    while True:
        # 记录开始时间
        start_time = time.time()


        ret,color_frame = cap.read()
        if not ret:
            continue

        # 创建IcyPnP对象
        PNP_master = IcyPnP(obj_pts, camera_matrix, dist)
        processed_frame = PNP_master.process(color_frame)
        cv2.imshow("Processed Frame", processed_frame)
        ret,rvec,tvec = PNP_master.solve_pnp()
        # 计算并打印处理时间
        end_time = time.time()
        processing_time = 1/(end_time - start_time)
        print(f"帧率: {processing_time:.4f}")
        if ret:
            print("旋转向量:\n", rvec)
            print("平移向量:\n", tvec)
        else:
            print("PnP求解失败")

if __name__ == "__main__":
    main()
