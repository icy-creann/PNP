import cv2
import numpy as np
import glob

"""
设置寻找亚像素角点的参数
采用的停止准则是：达到最大迭代次数(30次);角点位置变化小于0.001(像素）
"""
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


"""
棋盘格的尺寸
代表棋盘格中每行和每列的角点数量（内角点数量）
"""
w = 9
h = 6


"""
世界坐标系中的棋盘格角点坐标
如()下所示，假设棋盘格放在 z=0 的平面上，角点间距为 1 个单位长度
(0,0,0), (1,0,0), (2,0,0), ..., (8,0,0)
去掉z坐标后，得到二维坐标
"""
objp = np.zeros((w*h,3), np.float32)
objp[:,:2] = np.mgrid[0:w,0:h].T.reshape(-1,2)
objp = objp * 24  # 假设每个格子的边长为 24mm


"""
存储所有图像的世界坐标系点和图像坐标系点
"""
objpoints = []  # 3D 点
imgpoints = []  # 2D 点
images = glob.glob('chessImg/*.jpg')  # 假设标定图像存放在 calib_images 文件夹中
cnt = 0
for frame in images:
    img = cv2.imread(frame)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 获取图像尺寸
    height, width = gray.shape[:2]

    # 寻找棋盘格角点
    ret, corners = cv2.findChessboardCorners(gray, (w,h), None)

    # 如果找到足够多的角点，则添加到列表中
    if ret == True:
        print("cnt:\t", cnt)
        cnt += 1
        corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
        imgpoints.append(corners2)
        objpoints.append(objp)
        # 在图像上绘制角点并显示
        cv2.drawChessboardCorners(img, (w,h), corners2, ret)
        cv2.namedWindow('img', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('img', 640, 480)
        cv2.imshow('img', img)
        cv2.waitKey(200)
        if cnt >= 100:
            # 成功找到100张图像的角点，跳出循环,计算太多会导致内存溢出
            break
    else:
        print(f"未找到角点的图像: {frame}")

cv2.destroyAllWindows()
print("正在计算相机参数...")
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, (width, height), None, None)

print("标定成功:", ret)
print("相机内参矩阵:\n", mtx)
print("畸变系数:\n", dist)
print("旋转向量:\n", rvecs)
print("平移向量:\n", tvecs)
newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (width, height), 0, (width, height))
print("新的相机内参矩阵:\n", newcameramtx)

