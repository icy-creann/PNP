# 简单的 PnP 解算例程
# 运行前: pip install opencv-python numpy

import cv2 as cv
import numpy as np

def make_camera(fx=800, fy=800, cx=320, cy=240):
    K = np.array([[fx, 0, cx],
                  [0, fy, cy],
                  [0,  0,  1]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)  # 假设无畸变
    return K, dist

def create_object_points():
    # 示例：一个 3x3 平面格点 (z=0)
    objp = []
    for y in range(3):
        for x in range(3):
            objp.append([x * 0.05, y * 0.05, 0.0])  # 单位：米
    return np.array(objp, dtype=np.float64)

def synthesize_image_points(obj_pts, K, rvec, tvec, noise_px=0.0):
    img_pts, _ = cv.projectPoints(obj_pts, rvec, tvec, K, None)
    img_pts = img_pts.reshape(-1, 2)
    if noise_px > 0:
        img_pts += np.random.randn(*img_pts.shape) * noise_px
    return img_pts

def solve_and_report(obj_pts, img_pts, K, dist):
    # 使用 ITERATIVE 求解
    ok, rvec, tvec = cv.solvePnP(obj_pts, img_pts, K, dist, flags=cv.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP 失败")
    # 重投影误差
    reproj, _ = cv.projectPoints(obj_pts, rvec, tvec, K, dist)
    reproj = reproj.reshape(-1, 2)
    err = np.linalg.norm(reproj - img_pts, axis=1)
    print("估计 rvec:", rvec.flatten())
    print("估计 tvec (m):", tvec.flatten())
    print("重投影误差 (像素) mean/std:", err.mean(), err.std())
    R_est, _ = cv.Rodrigues(rvec)
    return rvec, tvec, R_est

def main():
    K, dist = make_camera()
    obj_pts = create_object_points()

    # 设定一个真实的相机位姿（旋转向量和平移向量）
    # 这里把相机放在 z=0.7m，稍微转动一点
    true_rvec = np.array([[0.2], [0.1], [0.05]], dtype=np.float64)
    true_tvec = np.array([[0.0], [0.0], [0.7]], dtype=np.float64)

    img_pts = synthesize_image_points(obj_pts, K, true_rvec, true_tvec, noise_px=0.8)

    print("=== 使用 ITERATIVE 求解 ===")
    rvec, tvec, R_est = solve_and_report(obj_pts, img_pts, K, dist)

    # 比较真实值
    R_true, _ = cv.Rodrigues(true_rvec)
    print("真实 tvec:", true_tvec.flatten())
    # 计算位姿误差（平移和旋转角度差）
    trans_err = np.linalg.norm(tvec - true_tvec)
    R_diff = R_est @ R_true.T
    angle_diff = np.arccos(max(-1.0, min(1.0, (np.trace(R_diff) - 1) / 2)))
    print("平移误差 (m):", trans_err)
    print("旋转角度误差 (rad):", angle_diff)

    # 可选：将重投影点画到图像上并保存
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    reproj, _ = cv.projectPoints(obj_pts, rvec, tvec, K, dist)
    reproj = reproj.reshape(-1, 2).astype(int)
    for p in reproj:
        cv.circle(img, tuple(p), 4, (0, 0, 255), -1)
    for p in img_pts.astype(int):
        cv.circle(img, tuple(p), 3, (255, 0, 0), 1)
    cv.imwrite("pnp_result.png", img)
    print("已保存可视化结果 pnp_result.png（红：重投影，蓝：观测点）")

if __name__ == "__main__":
    main()