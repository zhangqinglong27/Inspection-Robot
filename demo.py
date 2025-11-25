import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO
import time
from math import sqrt, pi
from collections import deque

# ===================== 核心配置参数（完全保留原始值） =====================
YOLO_MODEL_PATH = 'best.pt'
CONF_THRESHOLD = 0.3
TARGET_CLASS_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
TARGET_CLASS_NAMES = ["0", "Uab", "Ubc", "Uca", "displa", "displa_m", "local_l", "local_r", "local", "rotsw_l", "rotsw_m", "rotsw_rq"]

# 相机配置
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_RATE = 30
SCREEN_CENTER = (FRAME_WIDTH // 2, FRAME_HEIGHT // 2)  # 屏幕中心坐标

# 边缘检测参数（固定阈值）
CANNY_LOW_THRESH = 60
CANNY_HIGH_THRESH = 180
MORPH_KERNEL_SIZE = (3, 3)

# 形状识别参数（原逻辑核心）
MIN_PANEL_AREA_PX = 800  
MAX_PANEL_EDGE_DIST = 30  
MIN_HANDLE_AREA_PX = 80   
MAX_HANDLE_AREA_PX = 1500  
MAX_HANDLE_OFFSET_PX = 20 

# 显示参数
PANEL_COLOR = (0, 255, 255)    # 面板边缘（黄）
HANDLE_COLOR = (0, 0, 255)     # 手柄轮廓（红）
HANDLE_RECT_COLOR = (255, 0, 255)  # 手柄外接矩形（紫）
HANDLE_CENTER_COLOR = (0, 255, 0)  # 手柄中心（绿）
EDGE_COLOR = (255, 255, 0)     # 原始边缘检测（青）
TEXT_COLOR = (255, 255, 255)   # 调试窗口文字（白）
MAIN_BOX_COLOR = (255, 0, 0)   # 主窗口开关框（蓝）
MAIN_TEXT_COLOR = (0, 255, 0)  # 主窗口开关类型文字（绿）

# ===================== 平滑处理配置 =====================
SMOOTH_WINDOW_SIZE = 5  # 滑动窗口大小（取最近5帧数据）
STABLE_THRESHOLD = 0.05  # 参数稳定阈值（变化≤5%视为稳定）
MIN_STABLE_FRAMES = 3    # 最小稳定帧数（连续3帧稳定才更新）

# 存储平滑数据的类（每个手柄对应一个）
class HandleSmoother:
    def __init__(self):
        # 滑动窗口：存储最近N帧的参数（宽度、长度、角度、中心坐标、矩形框）
        self.width_queue = deque(maxlen=SMOOTH_WINDOW_SIZE)
        self.length_queue = deque(maxlen=SMOOTH_WINDOW_SIZE)
        self.angle_queue = deque(maxlen=SMOOTH_WINDOW_SIZE)
        self.center_x_queue = deque(maxlen=SMOOTH_WINDOW_SIZE)
        self.center_y_queue = deque(maxlen=SMOOTH_WINDOW_SIZE)
        self.box_queue = deque(maxlen=SMOOTH_WINDOW_SIZE)  # 统一存储 (4,2) 的ndarray格式
        
        # 稳定状态标记
        self.stable_count = 0  # 连续稳定帧数
        self.last_smooth_params = None  # 上一次稳定的参数
    
    def _unify_box_format(self, box):
        """统一矩形框格式为 (4,2) 的numpy.ndarray（4个顶点，每个顶点(x,y)）"""
        if isinstance(box, tuple) and len(box) == 4:
            # 水平矩形 (x1,y1,x2,y2) → 转换为4个顶点
            x1, y1, x2, y2 = box
            return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        elif isinstance(box, np.ndarray) and box.shape == (4, 2):
            # 已是旋转矩形格式，直接返回
            return box.astype(np.int32)
        else:
            # 未知格式，返回默认值
            return np.zeros((4, 2), dtype=np.int32)
    
    def add_frame_data(self, current_params):
        """添加当前帧的手柄参数（统一矩形框格式）"""
        # 修复1：添加安全访问，避免shape为None或字段缺失时报错
        shape_data = current_params.get("shape", {})
        w = current_params.get("real_width", 0.0)
        l = current_params.get("real_length", 0.0)
        angle = current_params.get("angle", 0.0)
        cx = shape_data.get("center", (0, 0))[0] if shape_data else 0
        cy = shape_data.get("center", (0, 0))[1] if shape_data else 0
        box = shape_data.get("box", np.zeros((4, 2), dtype=np.int32)) if shape_data else np.zeros((4, 2), dtype=np.int32)
        
        # 统一矩形框格式后添加到队列
        unified_box = self._unify_box_format(box)
        
        self.width_queue.append(w)
        self.length_queue.append(l)
        self.angle_queue.append(angle)
        self.center_x_queue.append(cx)
        self.center_y_queue.append(cy)
        self.box_queue.append(unified_box)
    
    def is_stable(self, current_params):
        """判断当前参数是否与历史参数稳定（变化≤阈值）"""
        if not self.last_smooth_params:
            return False  # 无历史稳定参数，直接视为不稳定
        
        # 修复2：添加安全访问，避免字段缺失导致计算异常
        current_w = current_params.get("real_width", 0.0)
        current_l = current_params.get("real_length", 0.0)
        current_angle = current_params.get("angle", 0.0)
        last_w = self.last_smooth_params.get("real_width", 1e-3)
        last_l = self.last_smooth_params.get("real_length", 1e-3)
        last_angle = self.last_smooth_params.get("angle", 1e-3)
        
        # 计算当前参数与历史稳定参数的相对误差（避免除以0）
        w_err = abs(current_w - last_w) / max(last_w, 1e-3)
        l_err = abs(current_l - last_l) / max(last_l, 1e-3)
        angle_err = abs(current_angle - last_angle) / max(abs(last_angle), 1e-3)
        
        # 所有参数误差都≤阈值，视为稳定
        return w_err <= STABLE_THRESHOLD and l_err <= STABLE_THRESHOLD and angle_err <= STABLE_THRESHOLD
    
    def get_smooth_params(self, current_params):
        """获取平滑后的参数（滑动窗口均值）"""
        # 窗口数据不足时，直接返回当前参数
        if len(self.width_queue) < SMOOTH_WINDOW_SIZE:
            return current_params
        
        # 计算滑动窗口均值
        smooth_w = np.mean(self.width_queue)
        smooth_l = np.mean(self.length_queue)
        smooth_angle = np.mean(self.angle_queue)
        smooth_cx = int(np.mean(self.center_x_queue))
        smooth_cy = int(np.mean(self.center_y_queue))
        
        # 矩形框：将队列中的所有(4,2)数组拼接成(5,4,2)，按axis=0计算中位数
        box_array = np.array(self.box_queue)  # shape: (SMOOTH_WINDOW_SIZE, 4, 2)
        smooth_box = np.median(box_array, axis=0).astype(np.int32)  # shape: (4,2)
        
        # 构造平滑后的参数（修复3：安全访问shape字段）
        smooth_params = current_params.copy()
        if "shape" not in smooth_params:
            smooth_params["shape"] = {}
        smooth_params["real_width"] = smooth_w
        smooth_params["real_length"] = smooth_l
        smooth_params["angle"] = smooth_angle
        smooth_params["shape"]["center"] = (smooth_cx, smooth_cy)
        smooth_params["shape"]["box"] = smooth_box  # 存储为(4,2)的ndarray
        
        return smooth_params
    
    def update_stable_state(self, current_params):
        """更新稳定状态，返回最终显示的参数"""
        self.add_frame_data(current_params)
        
        # 判断是否稳定
        if self.is_stable(current_params):
            self.stable_count += 1
        else:
            self.stable_count = 0  # 不稳定，重置计数
        
        # 连续稳定帧数达到阈值，更新稳定参数并返回平滑结果
        if self.stable_count >= MIN_STABLE_FRAMES:
            self.last_smooth_params = self.get_smooth_params(current_params)
            return self.last_smooth_params
        # 未稳定时，返回上一次稳定参数（无则返回当前参数）
        elif self.last_smooth_params:
            return self.last_smooth_params
        else:
            return self.get_smooth_params(current_params)

# ===================== 工具函数 =====================
def calculate_real_size(px_size, distance_m, focal_length_px):
    if distance_m <= 0 or focal_length_px <= 0:
        return 0.0
    return (px_size * distance_m * 100) / focal_length_px

def calculate_real_area(px_area, distance_m, focal_length_px):
    if distance_m <= 0 or focal_length_px <= 0 or px_area <= 0:
        return 0.0
    length_ratio = (distance_m * 100) / focal_length_px
    return px_area * (length_ratio ** 2)

def get_closest_to_center_target(boxes):
    """获取最靠近屏幕中心的YOLO检测框"""
    if not boxes:
        return None, None
    
    closest_box = None
    closest_cls_name = None
    min_dist = float('inf')
    
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        cls_name = TARGET_CLASS_NAMES[TARGET_CLASS_IDS.index(cls_id)]
        # 计算检测框中心
        box_center = ((x1 + x2) // 2, (y1 + y2) // 2)
        # 计算到屏幕中心的欧氏距离
        dist = sqrt((box_center[0] - SCREEN_CENTER[0]) ** 2 + (box_center[1] - SCREEN_CENTER[1]) ** 2)
        
        if dist < min_dist:
            min_dist = dist
            closest_box = box
            closest_cls_name = cls_name
    
    return closest_box, closest_cls_name

# ===================== 原检测逻辑（核心保留） =====================
def fit_panel_shape(contour, edges):
    """原面板拟合逻辑"""
    area = cv2.contourArea(contour)
    x, y, w, h = cv2.boundingRect(contour)
    center = (x + w//2, y + h//2)
    
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box = np.intp(box)
    rect_center = (int(rect[0][0]), int(rect[0][1]))
    rect_width = min(rect[1][0], rect[1][1])
    rect_length = max(rect[1][0], rect[1][1])
    rect_area = rect_width * rect_length
    
    (circle_x, circle_y), radius = cv2.minEnclosingCircle(contour)
    circle_center = (int(circle_x), int(circle_y))
    circle_radius = int(radius)
    circle_area = pi * (radius ** 2) if radius > 0 else area
    
    rect_dist_sum = 0
    circle_dist_sum = 0
    valid_points = 0
    
    for i in range(len(contour)):
        px = int(contour[i][0][0])
        py = int(contour[i][0][1])
        if px < 0 or px >= edges.shape[1] or py < 0 or py >= edges.shape[0]:
            continue
        valid_points += 1
        rect_dist = cv2.pointPolygonTest(box, (px, py), True)
        rect_dist_sum += abs(rect_dist)
        circle_dist = abs(sqrt((px - circle_x)**2 + (py - circle_y)**2) - radius)
        circle_dist_sum += circle_dist
    
    if valid_points == 0:
        return None
    
    rect_avg_dist = rect_dist_sum / valid_points
    circle_avg_dist = circle_dist_sum / valid_points
    
    if rect_avg_dist < circle_avg_dist and rect_avg_dist < MAX_PANEL_EDGE_DIST:
        return {
            "type": "Rectangle",
            "center": rect_center,
            "width": rect_width,
            "length": rect_length,
            "area": area,
            "box": box,  # (4,2)的ndarray
            "contour": contour
        }
    elif circle_avg_dist < MAX_PANEL_EDGE_DIST:
        return {
            "type": "Circle",
            "center": circle_center,
            "radius": circle_radius,
            "area": area,
            "contour": contour
        }
    else:
        return None

def fit_handle_max_rect(contour):
    """原手柄拟合逻辑"""
    rect = cv2.minAreaRect(contour)
    (center_x, center_y), (width, height), angle = rect
    box = cv2.boxPoints(rect)
    box = np.intp(box)  # (4,2)的ndarray
    
    if width > height:
        width, height = height, width
        angle += 90
    
    rect_area = width * height
    return {
        "type": "Max Rectangle",
        "center": (int(center_x), int(center_y)),
        "width": width,
        "length": height,
        "angle": angle,
        "area": rect_area,
        "box": box,
        "contour": contour
    }

def extract_contour_features(contour, is_handle=False, edges=None):
    """原特征提取逻辑"""
    area = cv2.contourArea(contour)
    x, y, w, h = cv2.boundingRect(contour)
    center = (x + w//2, y + h//2)
    
    if is_handle:
        shape_fit = fit_handle_max_rect(contour)
    else:
        shape_fit = fit_panel_shape(contour, edges)
    
    max_dist = 0.0
    for point in contour:
        px, py = point[0]
        dist = sqrt((px - center[0]) ** 2 + (py - center[1]) ** 2)
        if dist > max_dist:
            max_dist = dist
    
    return {
        "contour": contour,
        "area": area,
        "bounding_rect": (x, y, w, h),
        "center": center,
        "max_dist_px": max_dist,
        "shape": shape_fit
    }

def detect_panel_and_handle_old(roi, target_depth, focal_length):
    """原检测逻辑"""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, CANNY_LOW_THRESH, CANNY_HIGH_THRESH)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    
    contours, hierarchy = cv2.findContours(edges.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = []
    for i in range(len(contours)):
        area = cv2.contourArea(contours[i])
        if area >= MIN_PANEL_AREA_PX or (area >= MIN_HANDLE_AREA_PX and area <= MAX_HANDLE_AREA_PX):
            valid_contours.append(contours[i])
    
    if not valid_contours:
        return None, None, edges
    
    contour_features = []
    for contour in valid_contours:
        area = cv2.contourArea(contour)
        is_handle = area < MIN_PANEL_AREA_PX
        feat = extract_contour_features(contour, is_handle=is_handle, edges=edges)
        contour_features.append(feat)
    contour_features.sort(key=lambda x: x["area"], reverse=True)
    
    panel_feat = None
    for feat in contour_features:
        if feat["area"] >= MIN_PANEL_AREA_PX and feat["shape"] is not None:
            panel_feat = feat
            break
    if not panel_feat:
        return None, None, edges
    
    remaining_contours = []
    for feat in contour_features:
        if feat["area"] < panel_feat["area"] and MIN_HANDLE_AREA_PX <= feat["area"] <= MAX_HANDLE_AREA_PX:
            remaining_contours.append(feat)
    
    handle_feat = None
    if remaining_contours:
        panel_center = panel_feat["shape"]["center"]
        for feat in remaining_contours:
            handle_center = feat["center"]
            offset_x = abs(handle_center[0] - panel_center[0])
            offset_y = abs(handle_center[1] - panel_center[1])
            if offset_x <= MAX_HANDLE_OFFSET_PX and offset_y <= MAX_HANDLE_OFFSET_PX:
                handle_feat = feat
                break
    
    handles_feat = []
    if handle_feat:
        handle_shape = handle_feat.get("shape", {})
        handle_width = handle_shape.get("width", 0.0)
        handle_length = handle_shape.get("length", 0.0)
        handle_area = handle_shape.get("area", 0.0)
        handle_angle = handle_shape.get("angle", 0.0)
        
        real_width = calculate_real_size(handle_width, target_depth, focal_length)
        real_length = calculate_real_size(handle_length, target_depth, focal_length)
        real_area = calculate_real_area(handle_area, target_depth, focal_length)
        
        handles_feat.append({
            **handle_feat,
            "real_width": real_width,
            "real_length": real_length,
            "real_area": real_area,
            "angle": handle_angle
        })
    
    panel_real_area = calculate_real_area(panel_feat["area"], target_depth, focal_length)
    panel_result = {
        **panel_feat,
        "real_area": panel_real_area
    }
    
    return panel_result, handles_feat, edges

# ===================== 主程序 =====================
def main():
    model = YOLO(YOLO_MODEL_PATH)
    
    # 相机初始化
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, FRAME_WIDTH, FRAME_HEIGHT, rs.format.bgr8, FRAME_RATE)
    align = rs.align(rs.stream.color)
    profile = pipeline.start(config)
    
    # 焦距获取
    color_intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
    focal_length = color_intrinsics.fx
    print(f"相机焦距: {focal_length:.1f} 像素")
    print("\n" + "="*60)
    print("系统功能：")
    print("1. 主画面：显示所有开关的蓝色框+绿色类型文字")
    print("2. 常驻调试窗口：中心目标彩色ROI + 原始边缘")
    print("操作说明：'q' - 退出")
    print("="*60 + "\n")
    
    # 创建调试窗口（常驻，适配2个图显示）
    cv2.namedWindow("Center ROI Debug", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Center ROI Debug", 800, 600)  # 宽度800，容纳2个400x300的图
    
    # 初始化平滑器（单个手柄）
    handle_smoother = HandleSmoother()
    
    prev_time = time.time()
    try:
        while True:
            # 获取帧数据
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            color_frame = aligned_frames.get_color_frame()
            
            if not color_frame:
                continue
            
            color_image = np.asanyarray(color_frame.get_data())
            annotated_frame = color_image.copy()  # 主画面（显示所有开关框+类型）
            debug_frame = np.zeros((600, 800, 3), dtype=np.uint8)  # 调试窗口背景（宽度800）
            
            # YOLO检测
            results = model(color_image, verbose=False)
            all_valid_boxes = []
            # 1. 主画面：绘制所有开关的框和类型
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    if conf >= CONF_THRESHOLD and cls_id in TARGET_CLASS_IDS:
                        all_valid_boxes.append(box)
                        # 绘制蓝色边界框
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), MAIN_BOX_COLOR, 2)
                        # 绘制绿色类型文字（框上方）
                        cls_name = TARGET_CLASS_NAMES[TARGET_CLASS_IDS.index(cls_id)]
                        cv2.putText(annotated_frame, cls_name, (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, MAIN_TEXT_COLOR, 2)
            
            # 2. 调试窗口：处理最靠近中心的目标
            closest_box, closest_cls_name = get_closest_to_center_target(all_valid_boxes)
            if closest_box:
                # 解析中心目标信息
                conf = float(closest_box.conf[0])
                x1, y1, x2, y2 = map(int, closest_box.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(FRAME_WIDTH-1, x2), min(FRAME_HEIGHT-1, y2)
                box_w, box_h = x2 - x1, y2 - y1
                
                # 提取ROI
                roi = color_image[y1:y2, x1:x2].copy()
                
                # 深度采样计算目标深度（仅用于尺寸计算，无深度判断）
                center_x, center_y = (x1+x2)//2, (y1+y2)//2
                sample_w = int(box_w * 0.5)
                sample_h = int(box_h * 0.5)
                cx1, cy1 = max(x1, center_x - sample_w//2), max(y1, center_y - sample_h//2)
                cx2, cy2 = min(x2, center_x + sample_w//2), min(y2, center_y + sample_h//2)
                
                # 生成采样点
                grid_size = int(np.sqrt(20))
                x_coords = np.linspace(cx1, cx2, grid_size, dtype=int)
                y_coords = np.linspace(cy1, cy2, grid_size, dtype=int)
                xx, yy = np.meshgrid(x_coords, y_coords)
                sample_coords = np.stack([xx.ravel(), yy.ravel()], axis=1)[:20]
                
                # 计算目标深度（仅用于尺寸换算，无深度筛选）
                target_depth = 0.3  # 假设默认距离，可根据实际场景调整
                
                # 调用检测逻辑
                panel, handles, edges = detect_panel_and_handle_old(roi, target_depth, focal_length)
                
                # 调试窗口：彩色ROI（叠加面板边缘+手柄矩形）
                debug_roi = roi.copy()  # 彩色ROI基础
                # 绘制面板边缘（黄色）
                if panel and panel["shape"] is not None:
                    if panel["shape"]["type"] == "Rectangle":
                        cv2.drawContours(debug_roi, [panel["shape"]["box"]], -1, PANEL_COLOR, 2)
                    else:
                        cv2.circle(debug_roi, panel["shape"]["center"], panel["shape"]["radius"], PANEL_COLOR, 2)
                
                # 手柄平滑处理+绘制（仅单个手柄）- 修复numpy数组布尔值判断错误
                smooth_handle = None
                if handles:
                    smooth_handle = handle_smoother.update_stable_state(handles[0])
                    # 修复：先判断shape存在，再直接取box（无需判断box的布尔值，因前面已统一格式）
                    handle_shape = smooth_handle.get("shape", {})
                    handle_box = handle_shape.get("box", np.zeros((4,2), dtype=np.int32))
                    # 直接判断box形状是否为(4,2)
                    if isinstance(handle_box, np.ndarray) and handle_box.shape == (4, 2):
                        cv2.drawContours(debug_roi, [handle_box], -1, HANDLE_RECT_COLOR, 2)
                    # 安全绘制轮廓和中心
                    handle_contour = handle_shape.get("contour", np.array([]))
                    if isinstance(handle_contour, np.ndarray) and len(handle_contour) > 0:
                        cv2.drawContours(debug_roi, [handle_contour], -1, HANDLE_COLOR, 1)
                    handle_center = handle_shape.get("center", (0,0))
                    cv2.circle(debug_roi, handle_center, 3, HANDLE_CENTER_COLOR, -1)
                
                # ---------------------- 调试窗口显示优化：2图并列 ----------------------
                # 1. 彩色ROI（400x300）
                roi_scaled = cv2.resize(debug_roi, (400, 300))
                # 2. 原始边缘图（转为彩色，400x300）
                edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
                edges_rgb[edges > 0] = EDGE_COLOR  # 原始边缘标为青色
                edges_scaled = cv2.resize(edges_rgb, (400, 300))
                
                # 上半部分：2图并列（彩色ROI + 原始边缘）
                debug_top = np.hstack([roi_scaled, edges_scaled])
                debug_frame[0:300, 0:800] = debug_top
                
                # 给2个图添加标题
                cv2.putText(debug_frame, "Color ROI", (150, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)
                cv2.putText(debug_frame, "Original Edges", (550, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)
                # -------------------------------------------------------------------
                
                # 调试窗口：下半部分（文字参数）
                info_y = 320
                line_height = 30
                # 基础信息
                cv2.putText(debug_frame, f"Center Switch Type: {closest_cls_name}", (20, info_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                info_y += line_height
                cv2.putText(debug_frame, f"Confidence: {conf:.2f}", (20, info_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                info_y += line_height
                cv2.putText(debug_frame, f"Logic: Old", (600, info_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                info_y += line_height
                
                # 面板信息（安全访问，避免shape为None）
                if panel and panel.get("shape") is not None:
                    panel_shape = panel["shape"]
                    cv2.putText(debug_frame, f"Panel Type: {panel_shape['type']}", (20, info_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                    info_y += line_height
                    if panel_shape["type"] == "Rectangle":
                        cv2.putText(debug_frame, f"Panel Size: W{panel_shape.get('width', 0):.0f}px x L{panel_shape.get('length', 0):.0f}px", (20, info_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                    else:
                        cv2.putText(debug_frame, f"Panel Radius: {panel_shape.get('radius', 0):.0f}px", (20, info_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                    info_y += line_height
                    cv2.putText(debug_frame, f"Panel Area: {panel.get('real_area', 0):.1f}cm²", (20, info_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                else:
                    cv2.putText(debug_frame, "Panel Type: Not Detected", (20, info_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                    info_y += line_height
                    cv2.putText(debug_frame, "Panel Area: N/A", (20, info_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                info_y += line_height
                
                # 平滑后的手柄信息（安全访问）
                if smooth_handle:
                    cv2.putText(debug_frame, f"Handle Count: 1 (Smoothed)", (20, info_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                    info_y += line_height
                    real_w = smooth_handle.get("real_width", 0.0)
                    real_l = smooth_handle.get("real_length", 0.0)
                    angle = smooth_handle.get("angle", 0.0)
                    cv2.putText(debug_frame, f"Handle: W{real_w:.1f}cm | L{real_l:.1f}cm | Angle{angle:.1f}°",
                                (20, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                    info_y += line_height
                else:
                    cv2.putText(debug_frame, "No Handle Detected", (20, info_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
                    info_y += line_height
            
            # 计算FPS（显示在调试窗口）
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time
            cv2.putText(debug_frame, f"FPS: {fps:.1f}", (680, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
            
            # 显示窗口
            cv2.imshow("Main Screen (All Switches)", annotated_frame)
            cv2.imshow("Center ROI Debug", debug_frame)
            
            # 按键退出
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    
    finally:
        print("\n系统关闭中...")
        pipeline.stop()
        cv2.destroyAllWindows()
        print("系统已完全关闭")

if __name__ == "__main__":
    main()