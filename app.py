import streamlit as st
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
import plotly.express as px
import tempfile
import urllib.request
import os

# إعدادات الصفحة
st.set_page_config(
    page_title="AI Biomechanics & Injury Prevention Coach",
    page_icon="🏃‍♂️",
    layout="wide"
)

# تنسيق CSS لتحسين المظهر
st.markdown("""
    <style>
    .main {background-color: #0e1117;}
    .metric-card {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #00d4ff;
    }
    </style>
""", unsafe_allow_html=True)

# تحميل موديل MediaPipe Pose Landmarker الرسمي تلقائياً
MODEL_PATH = "pose_landmarker_lite.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

@st.cache_resource
def load_pose_detector():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return vision.PoseLandmarker.create_from_options(options)

# نقاط الربط الأساسية للهيكل العظمي
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32)
]

def calculate_angle(a, b, c):
    """حساب الزاوية بالدرجات بين ثلاث نقاط (مفاصل)"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle
    return round(angle, 1)

def evaluate_form(exercise, knee_angle, hip_angle, elbow_angle):
    """تقييم وضعية الجسم وحساب نسبة خطر الإصابة"""
    risk_score = 15
    feedback = []

    if exercise == "Squat / Jumping (تحليل الركبة والحوض)":
        if knee_angle < 70:
            risk_score += 45
            feedback.append("⚠️ انثناء حاد جداً في الركبة (Deep Flexion) يزيد الضغط على الغضروف والرباط الصليبي.")
        elif 70 <= knee_angle <= 105:
            feedback.append("✅ زاوية الركبة مثالية لامتصاص الصدمات وتوليد القوة.")
        else:
            risk_score += 15
            feedback.append("ℹ️ انثناء الركبة محدود؛ حاول النزول بمركز الثقل لثبات أكبر.")

        if hip_angle < 60:
            risk_score += 30
            feedback.append("⚠️ ميل زائد للأمام في الجذع؛ يرفع خطر إجهاد أسفل الظهر.")
        else:
            feedback.append("✅ استقامة الظهر والحوض في وضع آمن.")

    elif exercise == "Running / Sprint (تحليل الجري والعدو)":
        if knee_angle < 135:
            risk_score += 25
            feedback.append("⚠️ زاوية هبوط الركبة منخفضة، قد تسبب إجهاد في وتر الرضفة (Patellar Tendon).")
        else:
            feedback.append("✅ زاوية ارتكاز الركبة ممتازة أثناء الجري.")

        if elbow_angle < 65 or elbow_angle > 120:
            risk_score += 15
            feedback.append("ℹ️ زاوية الذراعين تحتاج للضبط (المثالي حول 90 درجة) لتقليل مقاومة الهواء.")
        else:
            feedback.append("✅ حركة الذراعين متوازنة وتدعم تسارع الجسم.")

    elif exercise == "Football Kick / Shooting (تسديد الكرة)":
        if knee_angle < 90:
            feedback.append("✅ سحب ممتاز للساق قبل التسديد لتوليد أقصى طاقة حركية.")
        else:
            risk_score += 20
            feedback.append("ℹ️ زيادة انثناء الركبة قبل الركل سيزيد من قوة ودقة التسديدة.")

        if hip_angle < 110:
            risk_score += 25
            feedback.append("⚠️ انحناء الجذع زائد؛ حافظ على توازن الحوض لتجنب شد العضلة الضامة.")
        else:
            feedback.append("✅ توازن ممتاز للحوض أثناء المتابعة.")

    risk_score = min(risk_score, 95)
    return risk_score, feedback

def process_frame(image, detector, exercise):
    """معالجة صورة أو إطار فيديو واستخراج الزوايا"""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    results = detector.detect(mp_image)
    annotated_image = image.copy()

    metrics = None
    if results.pose_landmarks and len(results.pose_landmarks) > 0:
        landmarks = results.pose_landmarks[0]
        h, w, _ = image.shape

        # إحداثيات المفاصل (الجانب الأيسر: 11 الكتف، 13 الكوع، 15 الرسغ، 23 الحوض، 25 الركبة، 27 الكاحل)
        shoulder = [landmarks[11].x * w, landmarks[11].y * h]
        elbow = [landmarks[13].x * w, landmarks[13].y * h]
        wrist = [landmarks[15].x * w, landmarks[15].y * h]
        hip = [landmarks[23].x * w, landmarks[23].y * h]
        knee = [landmarks[25].x * w, landmarks[25].y * h]
        ankle = [landmarks[27].x * w, landmarks[27].y * h]

        knee_angle = calculate_angle(hip, knee, ankle)
        hip_angle = calculate_angle(shoulder, hip, knee)
        elbow_angle = calculate_angle(shoulder, elbow, wrist)

        risk_score, feedback = evaluate_form(exercise, knee_angle, hip_angle, elbow_angle)

        # رسم خطوط الهيكل العظمي
        for start_idx, end_idx in POSE_CONNECTIONS:
            pt1 = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
            pt2 = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
            cv2.line(annotated_image, pt1, pt2, (0, 212, 255), 3)

        # رسم نقاط المفاصل
        for idx in [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
            cx, cy = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
            cv2.circle(annotated_image, (cx, cy), 5, (255, 75, 75), -1)

        # كتابة الزوايا على الصورة
        cv2.putText(annotated_image, f"Knee: {knee_angle} deg", (int(knee[0]), int(knee[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, f"Hip: {hip_angle} deg", (int(hip[0]), int(hip[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 170), 2, cv2.LINE_AA)

        metrics = {
            "knee_angle": knee_angle,
            "hip_angle": hip_angle,
            "elbow_angle": elbow
