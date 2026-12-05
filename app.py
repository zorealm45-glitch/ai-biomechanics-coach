import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import plotly.express as px
import tempfile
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

# تهيئة MediaPipe Pose
import mediapipe as mp
from mediapipe.python.solutions import pose as mp_pose
from mediapipe.python.solutions import drawing_utils as mp_drawing
def calculate_angle(a, b, c):
    """حساب الزاوية بالدرجات بين ثلاث نقاط (مفاصل)"""
    a = np.array(a)  # المفصل الأول
    b = np.array(b)  # المفصل الأوسط (رأس الزاوية)
    c = np.array(c)  # المفصل الثالث

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle
    return round(angle, 1)

def evaluate_form(exercise, knee_angle, hip_angle, elbow_angle):
    """تقييم وضعية الجسم وحساب نسبة خطر الإصابة"""
    risk_score = 15  # النسبة الأساسية المنخفضة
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

def process_frame(image, pose_detector, exercise):
    """معالجة صورة أو إطار فيديو واستخراج الزوايا"""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose_detector.process(image_rgb)
    annotated_image = image.copy()

    metrics = None
    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        h, w, _ = image.shape

        # استخراج إحداثيات الجانب الأيسر (أو الأوضح)
        shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * w,
                    landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * h]
        elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x * w,
                 landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y * h]
        wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x * w,
                 landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y * h]
        hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x * w,
               landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y * h]
        knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x * w,
                landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y * h]
        ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x * w,
                 landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y * h]

        # حساب الزوايا
        knee_angle = calculate_angle(hip, knee, ankle)
        hip_angle = calculate_angle(shoulder, hip, knee)
        elbow_angle = calculate_angle(shoulder, elbow, wrist)

        risk_score, feedback = evaluate_form(exercise, knee_angle, hip_angle, elbow_angle)

        # رسم الهيكل العظمي على الصورة
        mp_drawing.draw_landmarks(
            annotated_image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 212, 255), thickness=3, circle_radius=4),
            mp_drawing.DrawingSpec(color=(255, 75, 75), thickness=2, circle_radius=2)
        )

        # كتابة الزوايا على الصورة
        cv2.putText(annotated_image, f"Knee: {knee_angle} deg", tuple(np.multiply(knee, [1, 1]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated_image, f"Hip: {hip_angle} deg", tuple(np.multiply(hip, [1, 1]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 170), 2, cv2.LINE_AA)

        metrics = {
            "knee_angle": knee_angle,
            "hip_angle": hip_angle,
            "elbow_angle": elbow_angle,
            "risk_score": risk_score,
            "feedback": feedback
        }

    return annotated_image, metrics

# ================= واجهة المستخدم =================
st.title("🏃‍♂️ AI Biomechanics & Injury Prevention Coach")
st.markdown("نظام ذكاء اصطناعي لتحليل الميكانيكا الحيوية لحركة الرياضيين، قياس زوايا المفاصل، والتنبؤ بمخاطر الإصابات.")

# القائمة الجانبية
with st.sidebar:
    st.header("⚙️ إعدادات التحليل")
    exercise_type = st.selectbox(
        "اختر نوع الحركة / التمرين:",
        [
            "Squat / Jumping (تحليل الركبة والحوض)",
            "Running / Sprint (تحليل الجري والعدو)",
            "Football Kick / Shooting (تسديد الكرة)"
        ]
    )
    input_mode = st.radio("نوع الملف المرفوع:", ["فيديو (MP4 / MOV)", "صورة (JPG / PNG)"])
    st.info("💡 نصيحة: للحصول على أدق قياس للزوايا، يُفضل أن يكون التصوير من الجانب (Side View) وبإضاءة واضحة.")

uploaded_file = st.file_uploader(
    "ارفع فيديو أو صورة للاعب أثناء الأداء",
    type=["mp4", "mov", "avi", "jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    if input_mode == "صورة (JPG / PNG)" and uploaded_file.type.startswith("image"):
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)

        with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
            processed_img, metrics = process_frame(img, pose, exercise_type)

        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.subheader("🎯 تحليل الهيكل العظمي (Pose Estimation)")
            st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB), use_container_width=True)

        with col2:
            st.subheader("📊 التقرير البيوميكانيكي")
            if metrics:
                m1, m2, m3 = st.columns(3)
                m1.metric("زاوية الركبة", f"{metrics['knee_angle']}°")
                m2.metric("زاوية الحوض", f"{metrics['hip_angle']}°")
                m3.metric("زاوية الكوع", f"{metrics['elbow_angle']}°")

                st.markdown("---")
                risk = metrics["risk_score"]
                st.subheader(f"مؤشر خطر الإصابة: {risk}%")
                st.progress(risk / 100)

                st.subheader("💡 التوصيات الفنية:")
                for item in metrics["feedback"]:
                    st.write(item)
            else:
                st.error("لم يتم التعرف على جسم اللاعب بوضوح. جرب صورة يظهر فيها الجسم بالكامل.")

    elif input_mode == "فيديو (MP4 / MOV)" and uploaded_file.type.startswith("video"):
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()
        history = []
        frame_idx = 0

        with st.spinner("جاري تحليل إطارات الفيديو واستخراج البيانات الحيوية..."):
            with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # معالجة إطار كل 3 إطارات لتسريع الأداء على السحابة
                    if frame_idx % 3 == 0:
                        processed_frame, metrics = process_frame(frame, pose, exercise_type)
                        stframe.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), use_container_width=True)

                        if metrics:
                            history.append({
                                "Frame": frame_idx,
                                "Knee Angle (°)": metrics["knee_angle"],
                                "Hip Angle (°)": metrics["hip_angle"],
                                "Elbow Angle (°)": metrics["elbow_angle"],
                                "Injury Risk (%)": metrics["risk_score"]
                            })
                            last_feedback = metrics["feedback"]
                    frame_idx += 1

        cap.release()
        os.remove(tfile.name)

        if history:
            df = pd.DataFrame(history)
            st.success("✅ اكتمل تحليل الفيديو بنجاح!")

            # ملخص الأرقام
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("متوسط زاوية الركبة", f"{round(df['Knee Angle (°)'].mean(), 1)}°")
            c2.metric("متوسط زاوية الحوض", f"{round(df['Hip Angle (°)'].mean(), 1)}°")
            c3.metric("أقصى زاوية ركبة", f"{df['Knee Angle (°)'].max()}°")
            avg_risk = round(df["Injury Risk (%)"].mean(), 1)
            c4.metric("متوسط خطر الإصابة", f"{avg_risk}%")

            # رسم بياني لتغير الزوايا مع الوقت
            st.subheader("📈 منحنى تغير زوايا المفاصل أثناء الحركة")
            fig = px.line(
                df,
                x="Frame",
                y=["Knee Angle (°)", "Hip Angle (°)", "Elbow Angle (°)"],
                labels={"value": "الزاوية (درجة)", "Frame": "تسلسل الحركة (Frame)", "variable": "المفصل"},
                template="plotly_dark"
            )
            st.plotly_chart(fig, use_container_width=True)

            # التوصيات النهائية وتحميل التقرير
            st.subheader("📋 التقييم الفني والتوصيات")
            for fb in last_feedback:
                st.write(fb)

            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 تحميل بيانات التحليل (CSV Report)",
                data=csv,
                file_name="biomechanics_analysis_report.csv",
                mime="text/csv"
            )
        else:
            st.warning("لم يتم اكتشاف حركة واضحة في الفيديو، تأكد من ظهور اللاعب بالكامل في الكادر.")
    else:
        st.warning("⚠️ تأكد من تطابق نوع الملف المرفوع مع الاختيار في القائمة الجانبية (صورة أو فيديو).")
else:
    st.markdown("""
    ### 🚀 كيف يعمل التطبيق؟
    1. اختر **نوع التمرين** من القائمة الجانبية.
    2. ارفع **صورة أو فيديو قصير** للاعب أثناء التمرين.
    3. يقوم الذكاء الاصطناعي برسم **33 نقطة مفصلية (Landmarks)** وحساب الزوايا بدقة.
    4. تحصل فوراً على **مؤشر خطر الإصابة**، رسم بياني لتطور الحركة، وتقرير قابل للتحميل.
    """)
