import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
import pandas as pd
import plotly.express as px
import tempfile, os

st.set_page_config(page_title="AI Biomechanics Coach", page_icon="🏃‍♂️", layout="wide")

@st.cache_resource
def load_model():
    return YOLO("yolov8n-pose.pt")

# نقاط ربط المفاصل في COCO Pose (17 نقطة)
CONNECTIONS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)
]

def calc_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    rad = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    ang = np.abs(rad * 180.0 / np.pi)
    return round(360 - ang if ang > 180.0 else ang, 1)

def analyze(img, model, ex):
    results = model(img, verbose=False)
    out = img.copy()

    if not results or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return out, None

    kpts = results[0].keypoints.xy[0].cpu().numpy()
    if len(kpts) < 17:
        return out, None

    # 5: الكتف الأيسر، 7: الكوع، 9: الرسغ، 11: الحوض، 13: الركبة، 15: الكاحل
    shoulder, elbow, wrist = kpts[5], kpts[7], kpts[9]
    hip, knee, ankle = kpts[11], kpts[13], kpts[15]

    if knee[0] == 0 or hip[0] == 0 or ankle[0] == 0:
        return out, None

    knee_a = calc_angle(hip, knee, ankle)
    hip_a = calc_angle(shoulder, hip, knee)
    elbow_a = calc_angle(shoulder, elbow, wrist)

    risk, tips = 15, []
    if "Squat" in ex:
        if knee_a < 70:
            risk += 45
            tips.append("⚠️ انثناء حاد في الركبة يضغط على الرباط الصليبي والغضروف.")
        elif knee_a <= 105:
            tips.append("✅ زاوية الركبة مثالية لامتصاص الصدمات وتوليد القوة.")
        else:
            risk += 15
            tips.append("ℹ️ انثناء الركبة محدود؛ انزل بمركز الثقل لثبات أكبر.")
        if hip_a < 60:
            risk += 30
            tips.append("⚠️ ميل زائد للجذع للأمام يرهق أسفل الظهر.")
        else:
            tips.append("✅ استقامة الظهر والحوض آمنة.")
    elif "Running" in ex:
        if knee_a < 135:
            risk += 25
            tips.append("⚠️ زاوية هبوط الركبة منخفضة وقد تجهد وتر الرضفة.")
        else:
            tips.append("✅ زاوية ارتكاز الركبة ممتازة أثناء الجري.")
        if not (65 <= elbow_a <= 120):
            risk += 15
            tips.append("ℹ️ اضبط زاوية الذراعين حول 90° لتقليل مقاومة الهواء.")
        else:
            tips.append("✅ حركة الذراعين متوازنة وتدعم التسارع.")
    else:
        if knee_a < 90:
            tips.append("✅ سحب ممتاز للساق لتوليد أقصى قوة تسديد.")
        else:
            risk += 20
            tips.append("ℹ️ زيادة ثني الركبة قبل الركل تزيد قوة ودقة التسديدة.")
        if hip_a < 110:
            risk += 25
            tips.append("⚠️ انحناء الجذع زائد؛ حافظ على توازن الحوض.")
        else:
            tips.append("✅ توازن ممتاز للحوض أثناء المتابعة.")

    for s, e in CONNECTIONS:
        if kpts[s][0] > 0 and kpts[e][0] > 0:
            cv2.line(out, (int(kpts[s][0]), int(kpts[s][1])), (int(kpts[e][0]), int(kpts[e][1])), (0, 212, 255), 3)

    for i in range(5, 17):
        if kpts[i][0] > 0:
            cv2.circle(out, (int(kpts[i][0]), int(kpts[i][1])), 5, (255, 75, 75), -1)

    cv2.putText(out, f"Knee: {knee_a} deg", (int(knee[0]), int(knee[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(out, f"Hip: {hip_a} deg", (int(hip[0]), int(hip[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 170), 2)

    return out, {"knee": knee_a, "hip": hip_a, "elbow": elbow_a, "risk": min(risk, 95), "tips": tips}

st.title("🏃‍♂️ AI Biomechanics & Injury Prevention Coach")
st.write("نظام ذكاء اصطناعي لتحليل الميكانيكا الحيوية لحركة الرياضيين والتنبؤ بمخاطر الإصابات.")
model = load_model()

with st.sidebar:
    ex = st.selectbox("نوع التمرين:", ["Squat / Jumping", "Running / Sprint", "Football Kick / Shooting"])
    mode = st.radio("نوع الملف:", ["صورة (JPG / PNG)", "فيديو (MP4 / MOV)"])
    st.info("💡 يُفضل التصوير من الجانب (Side View) لظهور مفاصل الجسم بوضوح.")

file = st.file_uploader("ارفع صورة أو فيديو للاعب", type=["jpg", "jpeg", "png", "mp4", "mov", "avi"])

if file:
    if "صورة" in mode and file.type.startswith("image"):
        img = cv2.imdecode(np.asarray(bytearray(file.read()), dtype=np.uint8), 1)
        out, m = analyze(img, model, ex)
        c1, c2 = st.columns([1.2, 1])
        c1.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
        if m:
            with c2:
                k1, k2, k3 = st.columns(3)
                k1.metric("الركبة", f"{m['knee']}°")
                k2.metric("الحوض", f"{m['hip']}°")
                k3.metric("الكوع", f"{m['elbow']}°")
                st.subheader(f"مؤشر خطر الإصابة: {m['risk']}%")
                st.progress(m["risk"] / 100)
                for t in m["tips"]:
                    st.write(t)
        else:
            c2.error("لم يتم التعرف على جسم اللاعب بوضوح، جرب صورة يظهر فيها الجسم بالكامل.")

    elif "فيديو" in mode and file.type.startswith("video"):
        tf = tempfile.NamedTemporaryFile(delete=False)
        tf.write(file.read())
        cap = cv2.VideoCapture(tf.name)
        frame_box = st.empty()
        hist, idx, last_tips = [], 0, []
        with st.spinner("جاري تحليل الفيديو..."):
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % 3 == 0:
                    out, m = analyze(frame, model, ex)
                    frame_box.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
                    if m:
                        hist.append({"Frame": idx, "Knee": m["knee"], "Hip": m["hip"], "Elbow": m["elbow"], "Risk": m["risk"]})
                        last_tips = m["tips"]
                idx += 1
        cap.release()
        os.remove(tf.name)
        if hist:
            df = pd.DataFrame(hist)
            st.success("✅ اكتمل التحليل!")
            c1, c2, c3 = st.columns(3)
            c1.metric("متوسط الركبة", f"{round(df['Knee'].mean(), 1)}°")
            c2.metric("متوسط الحوض", f"{round(df['Hip'].mean(), 1)}°")
            c3.metric("متوسط خطر الإصابة", f"{round(df['Risk'].mean(), 1)}%")
            st.plotly_chart(px.line(df, x="Frame", y=["Knee", "Hip", "Elbow"], template="plotly_dark"), use_container_width=True)
            for t in last_tips:
                st.write(t)
            st.download_button("📥 تحميل التقرير (CSV)", df.to_csv(index=False).encode("utf-8"), "report.csv", "text/csv")
        else:
            st.warning("لم يتم اكتشاف حركة واضحة في الفيديو.")
    else:
        st.warning("⚠️ تأكد من مطابقة نوع الملف للاختيار في القائمة الجانبية.")
