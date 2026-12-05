import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
import pandas as pd
import plotly.express as px
from fpdf import FPDF
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
import tempfile, os, time
from datetime import datetime

st.set_page_config(page_title="AI Live Biomechanics Coach", page_icon="🏃‍♂️", layout="wide")

@st.cache_resource
def load_model():
    return YOLO("yolov8n-pose.pt")

model = load_model()

CONNECTIONS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)
]

def calc_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    rad = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    ang = np.abs(rad * 180.0 / np.pi)
    return round(360 - ang if ang > 180.0 else ang, 1)

def analyze_frame(img, ex):
    results = model(img, verbose=False)
    out = img.copy()
    h, w, _ = out.shape

    if not results or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return out, None

    kpts = results[0].keypoints.xy[0].cpu().numpy()
    if len(kpts) < 17:
        return out, None

    shoulder, elbow, wrist = kpts[5], kpts[7], kpts[9]
    hip, knee, ankle = kpts[11], kpts[13], kpts[15]

    if knee[0] == 0 or hip[0] == 0 or ankle[0] == 0:
        return out, None

    knee_a = calc_angle(hip, knee, ankle)
    hip_a = calc_angle(shoulder, hip, knee)
    elbow_a = calc_angle(shoulder, elbow, wrist)

    risk, stop_alert, stop_reason, tips = 15, False, "", []

    if "Squat" in ex:
        if knee_a < 70:
            risk += 55
            stop_alert = True
            stop_reason = "STOP! KNEE ANGLE TOO DEEP (<70 deg) - ACL RISK"
            tips.append("⛔ STOP: انثناء حاد جداً في الركبة يسبب ضغطاً خطيراً على الرباط الصليبي.")
        elif knee_a <= 105:
            tips.append("✅ زاوية الركبة مثالية لامتصاص الصدمات.")
        else:
            risk += 15
            tips.append("ℹ️ انثناء الركبة محدود؛ انزل بمركز الثقل لثبات أكبر.")

        if hip_a < 55:
            risk += 35
            stop_alert = True
            stop_reason = "STOP! EXCESSIVE BACK LEAN - SPINE RISK"
            tips.append("⛔ STOP: ميل زائد للجذع للأمام يهدد أسفل الظهر.")
        else:
            tips.append("✅ استقامة الظهر والحوض آمنة.")

    elif "Running" in ex:
        if knee_a < 130:
            risk += 45
            stop_alert = True
            stop_reason = "STOP! LOW KNEE LANDING - TENDON STRAIN"
            tips.append("⛔ STOP: زاوية هبوط الركبة منخفضة جداً وتسبب إجهاد وتر الرضفة.")
        else:
            tips.append("✅ زاوية ارتكاز الركبة ممتازة أثناء الجري.")

        if not (65 <= elbow_a <= 120):
            risk += 15
            tips.append("ℹ️ اضبط زاوية الذراعين حول 90° لتقليل مقاومة الهواء.")
        else:
            tips.append("✅ حركة الذراعين متوازنة.")

    else:  # Football Kick / Shooting
        if knee_a < 90:
            tips.append("✅ سحب ممتاز للساق لتوليد أقصى قوة تسديد.")
        else:
            risk += 20
            tips.append("ℹ️ زيادة ثني الركبة قبل الركل تزيد قوة ودقة التسديدة.")

        if hip_a < 105:
            risk += 50
            stop_alert = True
            stop_reason = "STOP! HIP IMBALANCE - GROIN INJURY RISK"
            tips.append("⛔ STOP: انحناء الحوض زائد؛ أوقف الحركة لتجنب شد العضلة الضامة.")
        else:
            tips.append("✅ توازن ممتاز للحوض أثناء المتابعة.")

    risk = min(risk, 98)

    # رسم الهيكل العظمي (أحمر في حالة الخطر، أزرق في الوضع الآمن)
    line_color = (0, 0, 255) if stop_alert else (0, 212, 255)
    for s, e in CONNECTIONS:
        if kpts[s][0] > 0 and kpts[e][0] > 0:
            cv2.line(out, (int(kpts[s][0]), int(kpts[s][1])), (int(kpts[e][0]), int(kpts[e][1])), line_color, 3)

    for i in range(5, 17):
        if kpts[i][0] > 0:
            cv2.circle(out, (int(kpts[i][0]), int(kpts[i][1])), 5, (255, 255, 255), -1)

    cv2.putText(out, f"Knee: {knee_a} deg", (int(knee[0]), int(knee[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(out, f"Hip: {hip_a} deg", (int(hip[0]), int(hip[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 170), 2)

    # شريط إنذار STOP عريض على الشاشة في حالة وجود خطأ أو خطر
    if stop_alert:
        cv2.rectangle(out, (0, 0), (w, 65), (0, 0, 220), -1)
        cv2.putText(out, stop_reason, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    else:
        cv2.rectangle(out, (0, 0), (w, 45), (0, 150, 0), -1)
        cv2.putText(out, f"FORM OK | Risk: {risk}%", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return out, {
        "knee": knee_a, "hip": hip_a, "elbow": elbow_a,
        "risk": risk, "stop": stop_alert, "reason": stop_reason, "tips": tips
    }

def generate_pdf(df, ex_name, stop_count):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "AI Biomechanics & Injury Prevention Report", ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 8, f"Date & Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.cell(0, 8, f"Exercise Analyzed: {ex_name}", ln=True)
    pdf.cell(0, 8, f"Total Analyzed Frames: {len(df)}", ln=True)
    pdf.ln(5)

    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 10, "1. Kinematic Summary (Joint Angles & Risk)", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 8, f"- Average Knee Angle: {round(df['Knee'].mean(), 1)} deg (Min: {df['Knee'].min()} / Max: {df['Knee'].max()})", ln=True)
    pdf.cell(0, 8, f"- Average Hip Angle: {round(df['Hip'].mean(), 1)} deg (Min: {df['Hip'].min()} / Max: {df['Hip'].max()})", ln=True)
    pdf.cell(0, 8, f"- Average Elbow Angle: {round(df['Elbow'].mean(), 1)} deg", ln=True)
    pdf.cell(0, 8, f"- Average Injury Risk Score: {round(df['Risk'].mean(), 1)}%", ln=True)
    pdf.ln(5)

    pdf.set_font("Arial", "B", 13)
    pdf.set_text_color(200, 0, 0) if stop_count > 0 else pdf.set_text_color(0, 130, 0)
    pdf.cell(0, 10, f"2. Safety & STOP Alerts Triggered: {stop_count} times", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", "", 11)
    if stop_count > 0:
        pdf.multi_cell(0, 8, "Warning: Critical biomechanical deviations were detected during the session. Review joint flexion limits and reduce load before resuming full intensity.")
    else:
        pdf.multi_cell(0, 8, "Excellent Form: No critical injury thresholds were exceeded during the workout session.")

    return bytes(pdf.output())

# ================= واجهة التطبيق =================
st.title("🏃‍♂️ AI Live Biomechanics & Injury Prevention Coach")
st.write("تحليل فوري لحركة الرياضي بالكاميرا الحية، إنذار إيقاف عند وجود خطأ، واستخراج تقرير PDF.")

if "live_history" not in st.session_state:
    st.session_state.live_history = []

with st.sidebar:
    ex = st.selectbox("اختر التمرين:", ["Squat / Jumping", "Running / Sprint", "Football Kick / Shooting"])
    mode = st.radio("اختر وضع التشغيل:", ["🎥 كاميرا حية (Live Camera)", "🎬 رفع فيديو (MP4 / MOV)", "🖼️ رفع صورة (JPG / PNG)"])
    if st.button("🗑️ مسح بيانات الجلسة السابقة"):
        st.session_state.live_history = []
        st.rerun()

# ---------------- الوضع 1: الكاميرا الحية ----------------
if "كاميرا حية" in mode:
    st.subheader("🎥 البث المباشر والتحليل اللحظي")
    st.info("اضغط **START** لفتح الكاميرا. سيظهر تنبيه **STOP** أحمر فوراً على الشاشة لو زاوية التمرين غلط أو فيها خطر إصابة.")

    shared_data = {"records": []}

    class VideoProcessor:
        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            out, m = analyze_frame(img, ex)
            if m:
                shared_data["records"].append({
                    "Frame": len(shared_data["records"]) + 1,
                    "Knee": m["knee"],
                    "Hip": m["hip"],
                    "Elbow": m["elbow"],
                    "Risk": m["risk"],
                    "Stop": m["stop"]
                })
            return av.VideoFrame.from_ndarray(out, format="bgr24")

    rtc_config = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
    ctx = webrtc_streamer(
        key="biomechanics-live",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_config,
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if st.button("📥 إنهاء التمرين وحفظ النتائج لاستخراج PDF"):
        if shared_data["records"]:
            st.session_state.live_history.extend(shared_data["records"])
            st.success("✅ تم حفظ بيانات الجلسة الحية بنجاح!")
        else:
            st.warning("شغّل الكاميرا الأول وتحرك قدامها عشان يسجل البيانات.")

    if st.session_state.live_history:
        df = pd.DataFrame(st.session_state.live_history)
        stops = int(df["Stop"].sum())

        if stops > 0:
            st.error(f"⛔ تنبيه: تم رصد {stops} وضعيات خاطئة تستدعي الإيقاف (STOP) أثناء التمرين!")
        else:
            st.success("✅ أداء ممتاز! لم يتم رصد أي وضعية خطرة تستدعي الإيقاف.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("متوسط الركبة", f"{round(df['Knee'].mean(), 1)}°")
        c2.metric("متوسط الحوض", f"{round(df['Hip'].mean(), 1)}°")
        c3.metric("متوسط الخطر", f"{round(df['Risk'].mean(), 1)}%")
        c4.metric("مرات تنبيه STOP", f"{stops}")

        st.plotly_chart(px.line(df, x="Frame", y=["Knee", "Hip", "Elbow"], template="plotly_dark"), use_container_width=True)

        pdf_bytes = generate_pdf(df, ex, stops)
        st.download_button(
            label="📄 تحميل التقرير النهائي بصيغة PDF",
            data=pdf_bytes,
            file_name="AI_Biomechanics_Workout_Report.pdf",
            mime="application/pdf"
        )

# ---------------- الوضع 2: رفع فيديو ----------------
elif "فيديو" in mode:
    file = st.file_uploader("ارفع فيديو التمرين", type=["mp4", "mov", "avi"])
    if file:
        tf = tempfile.NamedTemporaryFile(delete=False)
        tf.write(file.read())
        cap = cv2.VideoCapture(tf.name)
        frame_box = st.empty()
        alert_box = st.empty()
        hist, idx = [], 0

        with st.spinner("جاري تحليل الفيديو وفحص الأخطاء..."):
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % 3 == 0:
                    out, m = analyze_frame(frame, ex)
                    frame_box.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
                    if m:
                        if m["stop"]:
                            alert_box.error(f"⛔ {m['reason']} — أوقف التمرين فوراً!")
                        else:
                            alert_box.empty()
                        hist.append({"Frame": idx, "Knee": m["knee"], "Hip": m["hip"], "Elbow": m["elbow"], "Risk": m["risk"], "Stop": m["stop"]})
                idx += 1
        cap.release()
        os.remove(tf.name)

        if hist:
            df = pd.DataFrame(hist)
            stops = int(df["Stop"].sum())
            st.success("✅ اكتمل تحليل الفيديو!")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("متوسط الركبة", f"{round(df['Knee'].mean(), 1)}°")
            c2.metric("متوسط الحوض", f"{round(df['Hip'].mean(), 1)}°")
            c3.metric("متوسط الخطر", f"{round(df['Risk'].mean(), 1)}%")
            c4.metric("مرات تنبيه STOP", f"{stops}")

            st.plotly_chart(px.line(df, x="Frame", y=["Knee", "Hip", "Elbow"], template="plotly_dark"), use_container_width=True)
            pdf_bytes = generate_pdf(df, ex, stops)
            st.download_button("📄 تحميل التقرير النهائي (PDF)", pdf_bytes, "AI_Biomechanics_Video_Report.pdf", "application/pdf")

# ---------------- الوضع 3: رفع صورة ----------------
else:
    file = st.file_uploader("ارفع صورة للاعب", type=["jpg", "jpeg", "png"])
    if file:
        img = cv2.imdecode(np.asarray(bytearray(file.read()), dtype=np.uint8), 1)
        out, m = analyze_frame(img, ex)
        c1, c2 = st.columns([1.2, 1])
        c1.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
        if m:
            with c2:
                if m["stop"]:
                    st.error(f"⛔ {m['reason']} — وضعية خاطئة يجب إيقافها!")
                k1, k2, k3 = st.columns(3)
                k1.metric("الركبة", f"{m['knee']}°")
                k2.metric("الحوض", f"{m['hip']}°")
                k3.metric("الكوع", f"{m['elbow']}°")
                st.progress(m["risk"] / 100)
                for t in m["tips"]:
                    st.write(t)
                df_single = pd.DataFrame([{"Frame": 1, "Knee": m["knee"], "Hip": m["hip"], "Elbow": m["elbow"], "Risk": m["risk"], "Stop": m["stop"]}])
                st.download_button("📄 تحميل تقرير الصورة (PDF)", generate_pdf(df_single, ex, int(m["stop"])), "Image_Report.pdf", "application/pdf")
