import av
import os
import sys
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, RTCConfiguration, WebRtcMode, webrtc_streamer
import pandas as pd
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.engine import VisionEngine


RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

st.set_page_config(layout="wide", page_title="YOLO Real-Time Analytics")


class TrackingState:
    def __init__(self):
        self.unique_faces = 0
        self.active_people = []
        self.history = {}


if "tracking_state" not in st.session_state:
    st.session_state.tracking_state = TrackingState()

TRACKING_STATE = st.session_state.tracking_state


class LocalYOLOProcessor(VideoProcessorBase):
    def __init__(self, tracking_state):
        self.engine = VisionEngine("yolov8n.pt")
        self.tracking_state = tracking_state

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        processed_image, count, tracking_info = self.engine.process_frame(image)

        self.tracking_state.unique_faces = count
        self.tracking_state.active_people = tracking_info.get("active", [])
        self.tracking_state.history = tracking_info.get("history", {})

        return av.VideoFrame.from_ndarray(processed_image, format="bgr24")


st.title("🎛️ People Tracking System (WebRTC + YOLOv8)")
st.markdown("High-performance object tracking with real-time analytics in the browser.")

col_video, col_stats = st.columns([3, 1])

with col_video:
    st.subheader("📹 Live Stream")
    tracking_state = TRACKING_STATE
    webrtc_ctx = webrtc_streamer(
        key="yolo-tracking",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=lambda: LocalYOLOProcessor(tracking_state),
        async_processing=True,
    )

with col_stats:
    st.subheader("📊 Statistics")

    if webrtc_ctx.state.playing:
        st.success("🟢 Stream active", icon="✅")

        st.metric("Unique people (IDs)", TRACKING_STATE.unique_faces)
        st.metric("Currently visible", len(TRACKING_STATE.active_people))
        st.metric("Total tracked", len(TRACKING_STATE.history))
    else:
        st.info("⏸️ Stream inactive. Click START to begin.")

if webrtc_ctx.state.playing:
    time.sleep(1)
    st.rerun()

st.divider()
st.subheader("👥 Tracked People History")

try:
    people_list = []

    for track_id, info in TRACKING_STATE.history.items():
        people_list.append({
            "id": track_id,
            "first_seen": info.get("first_seen"),
            "last_seen": info.get("last_seen"),
            "detections_count": info.get("count", 0),
        })

    if people_list:
        people_list = sorted(people_list, key=lambda item: item["detections_count"], reverse=True)

        df_data = []
        for person in people_list:
            df_data.append({
                "ID Osoby": f"#{person['id']}",
                "Detektywano": person["detections_count"],
                "Pierwszy raz": person["first_seen"][:19] if person["first_seen"] else "N/A",
                "Ostatni raz": person["last_seen"][:19] if person["last_seen"] else "N/A",
            })

        st.dataframe(pd.DataFrame(df_data), use_container_width=True)

        st.markdown("### 🔍 Person details")
        person_ids = [person["id"] for person in people_list]
        selected_id = st.selectbox("Select a person", person_ids)

        if selected_id is not None:
            details = next((person for person in people_list if person["id"] == selected_id), None)
            if details is not None:
                col1, col2 = st.columns(2)
                with col1:
                    st.info(f"**ID**: {details['id']}")
                    st.info(f"**Detections**: {details['detections_count']} times")
                with col2:
                    st.success(f"**First seen**: {details['first_seen'][:19]}")
                    st.success(f"**Last seen**: {details['last_seen'][:19]}")
    else:
        st.info("📭 No tracked people yet. Show the camera to start tracking.")

except Exception as e:
    st.warning(f"⚠️ Could not load history: {str(e)}")

if not webrtc_ctx.state.playing:
    st.warning("🔴 Camera off", icon="⏸️")
    st.caption("Click 'Start' in the player to begin detection.")