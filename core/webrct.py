import asyncio
from av import VideoFrame
from aiortc import VideoStreamTrack
from core.engine import VisionEngine

SHARED_STATE = {
    "total_unique_ids": 0,
    "current_fps": 0,
    "active_people": [],
    "history": {}
}

class YOLOVideoTransformTrack(VideoStreamTrack):
    kind = "video"

    def __init__(self, track):
        super().__init__()
        self.track = track
        # Zmiana na oficjalny model
        self.engine = VisionEngine("yolov8n.pt")
        self.frame_count = 0

    async def recv(self):
        frame = await self.track.recv()
        img = frame.to_ndarray(format="bgr24")

        img_processed, count, tracking_info = await asyncio.to_thread(self.engine.process_frame, img)
        
        SHARED_STATE["total_unique_ids"] = count
        SHARED_STATE["active_people"] = tracking_info.get("active", [])
        SHARED_STATE["history"] = tracking_info.get("history", {})
        
        self.frame_count += 1

        new_frame = VideoFrame.from_ndarray(img_processed, format="bgr24")
        new_frame.pts = frame.pts
        new_frame.time_base = frame.time_base

        return new_frame