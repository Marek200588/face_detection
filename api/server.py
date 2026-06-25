import sys
import os
import importlib

# KULOODPORNY FIX: Wymuszamy dodanie głównego folderu do ścieżek Pythona
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)

import asyncio
import logging
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from aiortc import RTCPeerConnection, RTCSessionDescription
from pydantic import BaseModel

# Teraz Python na 100% znajdzie folder core i plik webrct
webrct = importlib.import_module("core.webrct")
YOLOVideoTransformTrack = webrct.YOLOVideoTransformTrack
SHARED_STATE = webrct.SHARED_STATE

app = FastAPI()
app.title = "WebRTC YOLO Tracker API"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pcs = set()

class Offer(BaseModel):
    sdp: str
    type: str

@app.get("/stats")
async def get_stats():
    """Zwraca statystyki na żywo dla dashboardu Streamlit."""
    return JSONResponse(content={
        "unique_faces": SHARED_STATE["total_unique_ids"],
        "active_people": SHARED_STATE.get("active_people", []),
        "total_tracked": len(SHARED_STATE.get("history", {}))
    })

@app.get("/people")
async def get_people():
    """Zwraca historię wszystkich śledzonych osób"""
    history = SHARED_STATE.get("history", {})
    
    # Formatuj dane do wysłania
    people_data = []
    for track_id, info in history.items():
        people_data.append({
            "id": track_id,
            "first_seen": info.get("first_seen"),
            "last_seen": info.get("last_seen"),
            "detections_count": info.get("count", 0)
        })
    
    return JSONResponse(content={
        "total_people": len(people_data),
        "people": sorted(people_data, key=lambda x: x["detections_count"], reverse=True)
    })

@app.get("/people/{person_id}")
async def get_person(person_id: int):
    """Zwraca szczegóły konkretnej osoby"""
    history = SHARED_STATE.get("history", {})
    
    if person_id in history:
        info = history[person_id]
        return JSONResponse(content={
            "id": person_id,
            "first_seen": info.get("first_seen"),
            "last_seen": info.get("last_seen"),
            "detections_count": info.get("count", 0)
        })
    
    return JSONResponse(status_code=404, content={"error": f"Person {person_id} not found"})

@app.post("/offer")
async def offer(params: Offer):
    """Uzgadnianie połączenia WebRTC."""
    offer = RTCSessionDescription(sdp=params.sdp, type=params.type)
    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("track")
    def on_track(track):
        if track.kind == "video":
            print("Zestawiono strumień wideo z klientem.")
            # Podpinamy strumień z kamery pod nasz silnik ML
            local_video = YOLOVideoTransformTrack(track)
            pc.addTrack(local_video)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        print(f"Stan połączenia WebRTC: {pc.connectionState}")
        if pc.connectionState == "failed" or pc.connectionState == "closed":
            await pc.close()
            pcs.discard(pc)

    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return JSONResponse({
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type
    })

@app.on_event("shutdown")
async def on_shutdown():
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)