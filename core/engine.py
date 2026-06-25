import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
from collections import defaultdict

class VisionEngine:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)
        self.unique_ids = set()
        self.person_history = {}  # ID -> {first_seen, last_seen, count, detections}
        
    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, int, dict]:
        # Detekcja i śledzenie (classes=[0] to tylko osoby)
        results = self.model.track(frame, persist=True, tracker="botsort.yaml", classes=[0], verbose=False)
        
        current_time = datetime.now().isoformat()
        current_ids_in_frame = set()
        
        # Jeśli YOLO nie zwróciło wyników, oddajemy pustą klatkę
        if not results:
            return frame, len(self.unique_ids), {"active": list(current_ids_in_frame)}
            
        res = results[0]
        
        # Iterujemy bezpośrednio po obiekcie wyników (najbezpieczniejsza opcja w YOLOv8)
        if res.boxes is not None:
            for box in res.boxes:
                # box to teraz pojedyncza detekcja. Upewniamy się, że ma ID
                if box.id is not None:
                    # Wyciągamy dane prosto z wewnętrznego tensora jako standardowe int/float
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    track_id = int(box.id[0])
                    conf = float(box.conf[0])
                    
                    current_ids_in_frame.add(track_id)
                    
                    # Rejestracja unikalnego ID
                    self.unique_ids.add(track_id)
                    
                    # Historia osoby
                    if track_id not in self.person_history:
                        self.person_history[track_id] = {
                            "first_seen": current_time,
                            "last_seen": current_time,
                            "count": 1,
                            "detections": [(x1, y1, x2, y2, conf)]
                        }
                    else:
                        self.person_history[track_id]["last_seen"] = current_time
                        self.person_history[track_id]["count"] += 1
                        self.person_history[track_id]["detections"].append((x1, y1, x2, y2, conf))
                    
                    # Rysowanie ramki i podpisu
                    # Kolor zależy od ID (różne kolory dla różnych osób)
                    color = self._get_color_for_id(track_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    text = f"ID: {track_id} ({conf:.2f})"
                    cv2.putText(frame, text, (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                            
        return frame, len(self.unique_ids), {
            "active": list(current_ids_in_frame),
            "total_unique": len(self.unique_ids),
            "history": self.person_history
        }
    
    def _get_color_for_id(self, track_id):
        """Generuje unikalny kolor dla każdego ID"""
        np.random.seed(track_id)
        color = tuple(np.random.randint(50, 255, 3).tolist())
        return color
    
    def get_person_info(self, track_id):
        """Zwraca informacje o konkretnej osobie"""
        if track_id in self.person_history:
            return self.person_history[track_id]
        return None