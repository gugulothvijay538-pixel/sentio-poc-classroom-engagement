import cv2
import json
import os

VIDEO_PATH = "video_sample_1.mov"
OUTPUT_JSON = "engagement_output.json"
FRAME_INTERVAL = 6  # seconds


def load_video():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"❌ Video not found: {VIDEO_PATH}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise Exception("❌ Error opening video file")

    return cap


def get_fps(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 30  # fallback
    return int(fps)


def detect_faces(frame, face_cascade):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(30, 30)
    )
    return faces


def get_zone(x, y, w, h, frame_width, frame_height):
    center_x = x + w // 2
    center_y = y + h // 2

    zone_col = int((center_x / frame_width) * 6)
    zone_row = int((center_y / frame_height) * 4)

    # Safety clamp
    zone_col = min(max(zone_col, 0), 5)
    zone_row = min(max(zone_row, 0), 3)

    return f"R{zone_row+1}C{zone_col+1}"


def compute_engagement(face_count):
    # Normalize (assume max ~10 faces)
    score = min(1.0, face_count / 10)
    return round(score, 2)


def process_video():
    cap = load_video()
    fps = get_fps(cap)

    frame_gap = int(fps * FRAME_INTERVAL)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    frame_count = 0
    timeline = []
    zone_scores = {}

    print("▶️ Processing video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_gap == 0:
            faces = detect_faces(frame, face_cascade)

            engagement_score = compute_engagement(len(faces))

            h, w = frame.shape[:2]
            zones = {}

            for (x, y, fw, fh) in faces:
                zone = get_zone(x, y, fw, fh, w, h)
                zones[zone] = zones.get(zone, 0) + 1

            timestamp = round(frame_count / fps, 2)

            timeline.append({
                "timestamp": timestamp,
                "engagement_score": engagement_score,
                "zones": zones
            })

            # Aggregate zone scores
            for z, val in zones.items():
                zone_scores[z] = zone_scores.get(z, 0) + val

            print(f"⏱ Processed {timestamp}s | Faces: {len(faces)}")

        frame_count += 1

    cap.release()

    return timeline, zone_scores


def generate_output():
    try:
        timeline, zone_scores = process_video()

        output = {
            "summary": {
                "engagement_timeline": timeline,
                "zone_engagement": zone_scores
            }
        }

        with open(OUTPUT_JSON, "w") as f:
            json.dump(output, f, indent=4)

        print("\n✅ Output saved successfully:", OUTPUT_JSON)

    except Exception as e:
        print("\n❌ Error:", str(e))


if __name__ == "__main__":
    generate_output()