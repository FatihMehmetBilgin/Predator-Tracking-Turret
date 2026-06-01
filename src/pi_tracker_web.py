"""
Predator Tracking Turret - Raspberry Pi Brain (Headless / Flask MJPEG)
EE 304 Final Project (Project A)

Headless variant: no cv2.imshow / cv2.waitKey.
A Flask web server streams the annotated frame as MJPEG over Wi-Fi.

Architecture (unchanged from pi_tracker.py):
    Main thread     : Vision pipeline + PID + state machine
    Serial thread   : SerialManager writes to Arduino @ 50 Hz
    Flask thread    : HTTP server (daemon) serves the MJPEG stream
    Camera          : auto-recovers on disconnect (passes the "Unplug Test")

NOTE: SerialManager, PID, FaceDetector, ColorDetector, Camera, and the
state machine logic are byte-identical to pi_tracker.py. Only the
display path was replaced (cv2.imshow -> FrameBuffer + Flask).

Install:
    sudo apt install -y python3-opencv python3-numpy
    pip3 install pyserial flask

Run:
    python3 pi_tracker_web.py --mode face
    python3 pi_tracker_web.py --mode color --port /dev/ttyACM0

Open in browser:
    http://<pi-ip>:5000/          (HTML page with the live stream)
    http://<pi-ip>:5000/stream    (raw MJPEG, embeddable in <img>)
    http://<pi-ip>:5000/status    (JSON state/FPS/pan/tilt)
"""

import cv2
import os
import serial
import time
import threading
import argparse
import socket
import logging
import numpy as np
from collections import deque

from flask import Flask, Response, jsonify

# =============================================================================
# CONFIGURATION
# =============================================================================
SERIAL_PORT   = '/dev/ttyACM0'
BAUD_RATE     = 115200
CAMERA_INDEX  = 0
FRAME_W       = 640
FRAME_H       = 480
FRAME_CX      = FRAME_W // 2
FRAME_CY      = FRAME_H // 2

LOCK_THRESHOLD        = 40
LOCK_FRAMES_REQUIRED  = 8

PID_KP = 0.028
PID_KI = 0.0001
PID_KD = 0.002

PAN_MIN,  PAN_MAX  = 20, 160
TILT_MIN, TILT_MAX = 40, 140
PAN_CENTER, TILT_CENTER = 90, 90

HTTP_HOST       = '0.0.0.0'
HTTP_PORT       = 5000
STREAM_FPS_CAP  = 30          # cap MJPEG output rate (vision still runs full speed)
JPEG_QUALITY    = 80          # 60-90; lower = less bandwidth, more compression artifacts


# =============================================================================
# PID CONTROLLER  (UNCHANGED)
# =============================================================================
class PID:
    def __init__(self, kp, ki, kd, output_limits=(-15, 15), integral_limit=500):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.lo, self.hi = output_limits
        self.i_limit = integral_limit
        self.prev_err = 0.0
        self.integral = 0.0
        self.last_t = time.time()

    def reset(self):
        self.prev_err = 0.0
        self.integral = 0.0
        self.last_t = time.time()

    def compute(self, error):
        now = time.time()
        dt = max(now - self.last_t, 1e-3)
        self.integral += error * dt
        self.integral = max(-self.i_limit, min(self.i_limit, self.integral))
        derivative = (error - self.prev_err) / dt
        out = self.kp * error + self.ki * self.integral + self.kd * derivative
        out = max(self.lo, min(self.hi, out))
        self.prev_err = error
        self.last_t = now
        return out


# =============================================================================
# DETECTORS  (UNCHANGED)
# =============================================================================
class FaceDetector:
    """YuNet face detector — modern, roll/yaw'a dayanıklı, kurulum yok."""
    def __init__(self, model_path='face_detection_yunet_2023mar.onnx',
                 score_threshold=0.6, nms_threshold=0.3, top_k=50):
        candidates = [
            model_path,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), model_path),
        ]
        path = next((c for c in candidates if os.path.exists(c)), None)
        if path is None:
            raise FileNotFoundError(
                f"{model_path} bulunamadı. İndir:\n"
                "  wget https://github.com/opencv/opencv_zoo/raw/main/models/"
                "face_detection_yunet/face_detection_yunet_2023mar.onnx"
            )
        self.detector = cv2.FaceDetectorYN.create(
            path, "", (320, 320), score_threshold, nms_threshold, top_k
        )

    def detect(self, frame):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        retval, faces = self.detector.detect(frame)
        if faces is None or len(faces) == 0:
            return None
        # En büyük yüzü seç
        best = max(faces, key=lambda f: f[2] * f[3])
        fx, fy, fw, fh = best[0], best[1], best[2], best[3]
        cx = int(fx + fw / 2)
        cy = int(fy + fh / 2)
        return (cx, cy, int(fw), int(fh))
# =============================================================================
# TARGET SMOOTHER (low-pass filter against detection jitter)
# =============================================================================
class TargetSmoother:
    """Exponential moving average on detected target center."""
    def __init__(self, alpha=0.5):
        self.alpha = alpha   # 0 = no update, 1 = no smoothing
        self.x = None
        self.y = None

    def update(self, target):
        if target is None:
            self.x = self.y = None
            return None
        cx, cy, w, h = target
        if self.x is None:
            self.x, self.y = float(cx), float(cy)
        else:
            self.x = self.alpha * cx + (1 - self.alpha) * self.x
            self.y = self.alpha * cy + (1 - self.alpha) * self.y
        return (int(self.x), int(self.y), w, h)

class ColorDetector:
    def __init__(self, lower=(0, 120, 70), upper=(10, 255, 255),
                 lower2=(170, 120, 70), upper2=(180, 255, 255),
                 min_area=500):
        self.lower  = np.array(lower,  dtype=np.uint8)
        self.upper  = np.array(upper,  dtype=np.uint8)
        self.lower2 = np.array(lower2, dtype=np.uint8)
        self.upper2 = np.array(upper2, dtype=np.uint8)
        self.min_area = min_area

    def detect(self, frame):
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, self.lower,  self.upper)
        m2 = cv2.inRange(hsv, self.lower2, self.upper2)
        mask = cv2.bitwise_or(m1, m2)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < self.min_area:
            return None
        x, y, w, h = cv2.boundingRect(c)
        return (x + w // 2, y + h // 2, w, h)


# =============================================================================
# SERIAL MANAGER  (UNCHANGED)
# =============================================================================
class SerialManager:
    def __init__(self, port, baud):
        self.port = port
        self.baud = baud
        self.ser = None
        self.lock = threading.Lock()
        self.pan = PAN_CENTER
        self.tilt = TILT_CENTER
        self.fire = 0
        self.running = True
        self._connect()
        self.thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.thread.start()

    def _connect(self):
        while self.running:
            try:
                self.ser = serial.Serial(self.port, self.baud, timeout=0.1)
                time.sleep(2.0)
                print(f"[Serial] Connected on {self.port}")
                return
            except (serial.SerialException, OSError) as e:
                print(f"[Serial] Connect failed ({e}). Retrying in 2s...")
                time.sleep(2.0)

    def update(self, pan, tilt, fire):
        with self.lock:
            self.pan  = int(max(PAN_MIN,  min(PAN_MAX,  pan)))
            self.tilt = int(max(TILT_MIN, min(TILT_MAX, tilt)))
            self.fire = 1 if fire else 0

    def _writer_loop(self):
        period = 1.0 / 50.0
        while self.running:
            t0 = time.time()
            try:
                with self.lock:
                    msg = f"{self.pan},{self.tilt},{self.fire}\n"
                self.ser.write(msg.encode('ascii'))
            except (serial.SerialException, OSError) as e:
                print(f"[Serial] Write error ({e}). Reconnecting...")
                try: self.ser.close()
                except: pass
                self._connect()
            elapsed = time.time() - t0
            time.sleep(max(0.0, period - elapsed))

    def stop(self):
        self.running = False
        time.sleep(0.05)
        try:
            if self.ser and self.ser.is_open:
                self.ser.write(f"{PAN_CENTER},{TILT_CENTER},0\n".encode('ascii'))
                self.ser.close()
        except Exception:
            pass


# =============================================================================
# CAMERA WITH AUTO-RECOVERY  (UNCHANGED)
# =============================================================================
class Camera:
    def __init__(self, index=0, w=640, h=480):
        self.index, self.w, self.h = index, w, h
        self.cap = None
        self._open()

    def _open(self):
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    def read(self):
        if self.cap is None or not self.cap.isOpened():
            print("[Camera] Not opened, attempting recovery...")
            self._recover()
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            print("[Camera] Read failed, attempting recovery...")
            self._recover()
            return None
        return frame

    def _recover(self):
        try:
            if self.cap: self.cap.release()
        except Exception:
            pass
        time.sleep(0.5)
        self._open()

    def release(self):
        try:
            if self.cap: self.cap.release()
        except Exception:
            pass


# =============================================================================
# FRAME BUFFER  (replaces cv2.imshow)
# =============================================================================
class FrameBuffer:
    """
    Thread-safe slot holding the latest JPEG-encoded frame.
    The vision loop calls update(); Flask streams it out to clients.
    Only the most recent frame is kept; slow clients can't backlog memory.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg = None
        self._has_frame = threading.Event()

    def update(self, frame_bgr):
        ok, buf = cv2.imencode('.jpg', frame_bgr,
                               [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            return
        with self._lock:
            self._jpeg = buf.tobytes()
        self._has_frame.set()

    def get(self):
        with self._lock:
            return self._jpeg

    def wait_first(self, timeout=5.0):
        return self._has_frame.wait(timeout)


# =============================================================================
# SHARED STATE  (read by Flask /status endpoint)
# =============================================================================
status_lock = threading.Lock()
status = {
    'state': 'INIT',
    'fps': 0.0,
    'pan': PAN_CENTER,
    'tilt': TILT_CENTER,
    'fire': 0,
    'target_x': None,
    'target_y': None,
    'err_x': None,
    'err_y': None,
}
frame_buffer = FrameBuffer()


# =============================================================================
# FLASK APP
# =============================================================================
app = Flask(__name__)

INDEX_HTML = """<!DOCTYPE html>
<html><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Predator Turret &mdash; Live</title>
<style>
  body { background:#0a0a0a; color:#d8ffd8; font-family: monospace;
         margin:0; padding:14px; text-align:center; }
  h1 { color:#00ff66; letter-spacing:2px; font-size:1.3rem; margin:6px 0 14px; }
  img { width:100%; max-width:900px; border:2px solid #00ff66; }
  #status { margin-top:10px; font-size:0.95rem; }
  .pill { display:inline-block; padding:2px 8px; border:1px solid #00ff66;
          border-radius:10px; margin:2px; }
  .locked { background:#003300; color:#00ff66; }
  .tracking { background:#332200; color:#ffaa00; }
  .searching { background:#220000; color:#ff5555; }
</style>
</head><body>
<h1>PREDATOR TURRET &mdash; LIVE STREAM</h1>
<img src="/stream" alt="stream"/>
<div id="status">connecting...</div>
<script>
async function refresh() {
  try {
    const r = await fetch('/status', {cache:'no-store'});
    const j = await r.json();
    const cls = j.state === 'LOCKED' ? 'locked'
              : j.state === 'TRACKING' ? 'tracking' : 'searching';
    document.getElementById('status').innerHTML =
      `<span class="pill ${cls}">${j.state}</span>` +
      `<span class="pill">FPS ${j.fps.toFixed(1)}</span>` +
      `<span class="pill">PAN ${j.pan}&deg;</span>` +
      `<span class="pill">TILT ${j.tilt}&deg;</span>` +
      `<span class="pill">FIRE ${j.fire}</span>`;
  } catch(e) { /* ignore */ }
}
setInterval(refresh, 200); refresh();
</script>
</body></html>"""


def mjpeg_generator():
    """multipart/x-mixed-replace generator. One JPEG per part."""
    period = 1.0 / float(STREAM_FPS_CAP)
    # Block briefly so the first client doesn't get an empty stream
    frame_buffer.wait_first(timeout=5.0)
    while True:
        t0 = time.time()
        jpeg = frame_buffer.get()
        if jpeg is None:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n'
               b'Content-Length: ' + str(len(jpeg)).encode() + b'\r\n\r\n'
               + jpeg + b'\r\n')
        elapsed = time.time() - t0
        sleep_left = period - elapsed
        if sleep_left > 0:
            time.sleep(sleep_left)


@app.route('/')
def index():
    return INDEX_HTML


@app.route('/stream')
def stream():
    return Response(mjpeg_generator(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status_endpoint():
    with status_lock:
        return jsonify(dict(status))


def start_flask(host, port):
    """Run Flask in a daemon thread. Silence the noisy request logger."""
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    t = threading.Thread(
        target=lambda: app.run(host=host, port=port,
                               threaded=True, use_reloader=False, debug=False),
        daemon=True)
    t.start()
    return t


def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        return s.getsockname()[0]
    except Exception:
        return '127.0.0.1'
    finally:
        try: s.close()
        except: pass


# =============================================================================
# ANNOTATION (drawing onto the frame, not a window)
# =============================================================================
def annotate(frame, target, state, pan_angle, tilt_angle, fps):
    if target is not None:
        cx, cy, w, h = target
        color = (0, 255, 0) if state == "LOCKED" else (0, 255, 255)
        cv2.rectangle(frame, (cx - w // 2, cy - h // 2),
                      (cx + w // 2, cy + h // 2), color, 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
    cv2.line(frame, (FRAME_CX - 15, FRAME_CY), (FRAME_CX + 15, FRAME_CY), (255, 255, 255), 1)
    cv2.line(frame, (FRAME_CX, FRAME_CY - 15), (FRAME_CX, FRAME_CY + 15), (255, 255, 255), 1)
    fire = 1 if state == "LOCKED" else 0
    cv2.putText(frame,
                f"{state}  FPS:{fps:4.1f}  P:{int(pan_angle)} T:{int(tilt_angle)} F:{fire}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


# =============================================================================
# MAIN LOOP (vision + PID + state machine — UNCHANGED logic)
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Predator Tracking Turret - Pi Brain (headless / Flask)")
    ap.add_argument('--mode',    choices=['face', 'color'], default='face')
    ap.add_argument('--port',    default=SERIAL_PORT)
    ap.add_argument('--flip-pan',  action='store_true')
    ap.add_argument('--flip-tilt', action='store_true')
    ap.add_argument('--http-host', default=HTTP_HOST)
    ap.add_argument('--http-port', type=int, default=HTTP_PORT)
    args = ap.parse_args()

    print(f"[Predator] Starting in mode={args.mode}")

    cam = Camera(CAMERA_INDEX, FRAME_W, FRAME_H)
    ser = SerialManager(args.port, BAUD_RATE)
    detector = FaceDetector() if args.mode == 'face' else ColorDetector()
    smoother = TargetSmoother(alpha=0.5)     # <-- YENİ SATIR

    pan_pid  = PID(PID_KP, PID_KI, PID_KD)
    tilt_pid = PID(PID_KP, PID_KI, PID_KD)

    pan_angle  = float(PAN_CENTER)
    tilt_angle = float(TILT_CENTER)
    lock_counter = 0
    state = "SEARCHING"

    pan_sign  = +1 if args.flip_pan  else -1
    tilt_sign = +1 if args.flip_tilt else -1

    fps_buf = deque(maxlen=30)
    last_t = time.time()

    # ---- Flask up ----
    start_flask(args.http_host, args.http_port)
    ip = get_local_ip()
    print(f"[HTTP] Stream:  http://{ip}:{args.http_port}/")
    print(f"[HTTP] Raw:     http://{ip}:{args.http_port}/stream")
    print(f"[HTTP] Status:  http://{ip}:{args.http_port}/status")

    try:
        while True:
            frame = cam.read()
            if frame is None:
                # Camera dead -> safe state, keep retrying
                state = "SEARCHING"
                pan_pid.reset(); tilt_pid.reset()
                lock_counter = 0
                ser.update(pan_angle, tilt_angle, 0)
                # Still push a blank frame so the stream doesn't freeze
                blank = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
                cv2.putText(blank, "NO CAMERA", (180, FRAME_H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                frame_buffer.update(blank)
                time.sleep(0.05)
                continue

            target = detector.detect(frame)
            target = smoother.update(target)

            if target is None:
                state = "SEARCHING"
                pan_pid.reset(); tilt_pid.reset()
                lock_counter = 0
                fire = 0
                err_x = err_y = None
            else:
                cx, cy, w, h = target
                err_x = cx - FRAME_CX
                err_y = cy - FRAME_CY

                 # --- DEADBAND: küçük hatalar için motor kıpırdamasın ---
                DEADBAND = 12
                eff_err_x = 0 if abs(err_x) < DEADBAND else err_x
                eff_err_y = 0 if abs(err_y) < DEADBAND else err_y

                dx = pan_pid.compute(eff_err_x)
                dy = tilt_pid.compute(eff_err_y)

                pan_angle  += pan_sign  * dx
                tilt_angle += tilt_sign * dy

                pan_angle  = max(PAN_MIN,  min(PAN_MAX,  pan_angle))
                tilt_angle = max(TILT_MIN, min(TILT_MAX, tilt_angle))

                if abs(err_x) < LOCK_THRESHOLD and abs(err_y) < LOCK_THRESHOLD:
                    lock_counter += 1
                    state = "LOCKED" if lock_counter >= LOCK_FRAMES_REQUIRED else "TRACKING"
                else:
                    lock_counter = max(0, lock_counter - 1)
                    state = "TRACKING"

                fire = 1 if state == "LOCKED" else 0

            ser.update(pan_angle, tilt_angle, fire)

            now = time.time()
            fps_buf.append(1.0 / max(now - last_t, 1e-6))
            last_t = now
            fps_avg = sum(fps_buf) / len(fps_buf)

            # ---- Annotate frame (always, since stream is the only display) ----
            annotate(frame, target, state, pan_angle, tilt_angle, fps_avg)
            frame_buffer.update(frame)

            # ---- Push state to /status endpoint ----
            with status_lock:
                status['state'] = state
                status['fps']   = float(fps_avg)
                status['pan']   = int(pan_angle)
                status['tilt']  = int(tilt_angle)
                status['fire']  = int(fire)
                if target is not None:
                    status['target_x'] = int(target[0])
                    status['target_y'] = int(target[1])
                    status['err_x']    = int(err_x)
                    status['err_y']    = int(err_y)
                else:
                    status['target_x'] = None
                    status['target_y'] = None
                    status['err_x']    = None
                    status['err_y']    = None

    except KeyboardInterrupt:
        print("\n[Predator] Ctrl+C, shutting down...")
    finally:
        ser.stop()
        cam.release()


if __name__ == '__main__':
    main()
