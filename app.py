from flask import Flask, render_template, request, redirect, url_for, jsonify
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import threading
import os
import time
import cv2
import numpy as np
import math

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from ultralytics import YOLO

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['SQLALCHEMY_DATABASE_URI'] = 'postgresql://postgres:riski123@localhost/monitoring'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# === Status Kamera di Memori ===
camera_status = {}

class Upload(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String, nullable=False)
    filepath = db.Column(db.String, nullable=False)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    angle = db.Column(db.Float, nullable=True)
    value_sensor = db.Column(db.Float, nullable=True)
    value_digit = db.Column(db.String(50), nullable=True)

class CameraConfig(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String, nullable=False)
    rtsp_url = db.Column(db.String, nullable=False)
    capture_interval_min = db.Column(db.Integer, nullable=False)

model_yolo = YOLO(os.path.join(BASE_DIR, "my_model2.pt"))
if torch.cuda.is_available():
    model_yolo.to("cuda")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.path.join(BASE_DIR, "models/models--HuggingFaceTB--SmolVLM2-2.2B-Instruct/snapshots/482adb537c021c86670beed01cd58990d01e72e4")
processor_smol = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
model_smol = AutoModelForImageTextToText.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, local_files_only=True).to(DEVICE)
model_smol.eval()

def read_digit_smol(img_path):
    prompt = "Read only the digits shown in the image"
    messages = [{"role": "user", "content": [{"type": "image", "path": img_path}, {"type": "text", "text": prompt}]}]
    inputs = processor_smol.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        output_ids = model_smol.generate(**inputs, do_sample=False, max_new_tokens=32)
    raw_output = processor_smol.batch_decode(output_ids, skip_special_tokens=True)[0]
    digits = ''.join(ch for ch in raw_output if ch.isdigit())
    return digits if digits else raw_output

def read_gauge_with_custom_zero(img_path, zero_offset_deg=91, tick_step=30, num_rays=720):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)
    h, w = gray.shape
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, h // 8, param1=50, param2=30, minRadius=w//8, maxRadius=w//2)
    x0, y0, r = (w//2, h//2, min(w, h)//2) if circles is None else circles[0][0].astype(int)
    best = (np.inf, None)
    for theta in np.linspace(0, 2 * math.pi, num_rays, endpoint=False):
        xs = np.linspace(x0, x0 + r * math.cos(theta), num=200).astype(int)
        ys = np.linspace(y0, y0 - r * math.sin(theta), num=200).astype(int)
        mask = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        xs, ys = xs[mask], ys[mask]
        if xs.size == 0:
            continue
        mean_val = np.mean(gray[ys, xs])
        if mean_val < best[0]:
            best = (mean_val, (xs[-1], ys[-1], theta))
    if best[1] is None:
        raise ValueError("Gagal mendeteksi jarum")
    _, _, theta = best[1]
    raw_deg = math.degrees(theta)
    angle = (zero_offset_deg + 360 - raw_deg) % 360
    value = angle * (0.10 / 3.6)
    return angle, value

def run_camera_capture(camera):
    with app.app_context():
        while True:
            rtsp_source = int(camera.rtsp_url) if camera.rtsp_url.strip() == '0' else camera.rtsp_url
            cap = cv2.VideoCapture(rtsp_source)
            if cap.isOpened():
                camera_status[camera.id] = "Terhubung"
                break
            else:
                camera_status[camera.id] = "Gagal"
                app.logger.warning(f"Gagal membuka kamera: {camera.name}. Mencoba ulang dalam 10 detik...")
                time.sleep(10)

        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(5)
                continue

            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            fname = f"{camera.name}_{ts}.jpg"
            dst = os.path.join(UPLOAD_FOLDER, fname)
            cv2.imwrite(dst, frame)

            try:
                results = model_yolo.predict(source=frame, conf=0.5, iou=0.5)
                angle = value_sensor = value_digit = None
                best = {}
                for box in results[0].boxes:
                    cls = int(box.cls)
                    name = model_yolo.names[cls]
                    conf = float(box.conf)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    crop = frame[y1:y2, x1:x2]
                    if name not in best or conf > best[name][0]:
                        best[name] = (conf, crop)
                if 'jarum' in best:
                    _, crop = best['jarum']
                    tmp_j = os.path.join(UPLOAD_FOLDER, f"tmp_j_{ts}.jpg")
                    cv2.imwrite(tmp_j, crop)
                    angle, value_sensor = read_gauge_with_custom_zero(tmp_j)
                    os.remove(tmp_j)
                if 'digit' in best:
                    _, crop = best['digit']
                    tmp_d = os.path.join(UPLOAD_FOLDER, f"tmp_d_{ts}.jpg")
                    cv2.imwrite(tmp_d, crop)
                    value_digit = read_digit_smol(tmp_d)
                    os.remove(tmp_d)

                new = Upload(filename=camera.name, filepath=fname, angle=angle, value_sensor=value_sensor, value_digit=value_digit)
                db.session.add(new)
                db.session.commit()
            except Exception as e:
                db.session.rollback()
                app.logger.error(f"Gagal proses kamera {camera.name}: {str(e)}")

            time.sleep(camera.capture_interval_min * 60)



def start_all_cameras():
    cameras = CameraConfig.query.all()
    for cam in cameras:
        camera_status[cam.id] = "Belum Diperiksa"
        t = threading.Thread(target=run_camera_capture, args=(cam,))
        t.daemon = True
        t.start()

@app.route('/')
def index():
    cameras = CameraConfig.query.all()
    return render_template('index.html', cameras=cameras, camera_status=camera_status)

@app.route('/config_camera', methods=['GET', 'POST'])
def config_camera():
    if request.method == 'POST':
        name = request.form['name']
        rtsp_url = request.form['rtsp_url']
        interval = int(request.form['interval'])
        if CameraConfig.query.count() >= 6:
            return "Maksimal 6 kamera diperbolehkan", 400
        cam = CameraConfig(name=name, rtsp_url=rtsp_url, capture_interval_min=interval)
        db.session.add(cam)
        db.session.commit()

        # Langsung jalankan kamera
        camera_status[cam.id] = "Belum Diperiksa"
        t = threading.Thread(target=run_camera_capture, args=(cam,))
        t.daemon = True
        t.start()

        return redirect(url_for('index'))
    cameras = CameraConfig.query.all()
    return render_template('config_camera.html', cameras=cameras)

@app.route('/edit_camera/<int:camera_id>', methods=['GET', 'POST'])
def edit_camera(camera_id):
    cam = CameraConfig.query.get_or_404(camera_id)
    if request.method == 'POST':
        cam.name = request.form['name']
        cam.rtsp_url = request.form['rtsp_url']
        cam.capture_interval_min = int(request.form['interval'])
        db.session.commit()
        return redirect(url_for('index'))
    return render_template('edit_camera.html', camera=cam)

@app.route('/delete_camera/<int:camera_id>', methods=['POST'])
def delete_camera(camera_id):
    cam = CameraConfig.query.get_or_404(camera_id)
    db.session.delete(cam)
    db.session.commit()
    camera_status.pop(cam.id, None)  # Hapus status dari memori juga
    return redirect(url_for('index'))


@app.route('/get_camera_status')
def get_camera_status():
    return jsonify(camera_status)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        start_all_cameras()
    app.run(debug=True, host='0.0.0.0', port=5000)
