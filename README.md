# Predator Tracking Turret 🎯

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![Arduino](https://img.shields.io/badge/Arduino-C%2B%2B-00979D.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet-5C3EE8.svg)

An autonomous, real-time Pan-Tilt tracking turret built on a **Split-Brain (Raspberry Pi 5 + Arduino Uno R4)** embedded architecture. Designed for the **EE 304 Embedded Systems Capstone Design Competition**.

---

## 🧠 Architecture Overview

This project uses a heterogeneous split-brain architecture to balance heavy AI computation and strict real-time hardware actuation.

### The Brain (Raspberry Pi 5)

Responsible for:

* Image acquisition from USB webcam
* YuNet CNN-based face detection
* Exponential Moving Average (EMA) filtering
* PID control calculations
* Flask MJPEG web streaming
* Multithreaded software architecture separating vision processing and serial communication

### The Muscle (Arduino Uno R4)

Responsible for:

* Receiving UART commands at 115200 baud
* Generating smooth PWM servo signals
* Driving the radar-lock piezo buzzer
* Independent 1-second failsafe auto-centering mechanism

---

## ✨ Key Features

### 🎯 YuNet CNN Face Detection

Replaced the legacy Haar Cascade detector and achieved:

* 91.4% face detection accuracy
* Robust performance under ±30° head tilt
* Improved stability in varying lighting conditions

### 🔌 Hardware Exception Handling

Supports automatic recovery from:

* USB camera disconnection
* Serial cable removal
* Temporary communication failures

The system continues operating without crashing the host application.

### 📈 EMA Filter & PID Control

Provides:

* Smooth target tracking
* Camera jitter suppression
* Precise target centering
* 12-pixel deadband to eliminate servo chatter

### 🌐 Headless Web Dashboard

Features:

* Real-time MJPEG video streaming
* JSON telemetry output
* Wi-Fi remote monitoring
* Low-latency browser-based interface

---

## 🛠️ Hardware Requirements

* Raspberry Pi 5
* Arduino Uno R4 WiFi
* USB Webcam
* 2× Servo Motors (MG996R or SG90)
* Pan-Tilt Mounting Bracket
* Piezo Buzzer
* Dedicated 5V / 2A Servo Power Supply

> **Important:** All power supplies must share a common ground with both the Arduino and Raspberry Pi.

---

## 📁 Project Structure

```text
Predator-Tracking-Turret/
│
├── docs/
│   └── Final_Project_Report.pdf
│
├── src/
│   ├── arduino_muscle/
│   │   └── arduino_muscle.ino
│   │
│   ├── pi_tracker_web.py
│   ├── face_detection_yunet_2023mar.onnx
│   └── ...
│
├── requirements.txt
└── README.md
```

---

## 🚀 Installation & Usage

### 1. Arduino Setup

Upload the Arduino firmware:

```bash
src/arduino_muscle/arduino_muscle.ino
```

to your Arduino Uno R4 using Arduino IDE.

---

### 2. Raspberry Pi Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Predator-Tracking-Turret.git
cd Predator-Tracking-Turret
```

Install Python dependencies:

```bash
pip3 install -r requirements.txt
```

Download the YuNet model:

```bash
wget https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
-O src/face_detection_yunet_2023mar.onnx
```

Run the tracker:

```bash
cd src
python3 pi_tracker_web.py --port /dev/ttyACM0
```

---

### 3. Web Dashboard

Open your browser and navigate to:

```text
http://<RASPBERRY_PI_IP>:5000/
```

You will be able to view:

* Live tracking stream
* Servo telemetry
* Detection status
* System diagnostics

---

## 📊 Performance Highlights

| Metric                  | Result    |
| ----------------------- | --------- |
| Face Detection Accuracy | 91.4%     |
| Head Tilt Tolerance     | ±30°      |
| UART Baud Rate          | 115200    |
| End-to-End Latency      | 42.1 ms   |
| Tracking Deadband       | 12 pixels |

---

## 📄 Documentation

For detailed information regarding:

* PID controller tuning
* EMA filtering methodology
* System architecture
* Performance benchmarks
* Latency measurements

please refer to:

```text
docs/Final_Project_Report.pdf
```

---

## 🔧 GitHub Upload Instructions

After creating an empty repository on GitHub named:

```text
Predator-Tracking-Turret
```

run the following commands:

```bash
git init
git add .
git commit -m "Initial commit: Added Predator Turret source code and report"

git branch -M main

git remote add origin \
https://github.com/YOUR_USERNAME/Predator-Tracking-Turret.git

git push -u origin main
```

---

## 📜 License

This project was developed for academic purposes as part of the **EE 304 Embedded Systems Capstone Design Competition**.
