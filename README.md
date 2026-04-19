# Traffic Monitoring — Object Detection System

## 🚗 Project Overview
A robust and efficient Object Detection System specifically tailored for traffic monitoring and road safety planning. Built using a dual-model YOLO architecture embedded within a Flask backend, this system processes traffic imagery to detect, classify, and count various types of vehicles and pedestrians in real time. It features a sleek, modern user interface for a seamless experience.

## 🌟 Key Features
- **Dual-Model Inference:** Utilizes a fine-tuned custom YOLOv8 model (`50_epoch_best.pt`) for detecting specific Indian traffic vehicles (Cars, Two Wheelers, Autos, Buses, Trucks) alongside the base YOLOv8 model for flawless pedestrian detection.
- **Smart Filtering:** Automatically filters out extraneous detections (like number plates) to provide clean and relevant counting data.
- **Dynamic Graphical Overlays:** Renders precise, color-coded bounding boxes and algorithmic confidence score labels over tracked subjects.
- **Visual Analytics Dashboard:** Automatically calculates metadata metrics such as total object count, category breakdowns (e.g., "12 Cars, 3 Bikes"), average detection confidence, and model execution time.
- **Responsive UI/UX:** Features a beautiful, animated, and responsive web interface adopting modern design aesthetics (glassmorphism, interactive transitions).

## 🛠️ Technologies Used
- **Python:** The core programming language tying the machine learning inference and logic processing together.
- **Flask (Backend Framework):** A lightweight WSGI web application framework. It serves the HTML files, provides robust RESTful HTTP endpoints for file uploading, and manages the pipeline between the frontend user and the AI backend.
- **Ultralytics YOLOv8:** The state-of-the-art object detection algorithm. YOLO (You Only Look Once) is highly regarded for its phenomenal balance of blazing-fast processing speed and accuracy. 
- **OpenCV (cv2):** Used for intensive image manipulation—reading image matrices, dynamically drawing rectangles (bounding boxes), rendering text, and saving the final processed output image to the server disk.
- **HTML5, CSS3 & JavaScript (Frontend):** 
  - CSS maintains modern aesthetics including custom variables, hover states, and dynamic loading spinners.
  - Vanilla JavaScript efficiently manages asynchronous file uploads and UI transitions, ensuring a lightweight client capable of running on any modern browser.

## 🌍 Real-Life Applications
- **Smart City Traffic Management:** Helps municipal authorities estimate traffic density across various crossroads to optimize intelligent traffic light timings.
- **Law Enforcement & Safety:** Can be utilized to spot pedestrians crossing at high-speed or unsafe intersections.
- **Highway Toll Estimation:** Automates the counting and classification of specific vehicles passing through checkpoints for accurate auditing of toll revenue.
- **Urban Planning:** Provides immense volumes of raw road usage data for civil architects and planners seeking to build better infrastructure.

## 📈 Advantages
- **Fast and Accurate:** The one-shot YOLO architecture guarantees rapid inferences, performing beautifully even for high-traffic environments.
- **Highly Extensible:** The dual-model setup demonstrates that new models (e.g., rider helmet detection, license plate OCR) can be continuously stacked into the system seamlessly.
- **Cost-Effective Deployment:** Uses a lightweight Python Flask server that can comfortably run on simple local hardware, laptops, or basic cloud instances.
- **User-Friendly Execution:** Absolutely no deep technical knowledge is required for end-users to consume the results—just upload an image to the clean web interface.

## 📉 Disadvantages / Limitations
- **Hardware Dependent:** Inference speeds inherently depend heavily on the processing CPU/GPU of the host machine. Without a GPU, processing large batches of high-resolution images can result in higher inference times per frame.
- **Lighting & Weather Sensitivity:** For peak accuracy, traffic cameras must be mounted at steady, optimal angles. Severe weather condition elements (thick fog, heavy rain, low light) will degrade detection accuracy metrics.
- **Memory Consumption overhead:** Loading multiple heavy models (Custom + Base COCO) into memory concurrently does increase RAM/VRAM usage.

## 🚀 How to Run Locally

### Prerequisites
- Python 3.8+ installed on your machine.
- Pip (Python Package Installer).

### Installation Steps
1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd flask_project
   ```

2. **Install Dependencies:**
   ```bash
   pip install Flask ultralytics opencv-python
   ```

3. **Ensure Models are Present:**
   Ensure both `models/50_epoch_best.pt` and `yolov8n.pt` are correctly placed inside your local project root directory.

4. **Start the Flask Server:**
   ```bash
   python app.py
   ```

5. **Open your Browser:**
   Navigate to `http://127.0.0.1:5000` to access the main application dashboard.

## 🔮 Future Scope
- **Database Integration:** Implementation of a NoSQL Database (e.g., MongoDB) to persistently store timestamped detection logs.
- **Video Stream Support:** Implementation of WebSockets for live RTSP traffic camera video stream processing.
- **DeepSORT Object Tracking:** Integration of tracking algorithms to prevent counting the same stationary vehicle multiple times in active video feeds.

---
**Designed & Developed by Ronak Shah**
