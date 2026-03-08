# Smart Attendance System

A face recognition-based attendance tracking system that automates classroom attendance from a single group photo, eliminating manual roll calls entirely.

---

## What It Does

A professor uploads a single classroom photo through the web interface. The system detects all faces in the image, matches each face against stored student profiles, and automatically marks attendance — outputting a real-time attendance table and present/absent ratio chart.

---

## Tech Stack

| Component | Technology |
|---|---|
| Face Detection | dlib |
| Face Recognition | FaceNet (Keras) |
| Image Processing | OpenCV, NumPy |
| Web Interface | Streamlit |
| Visualization | Plotly |
| Language | Python |

---

## Project Structure
```
smart-attendance-system/
├── src/
│   ├── backend.py        # Face detection, embedding generation, matching logic
│   └── frontend.py       # Streamlit web interface
├── notebooks/
│   └── project.ipynb     # Development and experimentation notebook
├── assets/
│   └── banner.png
├── data/
│   └── README.md         # Instructions for building your own dataset
├── .gitignore
└── README.md
```

---

## How It Works

1. **Dataset Preparation** — Collect 3-5 photos per student, organized into folders named by student name
2. **Embedding Generation** — FaceNet generates a facial embedding vector per student, averaged across all their photos into a single profile
3. **Face Detection** — dlib detects and crops individual faces from an uploaded classroom photo
4. **Matching** — Cosine similarity compares each detected face against all stored embeddings to find the closest match
5. **Attendance Output** — Matched students are marked present, unmatched faces marked absent, results displayed in real time

---

## How to Reproduce

### 1. Clone the Repository
```bash
git clone https://github.com/ibrahimhamza01/smart-attendance-system.git
cd smart-attendance-system
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Build Your Dataset

Create a `DL_Dataset/` folder with one subfolder per student named after them:
```
DL_Dataset/
├── Student Name 1/
│   ├── photo1.png
│   └── photo2.png
├── Student Name 2/
│   └── photo1.png
```

Collect 3-5 clear face photos per student. Screenshots from video calls work well.

### 4. Generate Embeddings
```bash
python src/backend.py
```

This generates an `embeddings.pkl` file locally. This file is excluded from the repo as it contains biometric data.

### 5. Run the App
```bash
streamlit run src/frontend.py
```

Open your browser at `http://localhost:8501`, upload a classroom photo, and the system will automatically mark attendance.

---

## Why Embeddings Are Not Included

The `embeddings.pkl` file and `DL_Dataset/` folder are excluded from this repository intentionally. Both contain biometric data derived from real individuals who did not consent to public distribution. To use this system, generate your own embeddings from your own dataset following the steps above.

---

## Results

- Validated on a real classroom dataset of 34 students
- Correctly identified all students present in group photos
- Zero manual intervention required after initial setup

---

## Limitations

- Performance degrades under poor lighting or heavy occlusion
- Requires 3-5 clear reference photos per student for reliable matching
- Currently supports static image input only, not live video streams

---

## Future Improvements

- Live video stream support for real-time attendance
- Multilingual interface for broader institutional adoption
- Integration with LMS platforms such as Canvas and Blackboard
- Adaptive thresholding for varying lighting conditions

---

## Authors

| Name | Contribution |
|---|---|
| Syed Ibrahim Hamza | Face detection pipeline, FaceNet embedding generation, cosine similarity matching |
| Muhammad Saadullah | Streamlit frontend, attendance visualization |
| Sermad Mehdi | Backend integration, chart generation |

---

## Course

Computer Vision | GIK Institute of Engineering Sciences and Technology | May 2024
