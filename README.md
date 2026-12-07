# AI-Based Real-Time Classroom Attendance System

An automated computer vision and hardware-integrated attendance logging system designed to detect and recognize up to **63 student identities** simultaneously from classroom camera captures under challenging indoor lighting and seating distances.

---

## 1. Problem Statement & Project Goal

Manual classroom roll-call consumes valuable lecture time and is prone to proxy attendance, while standard single-shot facial recognition pipelines often fail in real classrooms due to:
- **Small facial resolution** for students seated in the back rows.
- **Uneven indoor lighting**, harsh shadows, and window glare.
- **False-positive mismatches** across large class sizes (60+ students).

This project addresses these challenges through an end-to-end hardware-assisted image capture workflow paired with a multi-stage deep learning preprocessing, embedding extraction, and Euclidean distance verification pipeline.

---

## 2. Hardware + Software Integration (End-to-End Architecture)

Because this repository hosts the core software notebook and sample output log rather than the physical classroom camera rig, the end-to-end integration works as follows:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. HARDWARE CAPTURE LAYER                                                   │
│    Classroom Camera Module captures high-resolution wide-angle frames       │
│    at scheduled attendance intervals and transfers images to host PC.       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. IMAGE ENHANCEMENT & MULTI-EXPOSURE PREPROCESSING                         │
│    • 1.5x Bicubic Upscaling (for frames < 1500px width)                     │
│    • LAB Color Space Conversion + CLAHE (clipLimit=4.0, tileGridSize=4x4)   │
│    • Gamma Correction (γ = 1.5) + 3 Exposure Variants (Normal/Bright/Dark)  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. FACE DETECTION & EMBEDDING EXTRACTION                                    │
│    • MTCNN Multi-Scale Face Detection (image_size=160, confidence > 0.85)   │
│    • InceptionResnetV1 (FaceNet / VGGFace2) 512-D L2-Normalized Embeddings  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. IDENTITY MATCHING, VERIFICATION & LOGGING                                │
│    • Euclidean Distance Matching across 63 Enrolled Classes (< 0.75)        │
│    • Annotated Visual Bounding Boxes (Green = Recognized, Red = Unknown)    │
│    • Automated Attendance Export (.xls / .csv Log)                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Model Selection & Technical Pipeline

- **CNN Architecture Evaluation:** Benchmarked multiple convolutional neural network detectors and embedding backbones to balance multi-face detection sensitivity with inference reliability across 63 distinct classes.
- **Face Detection (`MTCNN`):** Configured with `image_size=160`, `margin=20`, and multi-stage thresholds `[0.6, 0.7, 0.8]`. Only bounding boxes exceeding `prob > 0.85` are passed downstream to eliminate background false detections.
- **Feature Extraction (`InceptionResnetV1` / FaceNet):** Uses VGGFace2-pretrained weights to generate **512-dimensional L2-normalized facial embeddings** (~25–48 reference embeddings stored per enrolled student).
- **Multi-Exposure & Lighting Normalization:** Converts BGR frames into the **LAB color space** to enhance luminance contrast via **CLAHE** and **Gamma correction (`γ = 1.5`)** without distorting color channels, then evaluates **three exposure variants** (`normal`, `alpha=1.3/beta=30` bright, and `alpha=0.8/beta=-20` dark) to capture faces in both backlit and shadowed rows.
- **Threshold Guardrail (`< 0.75`):** Computes Euclidean distances between each detected embedding and all enrolled class embeddings, marking matches below `0.75` as verified identities and labeling anything above as `Unknown`.

---

## 4. Repository Contents & Privacy Note

| File | Description |
| :--- | :--- |
| **`working.ipynb`** | Complete Jupyter Notebook containing dependency setup, student embedding enrollment, LAB/CLAHE/Gamma preprocessing, multi-exposure MTCNN detection, FaceNet recognition, visual bounding-box rendering, and attendance export. |
| **`attendance1.xls`** | Sample automated attendance log exported by the pipeline after processing a classroom capture. |

> **Privacy & Dataset Exclusion Note:** Raw student facial image folders (`Students/`), test classroom photographs, and serialized embedding files (`student_facenet_embeddings.pkl`) are intentionally excluded from this public repository to protect student biometric privacy, and student identifiers in the sample log are anonymized.

---

## 5. Output & Attendance Log Schema

1. **Annotated Visual Output (Rendered in `working.ipynb`):**
   - **Green Bounding Box (`<Student_ID> (<distance>)`):** Verified identity match below the `0.75` Euclidean distance threshold.
   - **Red Bounding Box (`Unknown (<distance>)`):** Unrecognized face or low-confidence match rejected by the threshold guardrail.
2. **Attendance Log (`attendance1.xls`):**
   - Records structured attendance entries generated from the `recognized_students` set, mapping each detected student ID to the session date/timestamp and attendance status (`Present` / `Absent`).

---

## 6. Environment & Reproducibility

To run `working.ipynb` locally on your own dataset:

1. **Install Dependencies (Python 3.9):**
   ```bash
   pip install numpy==1.23.5 opencv-python==4.8.0.76 torch==1.13.1 torchvision==0.14.1 facenet-pytorch==2.5.2 matplotlib==3.7.3
   ```
2. **Organize Local Enrollment Dataset:**
   Create a `Students/` directory in the root folder with at least 5 reference images per student ID:
   ```text
   Students/
   ├── STUDENT_001/
   │   ├── img1.jpg
   │   └── ...
   └── STUDENT_002/
   ```
3. **Run Notebook:** Execute `working.ipynb` sequentially to generate `student_facenet_embeddings.pkl`, run multi-exposure detection/recognition on a classroom frame, and export the attendance sheet.

---

## 7. Limitations & Future Enhancements

- **Current Constraints:** Running MTCNN across three exposure variants on CPU (`torch.device("cpu")`) increases per-frame latency, and extreme side-profile angles or heavy occlusion can push Euclidean distances above the `0.75` threshold.
- **Planned Improvements:**
  - Add Non-Maximum Suppression (NMS) deduplication across the three exposure variants before embedding inference to reduce redundant bounding-box overlays.
  - Enable CUDA GPU acceleration and lightweight edge deployment (`MobileFaceNet`) for real-time video stream processing.
  - Connect attendance exports directly to a relational SQL database (MySQL/PostgreSQL) with automated absence notifications.
