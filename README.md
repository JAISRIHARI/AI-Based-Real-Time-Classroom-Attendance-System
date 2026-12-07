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
