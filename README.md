# AI-Based Real-Time Classroom Attendance System

An automated computer vision and hardware-integrated attendance logging system designed to detect and recognize up to **63 student identities** simultaneously from classroom camera captures under varying indoor lighting conditions.

---

## System Architecture & Workflow

```text
[Classroom Camera Capture]
          │
          ▼
[Image Upscaling (1.5x Bicubic) & LAB-Space CLAHE + Gamma Enhancement]
          │
          ▼
[Multi-Exposure Variant Generation (Normal, Over-Exposed, Under-Exposed)]
          │
          ▼
[MTCNN Multi-Scale Face Detection (Confidence > 0.85)]
          │
          ▼
[InceptionResnetV1 (FaceNet / VGGFace2) 512-D L2-Normalized Embeddings]
          │
          ▼
[Euclidean Distance Matching Against Enrolled Student Embeddings (Threshold < 0.75)]
          │
          ▼
[Annotated Verification Image + Automated Attendance Log Export (.xls / .csv)]
