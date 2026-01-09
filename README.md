# MedVision AI  
AI-powered Chest X-Ray Analysis System

## Project Summary
MedVision AI is an artificial intelligence–based system developed to assist in the analysis of chest X-ray images.  
The project focuses on **automated classification** and **visual explainability**, aiming to support clinical decision-making workflows.

The system classifies chest X-rays into:
- Normal
- Bacterial Pneumonia
- Viral Pneumonia

Additionally, Grad-CAM++ heatmaps are generated to highlight image regions influencing the model’s predictions.

---

## Why This Project?
Chest X-ray interpretation is a time-sensitive and experience-dependent task.  
This project was developed to explore how deep learning models can:
- Assist clinicians in identifying pneumonia patterns
- Reduce missed findings
- Improve interpretability through visual explanations

---

## Technical Overview
- **Framework:** PyTorch
- **Model:** ResNet50 (ImageNet pretrained)
- **Classification:** 3-class softmax output
- **Explainability:** Grad-CAM++
- **Deployment:** Hugging Face Spaces (Gradio demo)

---

## Live Demo
An interactive demo is available:

🔗 https://eralpcebeci-EralpCebeciMedVision.hf.space

Users can upload chest X-ray images and receive:
- Class probabilities
- Risk estimation
- Heatmap visualization

---

## What I Worked On
This project was developed end-to-end, including:
- Dataset collection and preprocessing
- Model training and evaluation
- Decision logic and uncertainty handling
- Explainable AI integration
- Web-based deployment

---

## Disclaimer
This system is developed for **research and educational purposes only**  
and is **not intended for clinical diagnosis**.

---

## Author
**Eralp Cebeci**  
Management Information Systems  
Karadeniz Technical University
