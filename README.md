# BiggerGait Model's Deployment Guide for Extracting Gait Embedding

This document provides a comprehensive step-by-step guide to export BiggerGait model to ```ONNX```, ```TorchScript``` and inference.

---

## 1. Environment Setup

Create a virtual environment and install the necessary libraries:

```bash
conda create -n gait_embedding python=3.10 -y
conda activate gait_embedding
pip install -r requirements.txt
```
---

## 2. Export to ONNX

```bash
# Backbone
python backbone_convert.py --config configs/biggergait/biggergait__DINOv2_CCPG.yaml --checkpoint pretrained_LVMs/MaskBranch_vits14.pt --dinov2_path pretrained_LVMs/dinov2-small --output weights

# Gait Embedding Model
python gaitnet_test1_convert.py --config configs/biggergait/biggergait__DINOv2_CCPG.yaml --checkpoint output/CCPG/BiggerGait__DINOv2/BiggerGait__Dinov2/checkpoints/BiggerGait__Dinov2-30000.pt --output weights

```
---

## 3. Export to TorchScript

```bash
python torchscript_export.py --config configs/biggergait/biggergait__DINOv2_CCPG.yaml --checkpoint output/CCPG/BiggerGait__DINOv2/BiggerGait__Dinov2/checkpoints/BiggerGait__Dinov2-30000.pt --output weights/BiggerGait__Dinov2.pt

```

---

## 4. Inference

```bash
python main.py
```

## Reference:
1. [OpenGait](https://github.com/ShiqiYu/OpenGait)
