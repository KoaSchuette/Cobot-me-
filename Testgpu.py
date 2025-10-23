import torch
from ultralytics import YOLO

print("=== Torch GPU Check ===")
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device count:", torch.cuda.device_count())
    print("Device name:", torch.cuda.get_device_name(0))
else:
    print("⚠️ No GPU detected. Check your CUDA install or drivers.")

print("\n=== Ultralytics Test ===")
try:
    model = YOLO("yolov8n.pt")  # small model for a quick test
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    print("Model loaded successfully.")
    results = model.predict(source=torch.zeros((1, 3, 640, 640)), device="cuda" if torch.cuda.is_available() else "cpu", verbose=False)
    print("Inference ran successfully ✅")
except Exception as e:
    print("❌ Ultralytics test failed:", e)
