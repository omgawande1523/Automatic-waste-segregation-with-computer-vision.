from ultralytics import YOLO

model = YOLO("runs/classify/quantumx_model/weights/best.pt")
results = model.val(data="path/to/your/dataset/")

print("="*40)
print(f"Top-1 Accuracy : {results.top1:.4f} ({results.top1*100:.2f}%)")
print(f"Top-5 Accuracy : {results.top5:.4f} ({results.top5*100:.2f}%)")
print("="*40)