from ultralytics import YOLO

model = YOLO("yolov8s-cls.pt")

model.train(
    data="dataset",
    epochs=50,
    imgsz=224,
    batch=8,
    patience=10,
    name="quantumx_model"
)