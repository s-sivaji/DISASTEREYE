from ultralytics import YOLO

model = YOLO("yolo26n.pt")

results = model.predict(
    "https://ultralytics.com/images/bus.jpg",
    save=True
)

print("YOLO Detection Successful!")

for result in results:
    for box in result.boxes:
        cls = int(box.cls[0])
        confidence = float(box.conf[0])
        print(model.names[cls], round(confidence * 100, 2), "%")