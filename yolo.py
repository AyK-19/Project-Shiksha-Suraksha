from ultralytics import YOLO
import cv2

# 1. Load a pre-trained model (it will download automatically on first run)
model = YOLO("yolo11n.pt") 

# 2. Run detection on an image
# Replace 'bus.jpg' with a photo you have in your folder
results = model.predict(source="https://ultralytics.com/images/bus.jpg", save=True, show=True)

# 3. Print where the results were saved
print("Detection complete. Check the 'runs/' folder for your output.")