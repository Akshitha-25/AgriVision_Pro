from ultralytics import YOLO    

def train_model():
    # Load a pre-trained YOLOv8 Nano model (lightweight & fast for edge deployment)
    model = YOLO('yolov8n.pt')

    # Train the model on your dataset
    results = model.train(
        data='dataset/dataset.yam  l', # Path to your dataset configuration
        epochs=50,                  # Number of training rounds (adjust based on performance)
        imgsz=512,                  # Image size matching your dataset
        batch=16,                   # Adjust based on your GPU memory
        workers=4,
        name='sesame_weed_yolov8n'  # Output folder name under runs/detect/
    )

    print("Training complete! Model saved in runs/detect/sesame_weed_yolov8n/weights/best.pt")

if __name__ == '__main__':
    train_model()