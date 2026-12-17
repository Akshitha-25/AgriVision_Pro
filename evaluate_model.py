import os
from ultralytics import YOLO

# Updated exact path found by the search script
model_path = r'C:\Users\akshitha\OneDrive\Documents\Project5_Ag_Crop and weed detection\runs\detect\sesame_weed_yolov8n-3\weights\best.pt'
dataset_path = r'C:\Users\akshitha\OneDrive\Documents\Project5_Ag_Crop and weed detection\dataset\dataset.yaml'
test_images_dir = r'C:\Users\akshitha\OneDrive\Documents\Project5_Ag_Crop and weed detection\dataset\test\images'
output_dir = r'C:\Users\akshitha\OneDrive\Documents\Project5_Ag_Crop and weed detection\runs\detect\test_predictions'

# Load trained weights
model = YOLO(model_path)

# 1. Evaluate performance on validation set
print("--- Evaluating Model Metrics ---")
metrics = model.val(data=dataset_path)
print(f"mAP50-95: {metrics.box.map}")
print(f"mAP50:    {metrics.box.map50}")

# 2. Run inference on test set images
print("\n--- Running Predictions on Test Set ---")
results = model.predict(
    source=test_images_dir,
    conf=0.25,
    save=True,
    project=output_dir,
    name='results'
)

print(f"\nEvaluation complete! Annotated images saved to: {output_dir}\\results")