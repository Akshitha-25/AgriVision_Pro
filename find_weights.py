import os

project_root = r"C:\Users\akshitha\OneDrive\Documents\Project5_Ag_Crop and weed detection"

for root, dirs, files in os.walk(project_root):
    if "best.pt" in files:
        print("FOUND WEIGHTS AT:")
        print(os.path.join(root, "best.pt"))