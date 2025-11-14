import os

base_dir = r"C:\Users\manisha dhangar\OneDrive\Desktop\AgroAI\data\PlantVillage"
for root, dirs, files in os.walk(base_dir):
    for file in files:
        print("File found:", os.path.join(root, file))