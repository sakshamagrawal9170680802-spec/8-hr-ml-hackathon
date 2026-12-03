import cv2
import os
import numpy as np

IMG_DIR = "ML-M1_road_tiles/images"
RESULT_DIR = "ML-M1_road_tiles/masks"

# os is a library that contains function listdir that returns every file in given directory in form of list
img_files = sorted(os.listdir(IMG_DIR))
result_files = sorted(os.listdir(RESULT_DIR))

# here os.path.join joins imgdir and imgfiles[0] name together giving relative path of file and cv2.imread reads files and returns a numpy array containing pixel information here (512,512,3)
# note cv2 reads in BGR format not RGB format
sample_img = cv2.imread(os.path.join(IMG_DIR, img_files[0]))
# cv2.IMREAD_GRAYSCALE tells OpenCV to load the image as a single-channel grayscale image. so shape (512,512)
sample_result = cv2.imread(os.path.join(RESULT_DIR, result_files[0]), cv2.IMREAD_GRAYSCALE)

# it prints all unique values present in numpy array
print(np.unique(sample_result))

correct = 1
for result_file in result_files:
    result_path = os.path.join(RESULT_DIR, result_file)
    sample_result = cv2.imread(result_path, cv2.IMREAD_GRAYSCALE)
    if sample_result is None:
        correct = 0
        print("could not read image:", result_path)
        continue

    sample_result_unique = sorted(np.unique(sample_result))
    for k in sample_result_unique:
        if k != 255 and k != 0:
            correct = 0
            print("anomaly in", result_path, "having a pixel of", k)

if correct == 1:
    print("everything is fine")