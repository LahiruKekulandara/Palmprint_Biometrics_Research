from google.colab import drive # import google drive
drive.mount('/content/drive') # mount google drive for read/write files there

import os # for import file paths
import cv2 # for image processing
import numpy as np # for numeric operations & array handling
import pandas as pd # for CSV handling

IMG_SIZE = 224 # image dimension for inputs
IMAGE_PATH = "/content/drive/My Drive/Colab Notebooks/images/" # path to original image dataset in google drive
CSV_PATH = "/content/drive/My Drive/Colab Notebooks/Formatted_HandInfo.csv" # path to dataset CSV in google drive

NORMAL_NPZ = "/content/drive/My Drive/Colab Notebooks/hand_dataset_normal.npz" # path original hand dataset save to google drive
FORENSIC_NPZ = "/content/drive/My Drive/Colab Notebooks/hand_dataset_new_forensic.npz" # path forensic hand dataset save to google drive

def preprocess_normal(image_path): # function to preprocess normal grayscale images
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE) # read the image in grayscale model
    if img is None: # skip if image is not exit
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) # resize images
    img = img / 255.0 # normalize pixel value
    return img.reshape(IMG_SIZE, IMG_SIZE, 1) # reshape images

def preprocess_forensic(img_path): # function to preprocess forensic-style images
    image = cv2.imread(img_path) # read the image in RGB model
    if image is None: # skip if image is not exit
        return None

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB) # convert image RBG to LAB color space
    l, a, b = cv2.split(lab) # splite into separate L, A, B channels
    l = cv2.equalizeHist(l) # enhances contrast of the L (Light) channel using hist. equalization
    lab = cv2.merge((l, a, b)) # merge enhanced L with A & B
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) # convert enhanced LAB image to RGB color space

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # convert image to grayscale
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray) # applies CLAHE to the grayscale image# create a CLAHE object for contrast enhancement

    edges = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2
        ) # adaptive thresholding

    edges = cv2.bitwise_not(edges) # inverts edges
    edges_smooth = cv2.medianBlur(edges, 3) # smooths binary edges with median filter
    texture = cv2.addWeighted(edges_smooth, 0.6, enhanced, 0.4, 0) # texture details bleand edges 60% and enhanced grayscale 40%

    mask = edges_smooth > 0 # create binary mask
    black_bg_result = np.zeros_like(texture) # add black background
    black_bg_result[mask] = texture[mask] # keep only masked texture

    forensic_resized = cv2.resize(black_bg_result, (IMG_SIZE, IMG_SIZE)) # resize image
    forensic_3ch = cv2.cvtColor(forensic_resized, cv2.COLOR_GRAY2BGR) # convert grayscale to RGB

    return forensic_3ch / 255.0 # normalized pixels to range 0-1

print("Loading CSV...") # print statement
df = pd.read_csv(CSV_PATH) # load CSV

normal_images, forensic_images, y_gender, y_age = [], [], [], [] # initializes emply lists for dataset

print("Processing images for both styles...") # print statement
for _, row in df.iterrows(): # loop through each row of CSV file
    path = os.path.join(IMAGE_PATH, row['ImageName']) # create full image path from filename
    norm_img = preprocess_normal(path) # preprocess image in normal styles
    for_img = preprocess_forensic(path) # preprocess image in forensic styles
    if norm_img is not None and for_img is not None: # ensure both preprocessed successfull
        normal_images.append(norm_img) # appends normal preprocessed image
        forensic_images.append(for_img) # appends forensic preprocessed image
        y_gender.append(row['GenderCode']) # appends gender lables
        y_age.append(row['AgeClass']) # appends age lables
    else: # get warning if image not processed
        print(f"Warning: Skipped {row['ImageName']} due to missing image")

normal_images = np.array(normal_images, dtype=np.float32) # store normal image into NumPy array
forensic_images = np.array(forensic_images, dtype=np.float32) # store forensic image into NumPy array
y_gender = np.array(y_gender, dtype=np.int32)  # store gender labels into NumPy array
y_age = np.array(y_age, dtype=np.int32)  # store age labels into NumPy array

print("Saving normal dataset...") # print statement
np.savez_compressed(NORMAL_NPZ, X=normal_images, y_gender=y_gender, y_age=y_age) # save normal dataset into compressed .npz file as NORMAL_NPZ
print(f"Saved normal dataset to {NORMAL_NPZ}") # print statement

print("Saving forensic dataset...") # print statement
np.savez_compressed(FORENSIC_NPZ, X=forensic_images, y_gender=y_gender, y_age=y_age) # save forensic dataset into compressed .npz file as FORENSIC_NPZ
print(f"Saved forensic dataset to {FORENSIC_NPZ}") # print statement

print("Both datasets saved successfully!") # print statement