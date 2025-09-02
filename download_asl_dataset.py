import os
import zipfile
import urllib.request

# URL for the ASL Alphabet dataset (Kaggle mirror, public domain)
DATASET_URL = 'https://github.com/ardamavi/Sign-Language-Digits-Dataset/archive/refs/heads/master.zip'
DATASET_ZIP = 'asl_dataset.zip'
EXTRACT_DIR = 'asl_dataset'

# Download the dataset
print('Downloading ASL dataset...')
urllib.request.urlretrieve(DATASET_URL, DATASET_ZIP)
print('Download complete.')

# Extract the dataset
print('Extracting dataset...')
with zipfile.ZipFile(DATASET_ZIP, 'r') as zip_ref:
    zip_ref.extractall(EXTRACT_DIR)
print('Extraction complete.')

# Clean up zip file
os.remove(DATASET_ZIP)
print('Dataset is ready in the asl_dataset directory.')
