import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

FILE_PATH = r"C:\Users\LOQ 15IAX9E\Documents\Tugas Kuliah\Semester 5\Machine Vision\Midterm\archive\emnist-letters-train.csv"

# Data sampling parameters
NUM_CLASSES = 26
SAMPLES_PER_CLASS = 500
TOTAL_SAMPLES = NUM_CLASSES * SAMPLES_PER_CLASS

# HOG parameters
PPC = (8, 8)  
CPB = (2, 2)  

# SVM parameters
SVM_KERNEL = 'linear'  
SVM_C = 1.0        

def fix_orientation(img):
    """Fixes the EMNIST image orientation from the CSV format."""
    img_fixed = np.fliplr(img.T)
    return img_fixed

print("--- Step 1 : Loading Dataset ---")
try:
    print(f"Reading CSV file from : {FILE_PATH}")
    data_frame = pd.read_csv(FILE_PATH, header=None)
    print("CSV file loaded successfully.")
    print(f"Total data loaded : {len(data_frame)} samples")
except FileNotFoundError:
    print(f"ERROR : Filepath or File not found {FILE_PATH}")
    print("Ensure the Filepath is correct. Program will be terminated.")
    exit()

labels_full = data_frame.iloc[:, 0].values
images_flat = data_frame.iloc[:, 1:].values.astype('uint8')

images_raw = images_flat.reshape(-1, 28, 28)
print("Fixing image orientation (rotate & flip)...")
images_full = np.array([fix_orientation(img) for img in images_raw])
print("Image orientation fixed.\n")


print("--- Step 2 : Performing Data Sampling ---")
sampled_images = []
sampled_labels = []

print(f"Taking {SAMPLES_PER_CLASS} samples per class for {NUM_CLASSES} classes...")
for i in range(1, NUM_CLASSES + 1):
    class_indices = np.where(labels_full == i)[0]
    random_indices = np.random.choice(class_indices, SAMPLES_PER_CLASS, replace=False)
    sampled_images.append(images_full[random_indices])
    sampled_labels.append(labels_full[random_indices])

X_data = np.concatenate(sampled_images, axis=0)
y_data = np.concatenate(sampled_labels, axis=0)
print(f"Sampling complete. Total data for this experiment : {X_data.shape[0]} samples.\n")


print("--- Step 3 : HOG Feature Extraction ---")
hog_features = []
start_time = time.time()

print("Processing images for HOG feature extraction...")
for image in X_data:
    features = hog(image, pixels_per_cell=PPC, cells_per_block=CPB, visualize=False, feature_vector=True)
    hog_features.append(features)

X_features = np.array(hog_features)
end_time = time.time()
print(f"HOG extraction finished in {end_time - start_time:.2f} seconds.")
print(f"HOG feature dataset shape : {X_features.shape}\n")


print("--- Step 4 : Model Evaluation with LOOCV ---")
model = SVC(kernel=SVM_KERNEL, C=SVM_C)
print(f"SVM model prepared with kernel ='{SVM_KERNEL}' and C ={SVM_C}")

loo = LeaveOneOut()
print(f"Validation method: Leave-One-Out (will run {TOTAL_SAMPLES} iterations).\n")

print("===============================================================")
print("STARTING LOOCV EVALUATION.....)")
print("The process will take a long time, do not close the application!!!.....")
print("===============================================================")
start_cv_time = time.time()

y_pred = cross_val_predict(model, X_features, y_data, cv=loo, n_jobs=-1)

end_cv_time = time.time()
total_minutes = (end_cv_time - start_cv_time) / 60
print(f"\nLOOCV evaluation finished in {total_minutes:.2f} minutes.\n")

print("--- Step 5 : Displaying Performance Results ---")

# Calculate Accuracy
accuracy = accuracy_score(y_data, y_pred)
print(f"Accuracy: {accuracy * 100:.4f}%\n")

# Display Classification Report (Precision, Recall, F1-Score)
print("Classification Report (Precision, Recall, F1-Score):")
report_labels = list(range(1, NUM_CLASSES + 1))
target_names = [chr(ord('A') + i - 1) for i in report_labels]
report = classification_report(y_data, y_pred, labels=report_labels, target_names=target_names, digits=4)
print(report)

# Create and Display Confusion Matrix
print("Generating Confusion Matrix plot...")
cm = confusion_matrix(y_data, y_pred, labels=report_labels)

plt.figure(figsize=(18, 15))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.title(f'Confusion Matrix (LOOCV - HOG + SVM {SVM_KERNEL.capitalize()})', fontsize=16)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.tight_layout()

try:
    plt.savefig('confusion_matrix_loocv.png', dpi=300)
    print("Confusion Matrix plot saved as 'confusion_matrix_loocv.png'")
except Exception as e:
    print(f"Failed to save plot: {e}")

plt.show()

print("\n=================================================")
print("Name     : Gusti Hakim Thoriq Wicaksono")
print("NIM      : 4212301085")
print("Class    : Mechatronics 5C - Morning")
print("All steps have been completed successfully.")
print("=================================================")