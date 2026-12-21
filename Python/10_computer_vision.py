from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
# Importing the required libraries

from pathlib import Path
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, RandomFlip, RandomBrightness
from tensorflow.keras.callbacks import EarlyStopping
import cv2
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
import nltk
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
import subprocess
import sys
from IPython.display import display

# Defining the dataset and output paths

ROOT = Path.cwd()
if ROOT.name == 'Notebooks':
    ROOT = ROOT.parent
import os
os.chdir(ROOT)
DATA = next((ROOT / name for name in ['Datasets', 'Dataset'] if (ROOT / name).is_dir()), ROOT)
MODELS = ROOT / 'Models'
RESULTS = ROOT / 'Results'

for folder in [MODELS, RESULTS]:
    folder.mkdir(exist_ok=True)

raw_name = 'dft-road-casualty-statistics-collision-2025.csv'
RAW = next((folder / raw_name for folder in [ROOT, ROOT / 'Dataset', ROOT / 'Datasets'] if (folder / raw_name).is_file()), None)
if RAW is None:
    raise FileNotFoundError('Place the original raw collision CSV in Dataset, Datasets or beside the notebook.')
CSV = RESULTS / 'eda_recreated.csv'
SEED = 42
CLASSES = ['Fatal', 'Serious', 'Slight']
# Defining the road surface dataset path
IMAGE_CLASSES = ['Dry', 'Wet', 'Snow', 'Ice', 'Standing Water']
relative_image_path = Path('Road Surface Image Dataset with Detailed Annotations') / 'dataset(v2)' / 'dataset'
# Searching the project directory and its parent
search_paths = [ROOT, DATA, ROOT.parent, ROOT.parent / 'Dataset', ROOT.parent / 'Datasets']
IMAGE_ROOT = next(
    (base / relative_image_path for base in search_paths
     if (base / relative_image_path / 'train-set').is_dir()),
    None
)

if IMAGE_ROOT is None:
    print('RSCD train-set not found; CV will be skipped. Checked:', search_paths)
    IMAGE_ROOT = ROOT / relative_image_path
train_path = IMAGE_ROOT / 'train-set'
test_path = IMAGE_ROOT / 'test-set'
print('Training folder:', train_path)
print('Official test folder available:', test_path.is_dir())

# Mapping the original folder names to the five surface classes
def surface_label(name):
    name = name.lower().replace('-', '_')
    if name.startswith('dry_'):
        return 'Dry'
    if name.startswith('wet_'):
        return 'Wet'
    if name.startswith('water_'):
        return 'Standing Water'
    return {'fresh_snow': 'Snow', 'ice': 'Ice'}.get(name)

# Collecting image paths without changing the original dataset
records = []
for folder in sorted(train_path.glob('*')):
    label = surface_label(folder.name)
    if folder.is_dir() and label is not None:
        for path in sorted(folder.rglob('*')):
            if path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                # Group by acquisition date when the filename starts with YYYYMMDD
                prefix = path.stem[:8]
                date = pd.to_datetime(prefix, format='%Y%m%d', errors='coerce')
                group = prefix if pd.notna(date) else 'unknown_date'
                records.append((path, label, group))
image_df = pd.DataFrame(records, columns=['path', 'label', 'group'])
images_available = not image_df.empty
if images_available:
    display(image_df.groupby('label').size().reindex(IMAGE_CLASSES, fill_value=0))
else:
    print('CV skipped: extracted RSCD train-set not found.')

# Splitting the dataset by acquisition group

if images_available:
    display(pd.crosstab(image_df.group, image_df.label))
    split_found = False
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.30, random_state=SEED)
    for train_idx_img, hold_idx_img in splitter.split(image_df, groups=image_df.group):
        train_images = image_df.iloc[train_idx_img]
        hold_images = image_df.iloc[hold_idx_img]
        if set(train_images.label) != set(IMAGE_CLASSES):
            continue
        if hold_images.group.nunique() < 2:
            continue
        inner = GroupShuffleSplit(n_splits=20, test_size=0.5, random_state=SEED)
        for val_idx_img, test_idx_img in inner.split(hold_images, groups=hold_images.group):
            val_images = hold_images.iloc[val_idx_img]
            test_images = hold_images.iloc[test_idx_img]
            if set(val_images.label) == set(test_images.label) == set(IMAGE_CLASSES):
                split_found = True
                break
        if split_found:
            break
    images_available = split_found
    if not split_found:
        print('CV skipped: no date-disjoint split covering all five classes was found.')

# Sampling images from each surface class
if images_available:
    def sample_images(frame, limit):
        return pd.concat([group.sample(min(limit, len(group)), random_state=SEED)
                          for _, group in frame.groupby('label')], ignore_index=True)

    train_images = sample_images(train_images, 2000)
    val_images = sample_images(val_images, 150)
    test_images = sample_images(test_images, 150)
    assert not set(train_images.group) & set(val_images.group)
    assert not set(train_images.group) & set(test_images.group)
    assert not set(val_images.group) & set(test_images.group)
    counts = pd.concat([frame.label.value_counts().rename(name) for name, frame in
                        [('Train', train_images), ('Validation', val_images), ('Test', test_images)]], axis=1)
    display(counts.reindex(IMAGE_CLASSES))
    counts.to_csv(RESULTS / 'cv_split_counts.csv')
    counts.plot.bar(figsize=(10, 5))
    plt.ylabel('Number of Images')
    plt.xticks(rotation=0)
    plt.show()

# Reading and preprocessing the images
def read_images(frame):
    images, labels = [], []
    for row in frame.itertuples(index=False):
        image = cv2.imread(str(row.path))
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images.append(cv2.resize(image, (128, 128)))
        labels.append(IMAGE_CLASSES.index(row.label))
    return np.asarray(images, dtype='float32') / 255.0, np.asarray(labels, dtype='int64')

if images_available:
    im_train, it = read_images(train_images)
    im_val, iv = read_images(val_images)
    im_test, ie = read_images(test_images)
    images_available = all(set(labels) == set(range(5)) for labels in [it, iv, ie])
    if not images_available:
        print('CV skipped: unreadable images removed a required class.')

# Visualizing sample road surface images
if images_available:
    fig, axes = plt.subplots(1, 5, figsize=(15, 4))
    for i, ax in enumerate(axes):
        ax.imshow(im_train[np.where(it == i)[0][0]])
        ax.set_title(IMAGE_CLASSES[i])
        ax.axis('off')
    plt.tight_layout()
    plt.show()

# Initializing the CNN model
if images_available:
    tf.keras.utils.set_random_seed(SEED)
    cnn = Sequential([
        Input(shape=(128, 128, 3)),
        RandomFlip("horizontal"),
        RandomBrightness(0.08, value_range=(0, 1)),
        Conv2D(16, 3, activation='relu'),
        MaxPooling2D(),
        Conv2D(32, 3, activation='relu'),
        MaxPooling2D(),
        Conv2D(64, 3, activation='relu'),
        MaxPooling2D(),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(5, activation='softmax')
    ])
    cnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    cnn.summary()

# Training the CNN model
if images_available:
    hist = cnn.fit(im_train, it, validation_data=(im_val, iv), epochs=50,
                   batch_size=32, callbacks=[EarlyStopping(patience=7, restore_best_weights=True)])

# Predicting the surface classes of held-out patches
if images_available:
    ip = cnn.predict(im_test, verbose=0).argmax(axis=1)

# Evaluating the CNN model
if images_available:
    print(classification_report(ie, ip, labels=range(5), target_names=IMAGE_CLASSES, zero_division=0))
    cv_metrics = pd.DataFrame([{'Evaluation': 'Date-grouped internal holdout',
                                'Accuracy': accuracy_score(ie, ip),
                                'Macro F1': f1_score(ie, ip, average='macro')}])
    display(cv_metrics)

# Visualizing the confusion matrix
if images_available:
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix(ie, ip, labels=range(5)), annot=True, fmt='d',
                xticklabels=IMAGE_CLASSES, yticklabels=IMAGE_CLASSES)
    plt.xlabel('Predicted Class')
    plt.ylabel('Actual Class')
    plt.title('CNN Confusion Matrix')
    plt.show()

# Visualizing training and validation performance
if images_available:
    pd.DataFrame(hist.history).plot(subplots=True, figsize=(9, 8))
    plt.tight_layout()
    plt.show()

# Saving the trained CNN model and evaluation results
if images_available:
    MODELS.mkdir(parents=True, exist_ok=True)
    cnn_model_path = MODELS / 'cnn_model.keras'
    cnn.save(cnn_model_path)
    cv_metrics.to_csv(RESULTS / 'cv_test.csv', index=False)
    print('CNN model saved:', cnn_model_path.resolve())
    print('Model available:', cnn_model_path.is_file())
else:
    for stale in [MODELS / 'cnn_model.keras', RESULTS / 'cv_test.csv', RESULTS / 'cv_split_counts.csv']:
        if stale.is_file():
            stale.unlink()
    print('CNN unavailable: stale CNN exports removed. Check image distribution and grouped split.')
