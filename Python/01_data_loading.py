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
raw_df = pd.read_csv(RAW)
raw_df.head()

raw_df.shape
