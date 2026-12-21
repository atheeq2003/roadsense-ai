from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
exec(compile((ROOT / 'Python' / '02_data_cleaning.py').read_text(encoding='utf-8'), '02_data_cleaning.py', 'exec'), globals())
# Saving and loading trained models
import gzip
def save(obj, name):
    with gzip.open(MODELS / name, 'wb', compresslevel=5) as f:
        pickle.dump(obj, f)
def load(name):
    path = MODELS / name
    with path.open('rb') as f:
        compressed = f.read(2) == b'\x1f\x8b'
    with (gzip.open if compressed else open)(path, 'rb') as f:
        return pickle.load(f)

# Evaluating the classification models

def evaluate(name, y, pred):
    print(name, '\n', classification_report(y, pred, labels=CLASSES, zero_division=0))
    sns.heatmap(confusion_matrix(y, pred, labels=CLASSES), annot=True, fmt='d', xticklabels=CLASSES, yticklabels=CLASSES, cmap='Blues')
    plt.title(name)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
    return {'Model': name, 'Accuracy': accuracy_score(y, pred), 'Macro F1': f1_score(y, pred, labels=CLASSES, average='macro', zero_division=0), 'Fatal recall': recall_score(y, pred, labels=CLASSES, average=None, zero_division=0)[0]}

# Reusing the processed Sprint 1 data

df = cleaned_df.drop_duplicates("collision_index").reset_index(drop=True).copy()

# Checking the target labels

assert df.collision_severity_label.isin(CLASSES).all()

# Selecting categorical features

cat = ['road_type_label',
    'weather_conditions_label',
    'road_surface_conditions_label',
    'light_conditions_label',
    'urban_or_rural_area_label',
    'junction_detail_label',
    'day_of_week_label',
    'season']

# Selecting numerical features

num = ['speed_limit',
    'number_of_vehicles',
    'hour',
    'month',
    'is_weekend',
    'is_rush_hour',
    'is_night',
    'is_high_speed',
    'is_wet_road',
    'is_single_vehicle',
    'is_adverse_weather']

# Shared feature functions are already provided in root features.py.

# Preparing the input features using the shared module
import importlib
import features
importlib.reload(features)
from features import engineer, clean_text
X = engineer(df)

# Selecting the target variable

y = df.collision_severity_label

# Splitting the dataset into training and testing sets

train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=y)

# Creating the validation set

fit_idx, val_idx = train_test_split(train_idx,
    test_size=0.2,
    random_state=SEED,
    stratify=y.loc[train_idx])

# Defining the preprocessing steps

def preprocessor():
    return ColumnTransformer([('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat), ('numeric', StandardScaler(), num)])

# Preprocessing and dataset export

print(X.shape, y.value_counts())

# Displaying the results

display(X.head())

# Saving the results

X.assign(collision_severity_label=y).to_csv(RESULTS / 'engineered_collisions.csv', index=False)
