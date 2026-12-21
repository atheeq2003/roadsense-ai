from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
exec(compile((ROOT / 'Python' / '05_feature_engineering.py').read_text(encoding='utf-8'), '05_feature_engineering.py', 'exec'), globals())
tf.keras.utils.set_random_seed(SEED)

# Preprocess neural network inputs

prep = preprocessor()

# Transforming training features

a = prep.fit_transform(X.loc[fit_idx]).astype('float32')

# Transforming validation features

b = prep.transform(X.loc[val_idx]).astype('float32')

# Transforming test features

c = prep.transform(X.loc[test_idx]).astype('float32')

# Defining the MLP model
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1, random_state=SEED)

# Train with equal class samples refreshed each epoch and external validation
rng = np.random.default_rng(SEED)
labels_fit = y.loc[fit_idx].to_numpy()
target_per_class = min(20000, max(np.sum(labels_fit == label) for label in CLASSES))
mlp_history = []
best_mlp_score = -1
for epoch in range(50):
    positions = []
    for label in CLASSES:
        ids = np.flatnonzero(labels_fit == label)
        positions.extend(rng.choice(ids, target_per_class, replace=len(ids) < target_per_class))
    order = rng.permutation(positions)
    mlp.partial_fit(a[order], labels_fit[order], classes=np.array(CLASSES))
    score = f1_score(y.loc[val_idx], mlp.predict(b), average='macro', zero_division=0)
    mlp_history.append({'Loss': mlp.loss_, 'Validation macro F1': score})
    if score > best_mlp_score:
        best_mlp_score = score
        best_mlp = pickle.dumps(mlp)
        best_epoch = epoch
    elif epoch - best_epoch >= 6:
        break
mlp = pickle.loads(best_mlp)

mlp_pred = mlp.predict(c)

# Evaluating the MLP model

mlp_result = evaluate('MLP test', y.loc[test_idx], mlp_pred)

# Saving the trained model

save(mlp, 'mlp_model.pkl')

pd.DataFrame(mlp_history).plot(subplots=True, figsize=(8,5))
plt.tight_layout()
plt.show()

# Encode targets and calculate class weights

label_map = {v: i for i, v in enumerate(CLASSES)}

# Preparing ya

ya = y.loc[fit_idx].map(label_map).to_numpy()

# Preparing yb

yb = y.loc[val_idx].map(label_map).to_numpy()

# Preparing weights

weights = compute_class_weight('balanced', classes=np.arange(3), y=ya)

# Build and compile ANN

ann = Sequential([Input(shape=(a.shape[1],)), Dense(128, activation='relu'), Dense(64, activation='relu'), Dense(32, activation='relu'), Dropout(0.2), Dense(3, activation='softmax')])

ann.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train ANN

h = ann.fit(a,
    ya,
    validation_data=(b, yb),
    epochs=75,
    batch_size=64,
    class_weight=dict(enumerate(weights)),
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)])

ann_pred = np.array(CLASSES)[ann.predict(c, verbose=0).argmax(axis=1)]

ann_result = evaluate('ANN test', y.loc[test_idx], ann_pred)

pd.DataFrame(h.history).plot(subplots=True, figsize=(8, 8))
plt.tight_layout()
plt.show()

# Saving the results

ann.save(MODELS / 'ann_model.keras')

# Saving the results

save(prep, 'dl_preprocessor.pkl')

# Saving the results

pd.DataFrame([mlp_result, ann_result]).to_csv(RESULTS / 'dl_test.csv', index=False)
