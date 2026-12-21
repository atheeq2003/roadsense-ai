from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
exec(compile((ROOT / 'Python' / '05_feature_engineering.py').read_text(encoding='utf-8'), '05_feature_engineering.py', 'exec'), globals())
validation = []
fitted = {}

# Majority-class baseline
baseline_label = y.loc[fit_idx].mode().iloc[0]
baseline_result = evaluate('Majority baseline', y.loc[val_idx], np.repeat(baseline_label, len(val_idx)))

# Select simple model parameters using validation macro F1
tuning_results = []
def tune_model(name, pipeline, ids, candidates):
    best_score = -1
    for params in candidates:
        candidate = clone(pipeline).set_params(**params)
        candidate.fit(X.loc[ids], y.loc[ids])
        score = f1_score(y.loc[val_idx], candidate.predict(X.loc[val_idx]), average='macro', zero_division=0)
        tuning_results.append({'Model': name, 'Parameters': str(params), 'Macro F1': score})
        if score > best_score:
            best_score, selected = score, candidate
    return selected

# Initializing the model

logistic_regression = Pipeline([
    ("prep", preprocessor()),
    ("model", LogisticRegression(max_iter=500, class_weight='balanced'))
])

# Training the model

ids = fit_idx
logistic_regression = tune_model('Logistic Regression', logistic_regression, ids, [{'model__C': c, 'model__class_weight': w} for c in [0.1, 1, 10] for w in [None, 'balanced']])

# Predicting collision severity

logistic_regression_pred = logistic_regression.predict(X.loc[val_idx])

# Evaluating the model

fitted['Logistic Regression'] = logistic_regression
validation.append(evaluate('Logistic Regression', y.loc[val_idx], logistic_regression_pred))

# Initializing the model

knn = Pipeline([
    ("prep", preprocessor()),
    ("model", KNeighborsClassifier(n_neighbors=7))
])

# Training the model

ids = fit_idx
if len(ids) > 20000:
    ids, _ = train_test_split(ids, train_size=20000, stratify=y.loc[ids], random_state=SEED)
knn = tune_model('KNN', knn, ids, [{'model__n_neighbors': k} for k in [3, 5, 7, 9]])

# Predicting collision severity

knn_pred = knn.predict(X.loc[val_idx])

# Evaluating the model

fitted['KNN'] = knn
validation.append(evaluate('KNN', y.loc[val_idx], knn_pred))

# Initializing the model

decision_tree = Pipeline([
    ("prep", preprocessor()),
    ("model", DecisionTreeClassifier(max_depth=15, class_weight='balanced', random_state=SEED))
])

# Training the model

ids = fit_idx
decision_tree = tune_model('Decision Tree', decision_tree, ids, [{'model__max_depth': d, 'model__class_weight': w} for d in [5, 10, 15, 20] for w in [None, 'balanced']])

# Predicting collision severity

decision_tree_pred = decision_tree.predict(X.loc[val_idx])

# Evaluating the model

fitted['Decision Tree'] = decision_tree
validation.append(evaluate('Decision Tree', y.loc[val_idx], decision_tree_pred))

# Initializing the model

random_forest = Pipeline([
    ("prep", preprocessor()),
    ("model", RandomForestClassifier(n_estimators=100, max_depth=18, class_weight='balanced', random_state=SEED, n_jobs=-1))
])

# Training the model

ids = fit_idx
random_forest = tune_model('Random Forest', random_forest, ids, [{'model__max_depth': d, 'model__class_weight': w} for d in [10, 18] for w in [None, 'balanced']])

# Predicting collision severity

random_forest_pred = random_forest.predict(X.loc[val_idx])

# Evaluating the model

fitted['Random Forest'] = random_forest
validation.append(evaluate('Random Forest', y.loc[val_idx], random_forest_pred))

# Initializing the model

svm = Pipeline([
    ("prep", preprocessor()),
    ("model", SVC(class_weight='balanced', probability=False, random_state=SEED))
])

# Training the model

ids = fit_idx
if len(ids) > 20000:
    ids, _ = train_test_split(ids, train_size=20000, stratify=y.loc[ids], random_state=SEED)
svm = tune_model('SVM', svm, ids, [{'model__C': c, 'model__class_weight': w} for c,w in [(0.1,'balanced'),(1,'balanced'),(1,None)]])

# Predicting collision severity

svm_pred = svm.predict(X.loc[val_idx])

# Evaluating the model

fitted['SVM'] = svm
validation.append(evaluate('SVM', y.loc[val_idx], svm_pred))

comparison = pd.DataFrame(validation)
display(comparison.sort_values('Macro F1', ascending=False))
display(pd.DataFrame([baseline_result]))
pd.DataFrame(tuning_results).to_csv(RESULTS / 'ml_tuning.csv', index=False)

comparison.set_index("Model")[["Accuracy", "Macro F1", "Fatal recall"]].plot.bar(figsize=(10, 5))
plt.tight_layout()
plt.show()

# Selecting the best performing model

best_name = comparison.loc[comparison['Macro F1'].idxmax(), 'Model']

# Retrieving the selected model

best = fitted[best_name]

# Model selection and cross-validation

cv_ids = fit_idx

if len(cv_ids) > 12000:
    cv_ids, _ = train_test_split(cv_ids, train_size=12000, stratify=y.loc[cv_ids], random_state=SEED)

# Preparing cv

cv = cross_val_score(best,
    X.loc[cv_ids],
    y.loc[cv_ids],
    cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
    scoring='f1_macro')

# Displaying the results

print('Selected:', best_name, 'CV macro F1 (up to 12,000 training rows):', cv)

# Refit the selected configuration before final testing
refit_ids = train_idx
if best_name in ['KNN', 'SVM'] and len(refit_ids) > 20000:
    refit_ids, _ = train_test_split(refit_ids, train_size=20000, stratify=y.loc[refit_ids], random_state=SEED)
best = clone(best).fit(X.loc[refit_ids], y.loc[refit_ids])
ml_test = evaluate(best_name + ' test', y.loc[test_idx], best.predict(X.loc[test_idx]))
baseline_test = evaluate('Majority baseline test', y.loc[test_idx], np.repeat(baseline_label, len(test_idx)))

# Saving the results

comparison.to_csv(RESULTS / 'ml_validation.csv', index=False)

# Saving the results

pd.DataFrame([ml_test, baseline_test]).to_csv(RESULTS / 'ml_test.csv', index=False)

# Saving the results

save(best, 'best_ml_model.pkl')

# Saving the results

save(best.named_steps['prep'], 'ml_preprocessor.pkl')

# Random forest feature importance

rf = fitted['Random Forest']

# Preparing importance

importance = pd.Series(rf.named_steps['model'].feature_importances_, index=rf.named_steps['prep'].get_feature_names_out()).nlargest(15)

importance.sort_values().plot.barh(figsize=(9, 6))
plt.title("Random forest feature importance")
plt.tight_layout()
plt.show()
