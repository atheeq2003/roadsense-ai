from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
exec(compile((ROOT / 'Python' / '05_feature_engineering.py').read_text(encoding='utf-8'), '05_feature_engineering.py', 'exec'), globals())
# Train and predict

reg = Pipeline([('prep', preprocessor()), ('model', LinearRegression())])

# Preparing target

target = df.number_of_casualties

reg.fit(X.loc[fit_idx], target.loc[fit_idx])

# Preparing pred

pred = reg.predict(X.loc[test_idx])

# Preparing actual

actual = target.loc[test_idx]

# Evaluate and save

metrics = {'MAE': mean_absolute_error(actual, pred),
    'MSE': mean_squared_error(actual, pred),
    'RMSE': np.sqrt(mean_squared_error(actual, pred)),
    'R2': r2_score(actual, pred)}

# Displaying the results

print(metrics)

# Visualizing the results

plt.scatter(actual, pred, alpha=0.15)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.show()

# Saving the results

save(reg, 'regression.pkl')

baseline_pred = np.repeat(target.loc[fit_idx].mean(), len(actual))
baseline_metrics = {'MAE': mean_absolute_error(actual, baseline_pred), 'MSE': mean_squared_error(actual, baseline_pred), 'RMSE': np.sqrt(mean_squared_error(actual, baseline_pred)), 'R2': r2_score(actual, baseline_pred)}
pd.DataFrame([{'Model':'Linear Regression', **metrics}, {'Model':'Mean baseline', **baseline_metrics}]).to_csv(RESULTS / 'regression.csv', index=False)
display(pd.read_csv(RESULTS / 'regression.csv'))
