from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
exec(compile((ROOT / 'Python' / '05_feature_engineering.py').read_text(encoding='utf-8'), '05_feature_engineering.py', 'exec'), globals())
# Text preprocessing is shared with the dashboard
from features import clean_text

# Checking the text preprocessing
print(clean_text("Two vehicles collided on a wet road."))

# Generate varied descriptions using only known input fields
def describe(r):
    context = f"Speed limit {r.speed_limit} mph. Weather {r.weather_conditions_label}. Surface {r.road_surface_conditions_label}. Lighting {r.light_conditions_label}. Hour {r.hour}. Day {r.day_of_week_label}. Junction {r.junction_detail_label}."
    starts = [f"{r.number_of_vehicles} vehicles collided on a {r.urban_or_rural_area_label} {r.road_type_label}.",
              f"A crash involving {r.number_of_vehicles} vehicles occurred on a {r.road_type_label} in a {r.urban_or_rural_area_label} area.",
              f"Road accident in a {r.urban_or_rural_area_label} area on a {r.road_type_label}, involving {r.number_of_vehicles} vehicles."]
    return starts[int(r.name) % len(starts)] + ' ' + context

# Prepare text inputs

texts = df.apply(describe, axis=1)

# Saving the results

pd.DataFrame({'collision_description': texts, 'collision_severity': y}).to_csv(RESULTS / 'collision_descriptions.csv', index=False)

# Preprocessing the collision descriptions

processed = texts.map(clean_text)

# Creating the NLP classification pipeline

nlp = Pipeline([('vectorizer', CountVectorizer(ngram_range=(1, 2), min_df=2)), ('model', LogisticRegression(max_iter=500, class_weight='balanced'))])

# Training the NLP model

nlp.fit(processed.loc[fit_idx], y.loc[fit_idx])

# Evaluating on the validation set

evaluate('NLP validation', y.loc[val_idx], nlp.predict(processed.loc[val_idx]))

# Evaluating on the testing set

nr = evaluate('NLP test', y.loc[test_idx], nlp.predict(processed.loc[test_idx]))

# Saving the NLP model

save(nlp, 'nlp_model.pkl')

# Saving the evaluation results

pd.DataFrame([nr]).to_csv(RESULTS / 'nlp_test.csv', index=False)

# Illustrative natural-language examples (not labelled evaluation data)
for text in ['Two cars crashed on a slippery rural road at night', 'A truck collided with a car during heavy rain']:
    print(text, '->', nlp.predict([clean_text(text)])[0])
