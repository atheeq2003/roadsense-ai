from pathlib import Path
import pickle
import gzip
import numpy as np
import pandas as pd
import streamlit as st
from features import engineer, clean_text
ROOT = Path(__file__).resolve().parent
M = ROOT / 'Models'
R = ROOT / 'Results'
st.set_page_config(page_title='RoadSense AI', layout='wide')
st.title('RoadSense AI')
if (R / 'packaged_subset.txt').exists():
    st.sidebar.info('Packaged results: partial training run; ML comparison includes Random Forest only. Retrain all modules for complete evaluation.')

@st.cache_data
def data(path, version):
    return pd.read_csv(path)

@st.cache_resource
def model(name, version):
    path = M / name
    with path.open('rb') as f:
        compressed = f.read(2) == b'\x1f\x8b'
    with (gzip.open if compressed else open)(path, 'rb') as f:
        return pickle.load(f)

@st.cache_resource
def neural(name, version):
    from tensorflow.keras.models import load_model
    model_path = M / name
    if not model_path.is_file():
        st.error(f'Trained model not found: {model_path}')
        st.info('Run the corresponding training and model saving cells in the notebook.')
        st.stop()
    return load_model(model_path)
def version(name):
    path = M / name
    if not path.is_file():
        st.warning(f'Missing model: {name}. Run training and export cells.')
        st.stop()
    return path.stat().st_mtime_ns

def load_pickle(name):
    return model(name, version(name))

def load_neural(name):
    return neural(name, version(name))

try:
    path = R / 'eda_recreated.csv'
    if not path.is_file():
        path = ROOT / path.name
    df = data(str(path), path.stat().st_mtime_ns)
except FileNotFoundError:
    st.error('Run Sprint 1 to generate Results/eda_recreated.csv.')
    st.stop()
# Generate varied descriptions using only known input fields
def describe(r):
    context = f"Speed limit {r.speed_limit} mph. Weather {r.weather_conditions_label}. Surface {r.road_surface_conditions_label}. Lighting {r.light_conditions_label}. Hour {r.hour}. Day {r.day_of_week_label}. Junction {r.junction_detail_label}."
    starts = [f"{r.number_of_vehicles} vehicles collided on a {r.urban_or_rural_area_label} {r.road_type_label}.",
              f"A crash involving {r.number_of_vehicles} vehicles occurred on a {r.road_type_label} in a {r.urban_or_rural_area_label} area.",
              f"Road accident in a {r.urban_or_rural_area_label} area on a {r.road_type_label}, involving {r.number_of_vehicles} vehicles."]
    return starts[int(r.name) % len(starts)] + ' ' + context

@st.cache_data(show_spinner="Preparing collision descriptions...")
def synthetic_data(source, version):
    if source:
        return pd.read_csv(source, usecols=['collision_description', 'collision_severity'])

    # Reproduce the notebook's row order and description templates.
    rows = df.drop_duplicates('collision_index').reset_index(drop=True)
    return pd.DataFrame({
        'collision_description': rows.apply(describe, axis=1),
        'collision_severity': rows['collision_severity_label']
    })


def show_descriptions():
    st.subheader('Synthetic collision dataset')
    st.caption('The descriptions come from recorded collision details. Severity is the original label, not a model prediction.')
    csv = R / 'collision_descriptions.csv'
    if csv.is_file():
        records = synthetic_data(str(csv), csv.stat().st_mtime_ns)
    else:
        records = synthetic_data('', (str(path), path.stat().st_mtime_ns))

    severity = st.selectbox('Recorded severity', ['All', 'Fatal', 'Serious', 'Slight'])
    selected = records if severity == 'All' else records[records.collision_severity == severity]
    st.caption(f'Showing the first {min(25, len(selected))} of {len(selected):,} matching records.')
    st.dataframe(selected.head(25).rename(columns={
        'collision_description': 'Synthetic description',
        'collision_severity': 'Recorded severity'
    }), hide_index=True, use_container_width=True)
    if not selected.empty:
        st.write(selected.iloc[0]['collision_description'])
    st.download_button('Download full dataset (CSV)', records.to_csv(index=False).encode('utf-8'),
                       file_name='collision_descriptions.csv', mime='text/csv')


page = st.sidebar.radio('Module', ['Home', 'EDA', 'ML severity', 'DL severity', 'Regression', 'Clustering', 'Computer vision', 'NLP', 'Evaluation'])
classes = ['Fatal', 'Serious', 'Slight']
try:
    if page == 'Home':
        st.write('Educational road safety analytics prototype. Predictions are conditional on recorded collisions, not collision risk.')
        counts = df.collision_severity_label.value_counts()
        cols = st.columns(4)
        cols[0].metric('Collision records', f'{len(df):,}')
        for col, label in zip(cols[1:], classes):
            col.metric(label, int(counts.get(label, 0)))
        st.bar_chart(counts)
        st.subheader('Model availability')
        st.dataframe(pd.DataFrame({'Model': ['ML','ANN','MLP','CNN','NLP','Regression'], 'Available': [(M / f).is_file() for f in ['best_ml_model.pkl','ann_model.keras','mlp_model.pkl','cnn_model.keras','nlp_model.pkl','regression.pkl']]}))
    elif page == 'EDA':
        area = st.multiselect('Area', df.urban_or_rural_area_label.unique(), default=list(df.urban_or_rural_area_label.unique()))
        d = df[df.urban_or_rural_area_label.isin(area)]
        for field in ['collision_severity_label','weather_conditions_label','month','speed_limit']:
            options = sorted(d[field].dropna().unique())
            selected = st.multiselect(field.replace('_',' ').title(), options, default=options)
            d = d[d[field].isin(selected)]
        if d.empty:
            st.warning('No matching records.')
            st.stop()
        left, right = st.columns(2)
        left.bar_chart(d.collision_severity_label.value_counts())
        right.dataframe(d.collision_severity_label.value_counts(normalize=True).mul(100).rename('Percentage'))
        st.bar_chart(d.hour.value_counts().sort_index())
        st.dataframe(pd.crosstab(d.road_surface_conditions_label, d.collision_severity_label))
        with st.expander('Sample records'):
            st.dataframe(d.head(100))
        for field in ['speed_limit', 'weather_conditions_label', 'light_conditions_label', 'road_type_label', 'junction_detail_label', 'day_of_week_label', 'month', 'time_period']:
            st.subheader(field.replace('_', ' ').title())
            st.bar_chart(pd.crosstab(d[field], d.collision_severity_label))
    elif page in ['ML severity', 'DL severity', 'Regression']:
        fields = ['road_type_label', 'weather_conditions_label', 'road_surface_conditions_label', 'light_conditions_label', 'urban_or_rural_area_label', 'junction_detail_label', 'day_of_week_label', 'speed_limit', 'number_of_vehicles', 'hour', 'month']
        row = {}
        columns = st.columns(2)
        for i, f in enumerate(fields):
            row[f] = columns[i % 2].selectbox(f.replace('_', ' ').replace(' label', ''), sorted(df[f].dropna().unique()))
        choice = st.radio('Model', ['ANN', 'MLP']) if page == 'DL severity' else 'ML'
        if st.button('Predict'):
            x = engineer(pd.DataFrame([row]))
            probabilities = None
            if page == 'Regression':
                pred = load_pickle('regression.pkl').predict(x)[0]
                st.caption('Estimated casualty count; linear regression can produce fractional or negative values.')
            elif choice == 'ML':
                estimator = load_pickle('best_ml_model.pkl')
                pred = estimator.predict(x)[0]
                if hasattr(estimator, 'predict_proba'):
                    probabilities = pd.Series(estimator.predict_proba(x)[0], index=estimator.classes_)
            else:
                x = load_pickle('dl_preprocessor.pkl').transform(x).astype('float32')
                if choice == 'MLP':
                    estimator = load_pickle('mlp_model.pkl')
                    pred = estimator.predict(x)[0]
                    probabilities = pd.Series(estimator.predict_proba(x)[0], index=estimator.classes_)
                else:
                    scores = load_neural('ann_model.keras').predict(x, verbose=0)[0]
                    pred = classes[scores.argmax()]
                    probabilities = pd.Series(scores, index=classes)
            if page == 'Regression':
                st.metric('Estimated casualties', max(1, int(round(pred))))
                st.caption(f'Continuous estimate: {pred:.2f}. Minimum one casualty because the dataset contains recorded injury collisions.')
            elif pred == 'Fatal':
                st.error(f'Predicted severity: {pred}')
            elif pred == 'Serious':
                st.warning(f'Predicted severity: {pred}')
            else:
                st.success(f'Predicted severity: {pred}')
            if page != 'Regression':
                if probabilities is not None:
                    st.bar_chart(probabilities)
                    st.caption('Model scores are not calibrated risk estimates.')
                else:
                    st.caption('Probability estimates unavailable for this model.')
    elif page == 'Clustering':
        g = pd.read_csv(R / 'cluster_locations.csv')
        st.dataframe(pd.read_csv(R / 'clusters.csv'))
        g = g.dropna(subset=['longitude','latitude'])
        g['cluster'] = g['cluster'].astype(str)
        st.scatter_chart(g.sample(min(10000, len(g)), random_state=42), x='longitude', y='latitude', color='cluster')
        st.caption('Descriptive clusters, not validated hotspots.')
    elif page == 'Computer vision':
        import cv2
        image = st.file_uploader('Road surface patch', type=['jpg', 'jpeg', 'png'])
        st.caption('Upload a cropped road surface patch. Evaluated on an internal date-grouped holdout, not the official RSCD test set. Chinese imagery may not generalize to British roads; standing water does not establish depth.')
        if image:
            im = cv2.imdecode(np.frombuffer(image.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                st.error('Invalid image')
            else:
                rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                st.image(rgb, width=500)
                if st.checkbox('Crop road region', value=False):
                    height, width = rgb.shape[:2]
                    xs = st.slider('Horizontal crop (%)', 0, 100, (20, 80))
                    ys = st.slider('Vertical crop (%)', 0, 100, (55, 100))
                    rgb = rgb[int(height*ys[0]/100):int(height*ys[1]/100), int(width*xs[0]/100):int(width*xs[1]/100)]
                    if rgb.size == 0:
                        st.warning('Select a non-empty crop.')
                        st.stop()
                    st.image(rgb, caption='Model input', width=300)
                if not st.button('Classify surface'):
                    st.stop()
                probs = load_neural('cnn_model.keras').predict(cv2.resize(rgb, (128, 128))[None].astype('float32') / 255, verbose=0)[0]
                st.write(['Dry', 'Wet', 'Snow', 'Ice', 'Standing Water'][probs.argmax()], float(probs.max()))
                st.bar_chart(pd.Series(probs, index=['Dry','Wet','Snow','Ice','Standing Water']))
                if probs.max() < 0.6:
                    st.warning('Low model confidence. Try a clearer road patch.')
                st.caption('Confidence does not establish that the image depicts a road.')
    elif page == 'NLP':
        from nltk.tokenize import wordpunct_tokenize
        from nltk.stem import PorterStemmer
        show_descriptions()
        st.subheader('Predict collision severity')
        text = st.text_area('Collision description')
        st.caption('Model trained on synthetic descriptions, not real reports.')
        if st.button('Predict'):
            tokens = clean_text(text).split()
            if not text.strip() or len(tokens) < 5:
                st.warning('Enter a detailed collision description (at least five words).')
            elif not set(tokens).intersection(clean_text('accident collision crash collided').split()):
                st.warning('Describe a road collision.')
            elif not set(tokens).intersection(clean_text('car truck lorry bus motorcycle bicycle pedestrian vehicle road highway motorway van').split()):
                st.warning('Include a vehicle, road or pedestrian involved in the collision.')
            elif not set(tokens).intersection(clean_text('wet dry rain snow ice fog dark night daylight rural urban junction speed mph slippery surface weather morning evening').split()):
                st.warning('Include road, weather, lighting or speed conditions.')
            else:
                pipeline = load_pickle('nlp_model.pkl')
                clean = clean_text(text)
                vocabulary = pipeline.named_steps['vectorizer'].vocabulary_
                recognized = set(tokens).intersection(vocabulary)
                if len(recognized) < 3 or len(recognized) / max(1, len(set(tokens))) < 0.25:
                    st.warning('Insufficient recognized vocabulary. Add more collision details.')
                else:
                    pred = pipeline.predict([clean])[0]
                    st.write('Experimental severity estimate:', pred)
                    st.caption('The description alone cannot establish actual injury severity.')
                    st.bar_chart(pd.Series(pipeline.predict_proba([clean])[0], index=pipeline.classes_))
    else:
        for name in ['ml_validation.csv','ml_test.csv','dl_test.csv','cv_test.csv','nlp_test.csv','regression.csv','clusters.csv']:
            f = R / name
            st.subheader(f.stem.replace('_',' ').title())
            if not f.exists():
                st.caption('Results unavailable.')
                continue
            table = pd.read_csv(f)
            st.dataframe(table)
            if 'Model' in table and 'Accuracy' in table:
                st.bar_chart(table.set_index('Model')[[c for c in ['Accuracy','Macro F1','Fatal recall'] if c in table]])
except FileNotFoundError:
    st.warning('Run the corresponding training notebook first.')