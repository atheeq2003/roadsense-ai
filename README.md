# RoadSense AI
An Integrated Framework for Road Safety Intelligence and Collision Severity Prediction.

## Run locally
Use Python 3.12 (recommended for dependency compatibility). From the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard reads saved models and Results/eda_recreated.csv; it does not train models on startup. Missing model files are reported in the UI.

## Train all modules
Place the extracted RSCD dataset at `Datasets/Road Surface Image Dataset with Detailed Annotations/dataset(v2)/dataset/train-set/` (or the equivalent existing parent directory). Keep the original folder labels. The raw collision CSV is included and remains mandatory for Sprint 1. Run `python train.py` from the repository root, or run the complete notebook from top to bottom. `train.py` saves figures in Visualizations/Current_run. The nine notebooks in Notebooks/ execute their prerequisite cells from the complete notebook; they are not intended to be moved out of this repository. Integration uses previously saved results.

## Deploy on Streamlit Community Cloud
1. Extract the ZIP and push the contents of the RoadSense_AI_GitHub directory to your GitHub repository.
2. Commit the trained Models/ files and Results/ evaluation CSVs after training locally. Do not commit the full RSCD image dataset. GitHub rejects individual files over 100 MB; inspect file sizes before pushing.
3. Create an app at https://share.streamlit.io/ and select your repository, branch and `app.py`. Choose Python 3.12 in advanced settings if available.
4. Check the deployment logs and each dashboard page. This package has not been tested on Community Cloud.

## Evaluation provenance
Visualizations/Sprint_1 contains original EDA charts. Visualizations/Sprint_2_previous_run contains saved plots from the earlier executed Complete(1) notebook, not the final revised training run. Visualizations/Packaged_run and Results evaluation CSVs (where present) are from a partial local run using the supplied cleaned CSV. That run only compares Random Forest configurations, not all five classifiers; do not interpret it as the complete model comparison. `train_packaged_subset.py` records the partial run procedure. Run the full notebook to replace partial results with complete evaluations. ANN and CNN require TensorFlow; CNN additionally requires the full RSCD dataset. No placeholder models are provided.

## Limitations
Educational prototype. Severity predictions are conditional on recorded collisions. NLP is trained on synthetic descriptions; CNN uses an internal date-grouped patch holdout. Results do not establish real-world safety reliability. Verify dataset redistribution permissions before making the repository public. Only load pickle files you trust.
