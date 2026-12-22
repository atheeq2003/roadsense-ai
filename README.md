# RoadSense AI: An Integrated Framework for Road Safety Intelligence and Collision Severity Prediction
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://roadsense-ai-dashboard.streamlit.app/)

RoadSense AI explores **101,525 recorded road collisions in Great Britain in 2025**. It uses road, weather and time information to estimate collision severity and casualty counts. A Streamlit dashboard brings the analysis together with geographic clustering, road surface classification and text analysis.

The severity models estimate the outcome of a recorded collision. They do not predict the probability of a collision occurring.

[Live Demo](#live-demo) · [Run locally](#run-locally) · [Visualizations](#visualizations) · [Streamlit dashboard](#streamlit-dashboard) · [Evaluation](#evaluation) · [Training](#training)

## Live Demo

RoadSense AI is deployed on Streamlit Community Cloud, providing an interactive platform for road collision analysis, severity prediction, casualty estimation, geographic clustering, road surface classification and natural language processing.

**Live Application:** [Launch RoadSense AI Dashboard](https://roadsense-ai-dashboard.streamlit.app/)

Explore the dashboard and interact with the trained models directly without installing any dependencies or running the project locally.

## Project overview

The analysis uses Python, pandas, NumPy, Matplotlib and Seaborn to clean collision records and examine how severity varies with speed limits, road conditions, location and time.

The prediction and clustering modules use scikit-learn, TensorFlow/Keras, OpenCV and NLTK. The dashboard loads saved models and preprocessing objects so users can explore predictions without retraining.

| Task | Approach | Output |
| --- | --- | --- |
| Collision severity | Logistic regression, K-nearest neighbors, decision tree, random forest and support vector machine | Fatal, Serious or Slight |
| Neural network comparison | Multilayer perceptron (MLP) and artificial neural network (ANN) | Collision severity |
| Casualty estimation | Multiple linear regression | Estimated casualties per collision |
| Geographic analysis | K-means on British National Grid coordinates | Groups of collision locations |
| Computer vision | Convolutional neural network (CNN) | Dry, Wet, Snow, Ice or Standing Water |
| Natural language processing | NLTK, word and word-pair counts, logistic regression | Severity from a collision description |

## Run locally

Use Python 3.12 as recommended in the project package. From the repository root, run the following commands.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) or the local URL printed by Streamlit. Start with **Home** to check model availability.

The app reads [app.py](app.py), saved files in [Models](Models/) and collision data from `Results/eda_recreated.csv`. Only load pickle files you trust.

> **Model availability:** The packaged run includes the MLP, classical machine learning, regression, clustering and NLP exports. The ANN and CNN require `Models/ann_model.keras` and `Models/cnn_model.keras`. See [Training](#training) to generate missing exports.

## Data and preparation

| Data | Source and use |
| --- | --- |
| [Great Britain road collisions, 2025](Datasets/dft-road-casualty-statistics-collision-2025.csv) | Department for Transport CSV with 101,525 rows and 44 original columns |
| [Cleaned collision records](Datasets/Great_Britain_Road_Collisions_2025_Cleaned.csv) | Processed records with readable labels and derived fields |
| Road Surface Image Dataset with Detailed Annotations (RSCD) | Photographs from China for the separate road surface classifier |
| Generated collision descriptions | Text created from structured collision inputs, excluding the severity label |

The image records have no direct link to individual British collisions. The NLP descriptions are synthetic, so their evaluation measures performance on generated text.

The tabular workflow keeps one record per collision ID and prepares **19 features**. It one-hot encodes eight categorical inputs and applies `StandardScaler` to eleven numeric inputs. Features include the speed limit, vehicle count, hour, month, road type and indicators for night and wet roads.

Stratified splits preserve class proportions. The classification workflow tests class weights and compares models using macro F1, which gives each severity class equal weight. Fatal recall measures the share of actual fatal collisions that the classifier identifies correctly.

## Visualizations

### Collision severity and timing

The [collision charts](Visualizations/Sprint_1/) cover 74,881 slight, 25,191 serious and 1,453 fatal collisions. Friday afternoon had the highest count among the day and time groups, with 7,487 recorded collisions.

| Severity distribution | Day and time period |
| --- | --- |
| ![Collision counts by severity](Visualizations/Sprint_1/Q1_collision_severity_distribution/Distribution_of_Collision_Severity_in_Great_Britain.png) | ![Collision frequency by day and time period](Visualizations/Sprint_1/Q7_time_and_day_patterns/Collision_Frequency_by_Day_and_Time_Period.png) |

### Road conditions and severity

These charts compare the share of recorded collisions that were serious or fatal. Estimating risk per journey would also require traffic exposure data.

| Speed limit | Urban and rural areas |
| --- | --- |
| ![Serious or fatal collision share by speed limit](Visualizations/Sprint_1/Q2_speed_limit_and_severity/Serious_or_Fatal_Collision_Rate_by_Speed_Limit.png) | ![Serious or fatal collision share by area type](Visualizations/Sprint_1/Q4_urban_rural_and_severity/Serious_or_Fatal_Collision_Rate_by_Area_Type.png) |

### Casualties and time of day

The first chart shows when collisions occurred. The second compares the average number of casualties per collision across severity classes.

| Collisions by hour | Average casualties by severity |
| --- | --- |
| ![Recorded collisions by hour of day](Visualizations/Sprint_1/Q7_time_and_day_patterns/Number_of_Collisions_by_Hour_of_Day.png) | ![Mean casualties per collision by severity](Visualizations/Sprint_1/Q8_casualties_and_severity/Average_Number_of_Casualties_by_Collision_Severity.png) |

### Model outputs

The following plots come from the [packaged partial run](Visualizations/Packaged_run/). The [earlier model charts](Visualizations/Sprint_2_previous_run/) belong to a separate notebook execution.

| Random forest feature importance | Geographic clusters |
| --- | --- |
| ![Random forest feature importance](Visualizations/Packaged_run/cell_216_1.png) | ![K-means groups of collision coordinates](Visualizations/Packaged_run/cell_232_1.png) |
| **Actual and predicted casualty counts** | **NLP test confusion matrix** |
| ![Actual versus predicted casualties](Visualizations/Packaged_run/cell_246_1.png) | ![NLP test confusion matrix](Visualizations/Packaged_run/cell_309_1.png) |

## Streamlit dashboard

Use the **Module** sidebar to switch between the nine views. Expand a section to see the corresponding dashboard screenshot.

<details>
<summary><strong>Home</strong> — Check which model files are available.</summary>

![RoadSense AI Home dashboard](Visualizations/streamlit_screenshots/home.png)

</details>

<details>
<summary><strong>EDA</strong> — Explore historical collision distributions by field.</summary>

![RoadSense AI EDA dashboard](Visualizations/streamlit_screenshots/eda.png)

</details>

<details>
<summary><strong>ML severity</strong> — Enter collision details to estimate severity with the saved machine learning classifier.</summary>

![RoadSense AI ML severity dashboard](Visualizations/streamlit_screenshots/ml_severity.png)

</details>

<details>
<summary><strong>DL severity</strong> — Select the ANN or MLP to estimate severity from structured inputs.</summary>

![RoadSense AI DL severity dashboard](Visualizations/streamlit_screenshots/dl_severity.png)

</details>

<details>
<summary><strong>Regression</strong> — Estimate the number of casualties for a collision scenario.</summary>

![RoadSense AI Regression dashboard](Visualizations/streamlit_screenshots/regression.png)

</details>

<details>
<summary><strong>Clustering</strong> — Explore groups of recorded collision locations on the map.</summary>

![RoadSense AI Clustering dashboard](Visualizations/streamlit_screenshots/clustering.png)

</details>

<details>
<summary><strong>Computer vision</strong> — Upload a road photograph to classify its surface condition.</summary>

![RoadSense AI Computer vision dashboard](Visualizations/streamlit_screenshots/computer_vision.png)

</details>

<details>
<summary><strong>NLP</strong> — Enter a collision description to estimate severity from text.</summary>

![RoadSense AI NLP dashboard](Visualizations/streamlit_screenshots/nlp.png)

</details>

<details>
<summary><strong>Evaluation</strong> — Review the available model evaluation tables.</summary>

![RoadSense AI Evaluation dashboard](Visualizations/streamlit_screenshots/evaluation.png)

</details>

## Evaluation

The tables below report the [packaged partial run](Results/packaged_subset.txt). This run evaluated random forest configurations only for classical severity classification. A ranking of all five classifiers requires the complete training run.

| Test model | Accuracy | Macro F1 | Fatal recall |
| --- | ---: | ---: | ---: |
| [Majority baseline](Results/ml_test.csv) | 73.76% | 0.283 | 0.00% |
| [Random forest](Results/ml_test.csv) | 64.56% | 0.374 | 14.78% |
| [MLP](Results/dl_test.csv) | 53.36% | 0.351 | 36.08% |

The majority baseline predicted every collision as Slight. It achieved the highest accuracy while missing every fatal case. Random forest had the highest macro F1 in this table, while the MLP identified a larger share of fatal cases.

**Text classification.** The [NLP test results](Results/nlp_test.csv) show 43.74% accuracy, 0.307 macro F1 and 58.76% fatal recall on generated descriptions.

**Casualty estimation.** [Linear regression](Results/regression.csv) reduced mean absolute error from 0.426 to 0.389 casualties compared with the mean baseline. Its R² of 0.024 indicates that the model explained little of the variation in casualty counts.

**Image classification.** The CNN evaluation uses an internal holdout grouped by capture date. The [earlier CNN confusion matrix](Visualizations/Sprint_2_previous_run/cell_294_1_Convolutional_Neural_Network.png) comes from a separate execution.

These results support classroom analysis and model comparison. They do not establish reliability for emergency response decisions.

## Training

1. Keep the original collision CSV in [Datasets](Datasets/). The data preparation notebook requires the raw file.
2. For CNN training, extract the road surface dataset locally and preserve the original folder labels under the following path.

   ```text
   Datasets/Road Surface Image Dataset with Detailed Annotations/dataset(v2)/dataset/train-set/
   ```

3. Run [RoadSense_AI_Complete.ipynb](RoadSense_AI_Complete.ipynb) from top to bottom, or execute the training script from the repository root.

   ```bash
   python train.py
   ```

4. Check [Models](Models/) for trained files and [Results](Results/) for updated evaluation CSVs. The training script writes plots to `Visualizations/Current_run/`. Restart Streamlit to inspect the updated dashboard.

### Notebook guide

Keep the [modular notebooks](Notebooks/) in their original directory. They use [notebook_support.py](notebook_support.py) and prerequisite cells from the complete notebook.

| Stage | Notebooks |
| --- | --- |
| Data exploration and preparation | [01 EDA](Notebooks/01_EDA.ipynb) · [02 Feature engineering](Notebooks/02_Feature_Engineering.ipynb) |
| Machine learning | [03 Classification](Notebooks/03_Machine_Learning.ipynb) · [04 Clustering](Notebooks/04_Clustering.ipynb) · [05 Regression](Notebooks/05_Regression.ipynb) |
| Neural networks, images and text | [06 Deep learning](Notebooks/06_Deep_Learning.ipynb) · [07 Computer vision](Notebooks/07_Computer_Vision.ipynb) · [08 NLP](Notebooks/08_NLP.ipynb) |
| Saved results and application integration | [09 Integration](Notebooks/09_Integration.ipynb) |

## Deployment

RoadSense AI is deployed on Streamlit Community Cloud with GitHub integration.

**Live Application:** [Launch RoadSense AI Dashboard](https://roadsense-ai-dashboard.streamlit.app/)

### Deployment Instructions

1. Push the project files to a GitHub repository.
2. Ensure `app.py`, `features.py` and `requirements.txt` are available in the repository root.
3. Include the trained models and evaluation results required by the dashboard.
4. Keep the full RSCD image dataset local.
5. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
6. Select the GitHub repository and branch.
7. Set the main file path to `app.py`.
8. Select Python 3.12 in Advanced settings.
9. Click Deploy and verify the deployment logs and model availability.

### Deployment Details

| Parameter | Details |
| --- | --- |
| Hosting Platform | Streamlit Community Cloud |
| Application Framework | Streamlit |
| Version Control | GitHub |
| Python Version | 3.12 (Recommended) |
| Entry Point | `app.py` |
| Live Application | [RoadSense AI Dashboard](https://roadsense-ai-dashboard.streamlit.app/) |

## Author

**Atheequr Rahaman B**  
AIML · Road Transport & Road Safety
