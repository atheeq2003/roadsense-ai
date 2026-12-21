from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
exec(compile((ROOT / 'Python' / '01_data_loading.py').read_text(encoding='utf-8'), '01_data_loading.py', 'exec'), globals())
# Making a copy of the raw data

cleaned_df = raw_df.copy()

cleaned_df.shape

cleaned_df.head()

cleaned_df.info()

cleaned_df.describe()

cleaned_df.describe(include=["object"])

cleaned_df.columns

cleaned_df.dtypes

# Finding Missing Values

missing_values = cleaned_df.isnull().sum()
missing_values

# Finding Duplicate Rows

duplicated_count = cleaned_df.duplicated().sum()
duplicated_count

# Finding Unique Values and Sorting them by index

print("Collision Severity:")
print(cleaned_df["collision_severity"].value_counts().sort_index())

print("\nSpeed Limit:")
print(cleaned_df["speed_limit"].value_counts().sort_index())

print("\nUrban/Rural:")
print(cleaned_df["urban_or_rural_area"].value_counts().sort_index())

print("\nRoad Type:")
print(cleaned_df["road_type"].value_counts().sort_index())

print("\nWeather:")
print(cleaned_df["weather_conditions"].value_counts().sort_index())

print("\nRoad Surface:")
print(cleaned_df["road_surface_conditions"].value_counts().sort_index())

print("Date examples:")
print(cleaned_df["date"].head())

print("\nTime examples:")
print(cleaned_df["time"].head())

# Labelling Categorical Data

severity_labels = {
    1: "Fatal",
    2: "Serious",
    3: "Slight"
}

day_labels = {
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
    7: "Saturday"
}

road_type_labels = {
    1: "Roundabout",
    2: "One way street",
    3: "Dual carriageway",
    6: "Single carriageway",
    7: "Slip road",
    9: "Unknown"
}

urban_rural_labels = {
    -1: "Data missing or out of range",
    1: "Urban",
    2: "Rural",
    3: "Unallocated"
}

cleaned_df["collision_severity_label"] = cleaned_df["collision_severity"].map(severity_labels)

cleaned_df["day_of_week_label"] = cleaned_df["day_of_week"].map(day_labels)

cleaned_df["road_type_label"] = cleaned_df["road_type"].map(road_type_labels)

cleaned_df["urban_or_rural_area_label"] = cleaned_df["urban_or_rural_area"].map(urban_rural_labels)

print(cleaned_df[[
    "collision_severity",
    "collision_severity_label"
]].drop_duplicates().sort_values("collision_severity"))

print(cleaned_df[[
    "day_of_week",
    "day_of_week_label"
]].drop_duplicates().sort_values("day_of_week"))

print(cleaned_df[[
    "road_type",
    "road_type_label"
]].drop_duplicates().sort_values("road_type"))

print(cleaned_df[[
    "urban_or_rural_area",
    "urban_or_rural_area_label"
]].drop_duplicates().sort_values("urban_or_rural_area"))

junction_labels = {
    -1: "Data missing or out of range",
     0: "Not at or within 20 metres of junction",
    13: "T or staggered junction",
    16: "Crossroads",
    17: "Junction with more than four arms (not roundabout)",
    18: "Using private drive or entrance",
    19: "Unknown (self-reported)",
    99: "Other junction"
}

weather_labels = {
    1: "Fine no high winds",
    2: "Raining no high winds",
    3: "Snowing no high winds",
    4: "Fine + high winds",
    5: "Raining + high winds",
    6: "Snowing + high winds",
    7: "Fog or mist",
    8: "Other",
    9: "Unknown"
}

road_surface_labels = {
    -1: "Data missing or out of range",
     1: "Dry",
     2: "Wet or damp",
     3: "Snow",
     4: "Frost or ice",
     5: "Flood over 3cm deep",
     9: "Unknown"
}

light_labels = {
    -1: "Data missing or out of range",
     1: "Daylight",
     4: "Darkness - lights lit",
     5: "Darkness - lights unlit",
     6: "Darkness - no lighting",
     7: "Darkness - lighting unknown"
}

cleaned_df["junction_detail_label"] = cleaned_df["junction_detail"].map(junction_labels)

cleaned_df["weather_conditions_label"] = cleaned_df["weather_conditions"].map(weather_labels)

cleaned_df["road_surface_conditions_label"] = cleaned_df["road_surface_conditions"].map(road_surface_labels)

cleaned_df["light_conditions_label"] = cleaned_df["light_conditions"].map(light_labels)

label_columns = [
    "collision_severity_label",
    "day_of_week_label",
    "road_type_label",
    "urban_or_rural_area_label",
    "junction_detail_label",
    "weather_conditions_label",
    "road_surface_conditions_label",
    "light_conditions_label"
]

for column in label_columns:
    print(f"\n")
    print(cleaned_df[column].value_counts(dropna=False))

missing_location = cleaned_df[
    cleaned_df[[
        "longitude",
        "latitude",
        "location_easting_osgr",
        "location_northing_osgr"
    ]].isnull().any(axis=1)
]

print(missing_location)

print("Number of records with missing location:",
      len(missing_location))

missing_summary = cleaned_df.isnull().sum()

missing_summary = missing_summary[missing_summary > 0]

print(missing_summary)

location_columns = [
    "location_easting_osgr",
    "location_northing_osgr",
    "longitude",
    "latitude"
]

for col in location_columns:
    cleaned_df[col] = cleaned_df.groupby("police_force")[col].transform(
        lambda x: x.fillna(x.median())
    )

location_columns = [
    "location_easting_osgr",
    "location_northing_osgr",
    "longitude",
    "latitude"
]

for col in location_columns:
    cleaned_df[col] = cleaned_df.groupby("police_force")[col].transform(
        lambda x: x.fillna(x.median())
    )

print(cleaned_df[location_columns].isnull().sum())

# Converting date and time to pandas datetime format

cleaned_df["date_datetime"] = pd.to_datetime(
    cleaned_df["date"],
    format="%d/%m/%Y"
)

cleaned_df.isnull().sum()

print(cleaned_df[["date", "date_datetime"]].head())

print("Invalid dates:",cleaned_df["date_datetime"].isna().sum())

cleaned_df["month"] = cleaned_df["date_datetime"].dt.month

cleaned_df["month_name"] = cleaned_df["date_datetime"].dt.month_name()

cleaned_df["hour"] = cleaned_df["time"].str.split(":").str[0].astype(int)

print(cleaned_df[["time", "hour"]].head(10))

conditions = [
    cleaned_df["hour"].between(0, 5),
    cleaned_df["hour"].between(6, 11),
    cleaned_df["hour"].between(12, 17),
    cleaned_df["hour"].between(18, 23)
]

choices = [
    "Night",
    "Morning",
    "Afternoon",
    "Evening"
]

cleaned_df["time_period"] = np.select(
    conditions,
    choices,
    default="Unknown"
)

print(cleaned_df["time_period"].value_counts())

print("Date range:",
      cleaned_df["date_datetime"].min(),
      "to",
      cleaned_df["date_datetime"].max())

print("\nTime period:")
print(cleaned_df["time_period"].value_counts())

print("\nHour range:",
      cleaned_df["hour"].min(),
      "to",
      cleaned_df["hour"].max())

missing_summary = cleaned_df.isnull().sum()

print("Columns with missing values:")
print(missing_summary[missing_summary > 0])

print("Duplicate rows:", cleaned_df.duplicated().sum())

print("\nDerived columns:")
print(
    cleaned_df[
        [
            "date_datetime",
            "month",
            "month_name",
            "hour",
            "time_period"
        ]
    ].head()
)

print("\nFinal dataset shape:", cleaned_df.shape)

print(
    cleaned_df[
        ["collision_severity", "collision_severity_label"]
    ].value_counts()
)
# Perform a final quality check before saving the cleaned dataset.
print("===== FINAL DATASET CHECK =====")

print("Shape:", cleaned_df.shape)

print("\nMissing values:")
print(cleaned_df.isnull().sum()[cleaned_df.isnull().sum() > 0])

print("\nDuplicate rows:", cleaned_df.duplicated().sum())

print("\nTarget distribution:")
print(cleaned_df["collision_severity_label"].value_counts())

print("\nData types:")
print(cleaned_df.dtypes)

# Save the final cleaned dataset so it can be reused without modifying the raw data.
cleaned_df.to_csv(
    CSV,
    index=False
)

print("Cleaned dataset saved successfully.")
