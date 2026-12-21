from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
exec(compile((ROOT / 'Python' / '02_data_cleaning.py').read_text(encoding='utf-8'), '02_data_cleaning.py', 'exec'), globals())
# Calculate the number of collisions in each severity category and order them by frequency.
severity_counts = (
    cleaned_df["collision_severity_label"]
    .value_counts()
)

severity_percent = (
    severity_counts / severity_counts.sum()
) * 100

severity_summary = pd.DataFrame({
    "Collision Severity": severity_counts.index,
    "Number of Collisions": severity_counts.values,
    "Percentage": severity_percent.values.round(2)
})

print(severity_summary)

# Visualize the overall distribution of collision severity.

# Create a severity frequency table for each speed-limit category.
speed_severity = pd.crosstab(
    cleaned_df["speed_limit"],
    cleaned_df["collision_severity_label"]
)

print(speed_severity)

# Convert the speed-limit severity counts into percentages within each speed limit.
speed_severity_percent = pd.crosstab(
    cleaned_df["speed_limit"],
    cleaned_df["collision_severity_label"],
    normalize="index"
) * 100

print(speed_severity_percent.round(2))

speed_severity_percent = pd.crosstab(
    cleaned_df["speed_limit"],
    cleaned_df["collision_severity_label"],
    normalize="index"
) * 100

speed_severity_percent = speed_severity_percent[
    ["Slight", "Serious", "Fatal"]
]


# Calculate the combined Serious + Fatal percentage for each speed limit.
severe_rate = speed_severity_percent.copy()

severe_rate["Serious_or_Fatal"] = (
    severe_rate["Serious"] +
    severe_rate["Fatal"]
)

print(
    severe_rate[["Serious_or_Fatal"]].round(2)
)

# Plot the Serious-or-Fatal collision rate across speed limits.

# Create a severity frequency table for each weather condition.
weather_severity = pd.crosstab(
    cleaned_df["weather_conditions_label"],
    cleaned_df["collision_severity_label"]
)

print(weather_severity)

# Convert weather-condition severity counts into percentages within each weather category.
weather_severity_percent = pd.crosstab(
    cleaned_df["weather_conditions_label"],
    cleaned_df["collision_severity_label"],
    normalize="index"
) * 100

weather_severity_percent = weather_severity_percent[
    ["Slight", "Serious", "Fatal"]
]

print(weather_severity_percent.round(2))

# Create a severity frequency table for each road-surface condition.
surface_severity = pd.crosstab(
    cleaned_df["road_surface_conditions_label"],
    cleaned_df["collision_severity_label"]
)

print(surface_severity)

# Convert road-surface severity counts into percentages within each surface category.
surface_severity_percent = pd.crosstab(
    cleaned_df["road_surface_conditions_label"],
    cleaned_df["collision_severity_label"],
    normalize="index"
) * 100

surface_severity_percent = surface_severity_percent[
    ["Slight", "Serious", "Fatal"]
]

print(surface_severity_percent.round(2))

# Compare severity distributions across weather conditions.

# Compare severity distributions across road-surface conditions.

# Calculate the Serious + Fatal rate for each weather condition.
weather_severe_rate = (
    weather_severity_percent["Serious"] +
    weather_severity_percent["Fatal"]
)

print(
    weather_severe_rate
    .sort_values(ascending=False)
    .round(2)
)

# Calculate the Serious + Fatal rate for each road-surface condition.
surface_severe_rate = (
    surface_severity_percent["Serious"] +
    surface_severity_percent["Fatal"]
)

print(
    surface_severe_rate
    .sort_values(ascending=False)
    .round(2)
)

# Rank weather conditions by their Serious-or-Fatal collision rate.

# Rank road-surface conditions by their Serious-or-Fatal collision rate.

# Count collisions by urban/rural classification and severity.
urban_rural_counts = pd.crosstab(
    cleaned_df["urban_or_rural_area_label"],
    cleaned_df["collision_severity_label"]
)

print(urban_rural_counts)

urban_rural_df = cleaned_df[
    cleaned_df["urban_or_rural_area_label"].isin(["Urban", "Rural"])
].copy()

print(urban_rural_df["urban_or_rural_area_label"].value_counts())

# Calculate severity percentages within each urban/rural category.
urban_rural_percent = pd.crosstab(
    urban_rural_df["urban_or_rural_area_label"],
    urban_rural_df["collision_severity_label"],
    normalize="index"
) * 100

urban_rural_percent = urban_rural_percent[
    ["Slight", "Serious", "Fatal"]
]

print(urban_rural_percent.round(2))

# Calculate the combined Serious + Fatal rate for urban and rural areas.
urban_rural_severe_rate = (
    urban_rural_percent["Serious"] +
    urban_rural_percent["Fatal"]
)

print(urban_rural_severe_rate.round(2))

# Compare severity distributions between urban and rural areas.

# Compare Serious-or-Fatal rates between urban and rural areas.

# Calculate road-type collision counts and severity distributions.
road_type_counts = cleaned_df["road_type_label"].value_counts()

road_type_severity = pd.crosstab(
    cleaned_df["road_type_label"],
    cleaned_df["collision_severity_label"]
)

road_type_severity_percent = pd.crosstab(
    cleaned_df["road_type_label"],
    cleaned_df["collision_severity_label"],
    normalize="index"
) * 100

road_type_severity_percent = road_type_severity_percent[["Slight", "Serious", "Fatal"]]

print("Road type collision counts:")
print(road_type_counts)
print("\nRoad type severity percentages:")
print(road_type_severity_percent.round(2))

# Count the total number of collisions for each road type.
road_type_counts

# Create a severity frequency table for each road type.
road_type_severity

# Convert road-type severity counts into percentages within each road type.
road_type_severity_percent

# Visualize the number of collisions across road types.

# Calculate the combined Serious + Fatal rate for each road type.
road_type_severe_rate = (
    road_type_severity_percent["Serious"] +
    road_type_severity_percent["Fatal"]
)


# Count collisions by junction condition.
junction_counts = (
    cleaned_df["junction_detail_label"]
    .value_counts()
)

print(junction_counts)

# Create a severity frequency table for each junction condition.
junction_severity = pd.crosstab(
    cleaned_df["junction_detail_label"],
    cleaned_df["collision_severity_label"]
)

print(junction_severity)

# Convert junction severity counts into percentages within each junction category.
junction_severity_percent = pd.crosstab(
    cleaned_df["junction_detail_label"],
    cleaned_df["collision_severity_label"],
    normalize="index"
) * 100

junction_severity_percent = junction_severity_percent[
    ["Slight", "Serious", "Fatal"]
]

print(junction_severity_percent.round(2))

# Visualize the severity distribution across junction conditions.

# Visualize the number of collisions across junction conditions.

# Calculate the combined Serious + Fatal rate for each junction condition.
junction_severe_rate = (
    junction_severity_percent["Serious"] +
    junction_severity_percent["Fatal"]
)


# Count collisions by number of vehicles involved.
vehicle_counts = (
    cleaned_df["number_of_vehicles"]
    .value_counts()
    .sort_index()
)

print(vehicle_counts)

# Create a severity frequency table for each vehicle count.
vehicle_severity = pd.crosstab(
    cleaned_df["number_of_vehicles"],
    cleaned_df["collision_severity_label"]
)

print(vehicle_severity)

# Convert vehicle-count severity counts into percentages within each vehicle-count category.
vehicle_severity_percent = pd.crosstab(
    cleaned_df["number_of_vehicles"],
    cleaned_df["collision_severity_label"],
    normalize="index"
) * 100

vehicle_severity_percent = vehicle_severity_percent[
    ["Slight", "Serious", "Fatal"]
]

print(vehicle_severity_percent.round(2))

# Calculate the combined Serious + Fatal rate for each vehicle-count category.
vehicle_severe_rate = (
    vehicle_severity_percent["Serious"] +
    vehicle_severity_percent["Fatal"]
)

print(
    vehicle_severe_rate.round(2)
)

# Group high vehicle counts together so sparse categories can be compared more reliably.
cleaned_df["vehicle_group"] = np.where(
    cleaned_df["number_of_vehicles"] >= 5,
    "5+ vehicles",
    cleaned_df["number_of_vehicles"].astype(str)
)

print(
    cleaned_df["vehicle_group"].value_counts()
)

# Create a severity frequency table for the grouped vehicle categories.
vehicle_group_severity = pd.crosstab(
    cleaned_df["vehicle_group"],
    cleaned_df["collision_severity_label"],
    normalize="index"
) * 100

vehicle_group_severity = vehicle_group_severity[
    ["Slight", "Serious", "Fatal"]
]

print(vehicle_group_severity.round(2))

# Calculate the combined Serious + Fatal rate for each grouped vehicle category.
vehicle_group_severe_rate = (
    vehicle_group_severity["Serious"] +
    vehicle_group_severity["Fatal"]
)

print(
    vehicle_group_severe_rate.round(2)
)

print(
    cleaned_df["vehicle_group"].value_counts()
)

print(
    vehicle_group_severity.round(2)
)

# Visualize severity distribution across the grouped vehicle categories.

# Recalculate the Serious + Fatal rate for the grouped vehicle categories.
vehicle_group_severe_rate = (
    vehicle_group_severity["Serious"] +
    vehicle_group_severity["Fatal"]
)


# Define the logical weekday order for consistent plotting.
day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

day_counts = (
    cleaned_df["day_of_week_label"]
    .value_counts()
    .reindex(day_order)
)

print(day_counts)

# Define the logical time-period order for consistent plotting.
time_period_order = [
    "Morning",
    "Afternoon",
    "Evening",
    "Night"
]

time_period_counts = (
    cleaned_df["time_period"]
    .value_counts()
    .reindex(time_period_order)
)

print(time_period_counts)

# Count collisions for each hour of the day.
hour_counts = (
    cleaned_df["hour"]
    .value_counts()
    .sort_index()
)

print(hour_counts)

peak_hour = hour_counts.idxmax()
peak_hour_count = hour_counts.max()

print("Peak hour:", peak_hour)
print("Number of collisions:", peak_hour_count)

# Plot the number of collisions by hour to identify peak periods.

# Create a day-by-time-period collision frequency table for the heatmap.
day_time_counts = pd.crosstab(
    cleaned_df["day_of_week_label"],
    cleaned_df["time_period"]
)

day_time_counts = day_time_counts.reindex(
    index=day_order,
    columns=time_period_order
)

print(day_time_counts)

# Visualize collision concentration by day of week and time period.

# Identify the day and time period with the highest collision count.
peak_day_time = day_time_counts.stack().idxmax()
peak_count = day_time_counts.stack().max()

print("Peak day and time period:", peak_day_time)
print("Number of collisions:", peak_count)

# Calculate descriptive statistics for casualties within each severity category.
casualty_stats = cleaned_df.groupby(
    "collision_severity_label"
)["number_of_casualties"].agg(
    ["count", "mean", "median", "min", "max", "std"]
)

print(casualty_stats)

# Compare casualty distributions across collision severity categories.

# Use the 99th percentile to reduce the influence of extreme casualty outliers in the boxplot.
upper_limit = cleaned_df["number_of_casualties"].quantile(0.99)

casualty_plot_df = cleaned_df[
    cleaned_df["number_of_casualties"] <= upper_limit
]

print("99th percentile:", upper_limit)

# Plot casualty distributions after limiting extreme values for clearer comparison.

# Calculate the average number of casualties for each collision severity.
mean_casualties = (
    cleaned_df.groupby("collision_severity_label")[
        "number_of_casualties"
    ].mean()
    .reindex(["Slight", "Serious", "Fatal"])
)

print(mean_casualties)

# Visualize average casualties by collision severity.

# Count collisions for each local authority district.
area_counts = (
    cleaned_df["local_authority_ons_district"]
    .value_counts()
)

print(area_counts.head(15))

# Map selected local-authority district codes to readable names.
area_name_mapping = {
    "E08000025": "Birmingham",
    "E08000035": "Leeds",
    "E06000065": "North Yorkshire",
    "E09000033": "Westminster",
    "E06000054": "Wiltshire",
    "E08000032": "Bradford",
    "E09000030": "Tower Hamlets",
    "E09000022": "Lambeth",
    "E09000008": "Croydon",
    "E09000028": "Southwark",
    "E06000052": "Cornwall",
    "E09000010": "Enfield",
    "E06000066": "Somerset",
    "E08000012": "Liverpool",
    "E08000039": "Sheffield"
}

# Add readable local-authority names for easier interpretation of the analysis.
cleaned_df["local_authority_name"] = (
    cleaned_df["local_authority_ons_district"]
    .map(area_name_mapping)
    .fillna(cleaned_df["local_authority_ons_district"])
)

# Recalculate collision counts using the readable local-authority names.
area_counts = (
    cleaned_df["local_authority_name"]
    .value_counts()
)

top_10_areas = area_counts.head(10).sort_values()


print(area_counts.head(10))

print(cleaned_df[["latitude", "longitude"]].isnull().sum())

# Visualize the geographic concentration of collisions using longitude and latitude.
import seaborn as sns


# Filter the dataset to Serious and Fatal collisions for geographic comparison.
serious_fatal_df = cleaned_df[
    cleaned_df["collision_severity_label"].isin(["Serious", "Fatal"])
].copy()

# Visualize the geographic concentration of Serious-or-Fatal collisions.

# Filter the dataset to Serious and Fatal collisions only

serious_fatal_df = cleaned_df[
    cleaned_df["collision_severity_label"].isin(["Serious", "Fatal"])
].copy()

print("Total Serious/Fatal collisions:", len(serious_fatal_df))

print("\nSeverity distribution:")
print(
    serious_fatal_df["collision_severity_label"]
    .value_counts()
)

# Create combinations of road, environmental, traffic and temporal conditions

q10_combinations = (
    serious_fatal_df
    .groupby([
        "road_type_label",
        "junction_detail_label",
        "weather_conditions_label",
        "road_surface_conditions_label",
        "speed_limit",
        "time_period"
    ])
    .size()
    .reset_index(name="serious_fatal_collisions")
)

# Sort by frequency
q10_combinations = q10_combinations.sort_values(
    "serious_fatal_collisions",
    ascending=False
)

q10_combinations.head(20)

# Keep only combinations that occur at least 20 times
# among Serious/Fatal collisions

q10_frequent = q10_combinations[
    q10_combinations["serious_fatal_collisions"] >= 20
].copy()

print(
    "Number of frequent combinations:",
    len(q10_frequent)
)

q10_frequent.head(20)

# Top 15 most frequently observed combinations

top_q10 = q10_frequent.head(15).copy()

print(
    top_q10[
        [
            "road_type_label",
            "junction_detail_label",
            "weather_conditions_label",
            "road_surface_conditions_label",
            "speed_limit",
            "time_period",
            "serious_fatal_collisions"
        ]
    ].to_string(index=False)
)

# Calculate the percentage of all Serious/Fatal collisions
# represented by each condition combination

total_serious_fatal = len(serious_fatal_df)

top_q10["percentage_of_serious_fatal"] = (
    top_q10["serious_fatal_collisions"]
    / total_serious_fatal
    * 100
)

top_q10[
    [
        "road_type_label",
        "junction_detail_label",
        "weather_conditions_label",
        "road_surface_conditions_label",
        "speed_limit",
        "time_period",
        "serious_fatal_collisions",
        "percentage_of_serious_fatal"
    ]
]

# Create a readable label for each condition combination

top_q10["condition_combination"] = (
    top_q10["road_type_label"].astype(str)
    + " | "
    + top_q10["junction_detail_label"].astype(str)
    + " | "
    + top_q10["weather_conditions_label"].astype(str)
    + " | "
    + top_q10["road_surface_conditions_label"].astype(str)
    + " | "
    + top_q10["speed_limit"].astype(str)
    + " mph | "
    + top_q10["time_period"].astype(str)
)

top_q10[
    [
        "condition_combination",
        "serious_fatal_collisions",
        "percentage_of_serious_fatal"
    ]
]

# Visualize the most frequent condition combinations

plot_q10 = top_q10.sort_values(
    "serious_fatal_collisions",
    ascending=True
)


# Analyze number of vehicles involved in Serious/Fatal collisions

vehicle_frequency = (
    serious_fatal_df["number_of_vehicles"]
    .value_counts()
    .sort_index()
)

print(vehicle_frequency)

# Group rare high vehicle counts into 5+ vehicles

serious_fatal_df["vehicle_group"] = np.where(
    serious_fatal_df["number_of_vehicles"] >= 5,
    "5+ vehicles",
    serious_fatal_df["number_of_vehicles"].astype(str)
)

vehicle_group_frequency = (
    serious_fatal_df["vehicle_group"]
    .value_counts()
)

print(vehicle_group_frequency)



# Identify the most frequent day and time-period combinations
# among Serious/Fatal collisions

temporal_frequency = (
    serious_fatal_df
    .groupby([
        "day_of_week_label",
        "time_period"
    ])
    .size()
    .reset_index(
        name="serious_fatal_collisions"
    )
    .sort_values(
        "serious_fatal_collisions",
        ascending=False
    )
)

print(
    temporal_frequency.head(10).to_string(index=False)
)

# Create a day × time-period heatmap

temporal_heatmap = pd.crosstab(
    serious_fatal_df["day_of_week_label"],
    serious_fatal_df["time_period"]
)

temporal_heatmap = temporal_heatmap.reindex(
    index=[
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday"
    ],
    columns=[
        "Morning",
        "Afternoon",
        "Evening",
        "Night"
    ]
)

