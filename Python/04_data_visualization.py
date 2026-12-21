from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
exec(compile((ROOT / 'Python' / '03_exploratory_data_analysis.py').read_text(encoding='utf-8'), '03_exploratory_data_analysis.py', 'exec'), globals())

output = ROOT / 'Visualizations' / 'Python_EDA'
output.mkdir(parents=True, exist_ok=True)
chart_number = 0
def save_chart(*args, **kwargs):
    global chart_number
    for num in plt.get_fignums():
        chart_number += 1
        plt.figure(num).savefig(output / f'eda_{chart_number:02d}.png', dpi=150, bbox_inches='tight')
    plt.close('all')
plt.show = save_chart
plt.figure(figsize=(8, 5))

bars = plt.bar(
    severity_counts.index,
    severity_counts.values
)

plt.title("Distribution of Collision Severity in Great Britain")
plt.xlabel("Collision Severity")
plt.ylabel("Number of Collisions")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()

ax = speed_severity_percent.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6)
)

plt.title("Collision Severity Distribution by Speed Limit")
plt.xlabel("Speed Limit (mph)")
plt.ylabel("Percentage of Collisions (%)")
plt.xticks(rotation=0)
plt.legend(title="Collision Severity")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

plt.plot(
    severe_rate.index,
    severe_rate["Serious_or_Fatal"],
    marker="o"
)

plt.title("Serious or Fatal Collision Rate by Speed Limit")
plt.xlabel("Speed Limit (mph)")
plt.ylabel("Serious + Fatal Collisions (%)")
plt.xticks(severe_rate.index)

plt.tight_layout()
plt.show()

weather_severity_percent.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

plt.title("Collision Severity Distribution by Weather Condition")
plt.xlabel("Weather Condition")
plt.ylabel("Percentage of Collisions (%)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Collision Severity")

plt.tight_layout()
plt.show()

surface_severity_percent.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

plt.title("Collision Severity Distribution by Road Surface Condition")
plt.xlabel("Road Surface Condition")
plt.ylabel("Percentage of Collisions (%)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Collision Severity")

plt.tight_layout()
plt.show()

plt.figure(figsize=(11, 6))

weather_severe_rate.sort_values().plot(
    kind="barh"
)

plt.title("Serious or Fatal Collision Rate by Weather Condition")
plt.xlabel("Serious + Fatal Collisions (%)")
plt.ylabel("Weather Condition")

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

surface_severe_rate.sort_values().plot(
    kind="barh"
)

plt.title("Serious or Fatal Collision Rate by Road Surface Condition")
plt.xlabel("Serious + Fatal Collisions (%)")
plt.ylabel("Road Surface Condition")

plt.tight_layout()
plt.show()

urban_rural_percent.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 6)
)

plt.title("Collision Severity Distribution by Urban/Rural Area")
plt.xlabel("Area Type")
plt.ylabel("Percentage of Collisions (%)")
plt.xticks(rotation=0)
plt.legend(title="Collision Severity")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

urban_rural_severe_rate.plot(kind="bar")

plt.title("Serious or Fatal Collision Rate by Area Type")
plt.xlabel("Area Type")
plt.ylabel("Serious + Fatal Collisions (%)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

road_type_counts.sort_values().plot(kind="barh")

plt.title("Number of Collisions by Road Type")
plt.xlabel("Number of Collisions")
plt.ylabel("Road Type")

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

road_type_severe_rate.sort_values().plot(kind="barh")

plt.title("Serious or Fatal Collision Rate by Road Type")
plt.xlabel("Serious + Fatal Collisions (%)")
plt.ylabel("Road Type")

plt.tight_layout()
plt.show()

junction_severity_percent.plot(
    kind="bar",
    stacked=True,
    figsize=(13, 7)
)

plt.title("Collision Severity Distribution by Junction Condition")
plt.xlabel("Junction Condition")
plt.ylabel("Percentage of Collisions (%)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Collision Severity")

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 7))

junction_counts.sort_values().plot(
    kind="barh"
)

plt.title("Number of Collisions by Junction Condition")
plt.xlabel("Number of Collisions")
plt.ylabel("Junction Condition")

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 7))

junction_severe_rate.sort_values().plot(
    kind="barh"
)

plt.title("Serious or Fatal Collision Rate by Junction Condition")
plt.xlabel("Serious + Fatal Collisions (%)")
plt.ylabel("Junction Condition")

plt.tight_layout()
plt.show()

vehicle_group_severity.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6)
)

plt.title("Collision Severity Distribution by Number of Vehicles")
plt.xlabel("Number of Vehicles")
plt.ylabel("Percentage of Collisions (%)")
plt.xticks(rotation=0)
plt.legend(title="Collision Severity")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

vehicle_group_severe_rate.plot(
    kind="bar"
)

plt.title("Serious or Fatal Collision Rate by Number of Vehicles")
plt.xlabel("Number of Vehicles")
plt.ylabel("Serious + Fatal Collisions (%)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))

hour_counts.plot(
    kind="line",
    marker="o"
)

plt.title("Number of Collisions by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Collisions")
plt.xticks(range(24))
plt.grid(True)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 7))

sns.heatmap(
    day_time_counts,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Collision Frequency by Day and Time Period")
plt.xlabel("Time Period")
plt.ylabel("Day of Week")

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=cleaned_df,
    x="collision_severity_label",
    y="number_of_casualties"
)

plt.title("Number of Casualties by Collision Severity")
plt.xlabel("Collision Severity")
plt.ylabel("Number of Casualties")

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=casualty_plot_df,
    x="collision_severity_label",
    y="number_of_casualties"
)

plt.title("Number of Casualties by Collision Severity (99th Percentile)")
plt.xlabel("Collision Severity")
plt.ylabel("Number of Casualties")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

mean_casualties.plot(kind="bar")

plt.title("Average Number of Casualties by Collision Severity")
plt.xlabel("Collision Severity")
plt.ylabel("Average Number of Casualties")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

top_10_areas.plot(kind="barh")

plt.title("Top 10 Local Authority Areas by Number of Collisions")
plt.xlabel("Number of Collisions")
plt.ylabel("Local Authority Area")

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 8))

sns.histplot(
    data=cleaned_df,
    x="longitude",
    y="latitude",
    bins=60,
    cbar=True
)

plt.title("Collision Density Across Great Britain")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 8))

sns.histplot(
    data=serious_fatal_df,
    x="longitude",
    y="latitude",
    bins=60,
    cbar=True
)

plt.title("Serious and Fatal Collision Density Across Great Britain")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 9))

plt.barh(
    plot_q10["condition_combination"],
    plot_q10["serious_fatal_collisions"]
)

plt.xlabel("Number of Serious/Fatal Collisions")
plt.ylabel("Condition Combination")
plt.title(
    "Most Frequently Observed Condition Combinations "
    "in Serious and Fatal Collisions"
)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

vehicle_group_frequency.sort_index().plot(
    kind="bar"
)

plt.title(
    "Number of Vehicles Involved in Serious and Fatal Collisions"
)
plt.xlabel("Number of Vehicles")
plt.ylabel("Number of Serious/Fatal Collisions")

plt.xticks(rotation=0)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

sns.heatmap(
    temporal_heatmap,
    annot=True,
    fmt="d"
)

plt.title(
    "Serious and Fatal Collisions by Day and Time Period"
)

plt.xlabel("Time Period")
plt.ylabel("Day of Week")

plt.tight_layout()
plt.show()
save_chart()
