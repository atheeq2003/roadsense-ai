from pathlib import Path
import os, sys
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
from IPython.display import display
exec(compile((ROOT / 'Python' / '05_feature_engineering.py').read_text(encoding='utf-8'), '05_feature_engineering.py', 'exec'), globals())
# Preparing geo

geo = df.dropna(subset=['location_easting_osgr', 'location_northing_osgr']).copy()
geo = geo[(geo.location_easting_osgr > 0) & (geo.location_northing_osgr > 0)]

# Preparing coords

coords = geo[['location_easting_osgr', 'location_northing_osgr']]

# Preparing sample

sample = coords.sample(min(15000, len(coords)), random_state=SEED)

# Elbow method

ks = range(2, 11)

# Preparing inertia

inertia = [KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(sample).inertia_ for k in ks]

# Visualizing the results

plt.plot(list(ks), inertia, marker='o')
plt.xlabel('K')
plt.ylabel('Inertia')
plt.show()

# Select K using the largest distance from the elbow curve to its endpoint line
points = np.column_stack([np.array(list(ks)), np.array(inertia)])
points = (points - points.min(axis=0)) / np.maximum(np.ptp(points, axis=0), 1e-9)
line = points[-1] - points[0]
distances = np.abs(line[0]*(points[:,1]-points[0,1]) - line[1]*(points[:,0]-points[0,0])) / np.linalg.norm(line)
K = list(ks)[int(np.argmax(distances))]
print('Elbow selection:', K)

# Preparing km

km = KMeans(n_clusters=K, n_init=10, random_state=SEED)

# Preparing geo['cluster']

geo['cluster'] = km.fit_predict(coords)

# Analyze and visualize clusters

geo['severe'] = geo.collision_severity_label.isin(['Fatal', 'Serious'])

# Preparing summary

print('Sample silhouette:', silhouette_score(coords, geo.cluster, sample_size=min(2000, len(coords)), random_state=SEED))
summary = geo.groupby('cluster').agg(collisions=('cluster', 'size'), severe_fraction=('severe', 'mean'))

# Displaying the results

display(summary)
display(pd.crosstab(geo.cluster, geo.collision_severity_label))

# Visualizing the results

sns.scatterplot(data=geo.sample(min(15000, len(geo)), random_state=SEED),
    x='location_easting_osgr',
    y='location_northing_osgr',
    hue=geo.loc[geo.sample(min(15000, len(geo)), random_state=SEED).index, 'cluster'].astype(str),
    palette='tab10',
    s=8)
plt.axis('equal')
plt.show()

# Save clustering results

save(km, 'kmeans_model.pkl')

# Saving the results

summary.to_csv(RESULTS / 'clusters.csv')

# Saving the results

geo[['collision_index', 'longitude', 'latitude', 'cluster']].to_csv(RESULTS / 'cluster_locations.csv', index=False)
