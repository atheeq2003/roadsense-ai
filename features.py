import numpy as np
import pandas as pd
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import PorterStemmer
# Selecting categorical features

cat = ['road_type_label',
    'weather_conditions_label',
    'road_surface_conditions_label',
    'light_conditions_label',
    'urban_or_rural_area_label',
    'junction_detail_label',
    'day_of_week_label',
    'season']
# Selecting numerical features

num = ['speed_limit',
    'number_of_vehicles',
    'hour',
    'month',
    'is_weekend',
    'is_rush_hour',
    'is_night',
    'is_high_speed',
    'is_wet_road',
    'is_single_vehicle',
    'is_adverse_weather']
# Creating the engineered features

def engineer(frame):
    x = frame.copy()
    x['season'] = x.month.map({12: 'Winter', 1: 'Winter', 2: 'Winter', 3: 'Spring', 4: 'Spring', 5: 'Spring', 6: 'Summer', 7: 'Summer', 8: 'Summer', 9: 'Autumn', 10: 'Autumn', 11: 'Autumn'})
    x['is_weekend'] = x.day_of_week_label.isin(['Saturday', 'Sunday']).astype(int)
    x['is_rush_hour'] = ((x.hour.between(7, 9) | x.hour.between(16, 18)) & (x.is_weekend == 0)).astype(int)
    x['is_night'] = x.light_conditions_label.str.startswith('Darkness', na=False).astype(int)
    x['is_high_speed'] = (x.speed_limit >= 60).astype(int)
    x['is_wet_road'] = x.road_surface_conditions_label.str.contains('wet|flood|snow|ice|frost', case=False, na=False).astype(int)
    x['is_single_vehicle'] = x.number_of_vehicles.eq(1).astype(int)
    x['is_adverse_weather'] = x.weather_conditions_label.str.contains('Raining|Snowing|Fog|high winds',
        case=False,
        regex=True,
        na=False).astype(int)
    x.loc[x.weather_conditions_label.eq('Fine no high winds'), 'is_adverse_weather'] = 0
    x[cat] = x[cat].fillna('Unknown')
    return x[cat + num]
# Text cleaning

stemmer = PorterStemmer()
def clean_text(text):
    return ' '.join((stemmer.stem(t) for t in wordpunct_tokenize(str(text).lower()) if t.isalnum()))
