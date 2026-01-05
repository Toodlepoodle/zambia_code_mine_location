#!/usr/bin/env python3
"""
TEST SCRIPT: Debug mine detection on SINGLE LARGEST MINE
"""

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from scipy.spatial import ConvexHull
import json
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIG
# ============================================================================

CONFIG = {
    'input_geojson': 'data/mines_16_12_25.geojson',
    'output_dir': 'output/test',
    'years': [2007, 2014, 2018, 2024],
    'cloud_cover_max': 20,
    'classification_threshold': 0.3,  # LOWERED from 0.6
    'positive_samples': 500,  # INCREASED from 50
    'negative_samples': 500,  # INCREASED 
    'min_pixels': 5,  # LOWERED from 10
}

print("Initializing Google Earth Engine...")
try:
    ee.Initialize(project='ed-sayandasgupta97')
    print("✓ Earth Engine initialized")
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

# ============================================================================
# LOAD DATA
# ============================================================================

print(f"\nLoading mines from {CONFIG['input_geojson']}...")
mines_gdf = gpd.read_file(CONFIG['input_geojson'])

if mines_gdf.crs != 'EPSG:4326':
    mines_gdf = mines_gdf.to_crs('EPSG:4326')

# Find BIGGEST mine by area
mines_gdf['area'] = mines_gdf.geometry.area
biggest_mine_idx = mines_gdf['area'].idxmax()
biggest_mine = mines_gdf.loc[biggest_mine_idx]

print(f"\n{'='*70}")
print(f"TESTING ON BIGGEST MINE:")
print(f"  Index: {biggest_mine_idx}")
print(f"  Area: {biggest_mine['area']:.6f} sq degrees")
print(f"  Bounds: {biggest_mine.geometry.bounds}")
print(f"{'='*70}")

os.makedirs(CONFIG['output_dir'], exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_landsat_collection(year):
    """Get Landsat collection for year."""
    start_date = f'{year}-01-01'
    end_date = f'{year}-12-31'
    
    if year <= 2011:
        collection = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2') \
            .filterDate(start_date, end_date) \
            .filter(ee.Filter.lt('CLOUD_COVER', CONFIG['cloud_cover_max']))
        landsat_type = 'L5'
    elif year <= 2013:
        collection = ee.ImageCollection('LANDSAT/LE07/C02/T1_L2') \
            .filterDate(start_date, end_date) \
            .filter(ee.Filter.lt('CLOUD_COVER', CONFIG['cloud_cover_max']))
        landsat_type = 'L7'
    else:
        collection = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2') \
            .filterDate(start_date, end_date) \
            .filter(ee.Filter.lt('CLOUD_COVER', CONFIG['cloud_cover_max']))
        landsat_type = 'L8'
    
    return collection, landsat_type


def calculate_indices(image, landsat_type):
    """Calculate spectral indices - NORMALIZED across Landsat versions."""
    # Rename bands to consistent names first
    if landsat_type == 'L8':  # Landsat 8/9
        image = image.select(
            ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'],
            ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
        )
    else:  # Landsat 5/7
        image = image.select(
            ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'],
            ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
        )
    
    # Now use consistent band names
    nir = image.select('nir')
    red = image.select('red')
    green = image.select('green')
    swir1 = image.select('swir1')
    
    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')
    ndbi = swir1.subtract(nir).divide(swir1.add(nir)).rename('NDBI')
    ndwi = green.subtract(nir).divide(green.add(nir)).rename('NDWI')
    bsi = swir1.add(red).subtract(nir).subtract(green) \
        .divide(swir1.add(red).add(nir).add(green)).rename('BSI')
    
    return image.addBands([ndvi, ndbi, ndwi, bsi])


def sample_points_from_polygon(polygon_geom, n_points, label):
    """Generate random points within polygon."""
    bounds = polygon_geom.bounds
    points = []
    attempts = 0
    max_attempts = n_points * 20
    
    while len(points) < n_points and attempts < max_attempts:
        x = np.random.uniform(bounds[0], bounds[2])
        y = np.random.uniform(bounds[1], bounds[3])
        point = Point(x, y)
        
        if polygon_geom.contains(point):
            points.append({'geometry': point, 'label': label})
        attempts += 1
    
    return points


def sample_negative_points_zambia(n_points, mine_geom):
    """Sample negative points randomly across Zambia, excluding mine."""
    # Zambia bounds
    zambia_bounds = [21.999371, -18.079473, 33.705704, -8.224257]  # [minx, miny, maxx, maxy]
    
    points = []
    attempts = 0
    max_attempts = n_points * 20
    
    while len(points) < n_points and attempts < max_attempts:
        x = np.random.uniform(zambia_bounds[0], zambia_bounds[2])
        y = np.random.uniform(zambia_bounds[1], zambia_bounds[3])
        point = Point(x, y)
        
        # Must NOT be in mine
        if not mine_geom.contains(point):
            points.append({'geometry': point, 'label': 0})
        attempts += 1
    
    print(f"  ✓ Generated {len(points)} negative samples across Zambia")
    return points


def extract_feature_values_batch(training_samples, year, batch_size=1000):
    """Extract features in batches."""
    collection, landsat_type = get_landsat_collection(year)
    
    # Check if imagery exists
    count = collection.size().getInfo()
    print(f"  Available images for {year}: {count}")
    
    if count == 0:
        print(f"  ⚠ No imagery available for {year}")
        return None
    
    image = collection.median()
    image_with_indices = calculate_indices(image, landsat_type)
    # Use normalized band names
    feature_bands = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'NDVI', 'NDBI', 'NDWI', 'BSI']
    features = image_with_indices.select(feature_bands)
    
    all_dfs = []
    
    print(f"  Processing {len(training_samples)} samples in batches of {batch_size}...")
    for i in tqdm(range(0, len(training_samples), batch_size), desc="  Batches"):
        batch = training_samples[i:i+batch_size]
        
        features_list = []
        for sample in batch:
            ee_point = ee.Geometry.Point([sample['geometry'].x, sample['geometry'].y])
            feature = ee.Feature(ee_point, {'label': sample['label']})
            features_list.append(feature)
        
        fc = ee.FeatureCollection(features_list)
        
        sampled = features.sampleRegions(
            collection=fc,
            scale=30,
            geometries=False
        )
        
        try:
            data = sampled.getInfo()
            df_batch = pd.DataFrame([f['properties'] for f in data['features']])
            all_dfs.append(df_batch)
        except Exception as e:
            print(f"  ⚠ Batch {i//batch_size + 1} failed: {e}")
            continue
    
    if not all_dfs:
        return None
    
    df = pd.concat(all_dfs, ignore_index=True)
    print(f"  ✓ Extracted features for {len(df)} samples")
    
    return df


def classify_and_extract_polygon(mine_geom, clf, feature_names, year):
    """Classify and extract polygon for single mine."""
    from shapely.geometry import mapping
    
    print(f"\n  Classifying {year}...")
    
    collection, landsat_type = get_landsat_collection(year)
    ee_mine_geom = ee.Geometry(mapping(mine_geom))
    
    # Check imagery
    count = collection.filterBounds(ee_mine_geom).size().getInfo()
    print(f"  Images covering mine: {count}")
    
    if count == 0:
        print(f"  ⚠ No imagery covering mine for {year}")
        return None
    
    image = collection.filterBounds(ee_mine_geom).median()
    image_with_indices = calculate_indices(image, landsat_type)
    # Use normalized band names
    feature_bands = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'NDVI', 'NDBI', 'NDWI', 'BSI']
    features = image_with_indices.select(feature_bands)
    
    # Sample pixels
    mine_image = features.clip(ee_mine_geom)
    sample_points = mine_image.sample(
        region=ee_mine_geom,
        scale=30,
        numPixels=2000,  # INCREASED
        geometries=True
    )
    
    sample_data = sample_points.getInfo()
    
    if len(sample_data['features']) == 0:
        print(f"  ⚠ No pixels sampled")
        return None
    
    print(f"  Sampled {len(sample_data['features'])} pixels")
    
    df = pd.DataFrame([f['properties'] for f in sample_data['features']])
    coords = np.array([[f['geometry']['coordinates'][0], 
                       f['geometry']['coordinates'][1]] 
                      for f in sample_data['features']])
    
    # Ensure all features exist
    for fname in feature_names:
        if fname not in df.columns:
            df[fname] = 0
    
    X = df[feature_names]
    
    # Predict
    probs = clf.predict_proba(X)[:, 1]
    
    print(f"  Probability distribution:")
    print(f"    Min: {probs.min():.3f}")
    print(f"    Mean: {probs.mean():.3f}")
    print(f"    Max: {probs.max():.3f}")
    print(f"    Pixels > {CONFIG['classification_threshold']}: {(probs >= CONFIG['classification_threshold']).sum()}")
    
    # Filter
    mine_mask = probs >= CONFIG['classification_threshold']
    
    if mine_mask.sum() < CONFIG['min_pixels']:
        print(f"  ⚠ Only {mine_mask.sum()} pixels above threshold (need {CONFIG['min_pixels']})")
        return None
    
    mine_coords = coords[mine_mask]
    
    # Create polygon
    if len(mine_coords) >= 3:
        try:
            hull = ConvexHull(mine_coords)
            polygon = Polygon(mine_coords[hull.vertices])
            
            print(f"  ✓ Created polygon with {len(hull.vertices)} vertices")
            print(f"    Area: {polygon.area:.8f} sq degrees")
            
            return {
                'geometry': polygon,
                'year': year,
                'confidence': float(probs[mine_mask].mean()),
                'n_pixels': int(mine_mask.sum())
            }
        except Exception as e:
            print(f"  ⚠ Failed to create polygon: {e}")
            return None
    
    return None


# ============================================================================
# MAIN
# ============================================================================

def main():
    print(f"\n{'='*70}")
    print(f"STEP 1: GENERATE TRAINING DATA (2024)")
    print(f"{'='*70}")
    
    # Positive samples from biggest mine
    print(f"\nSampling {CONFIG['positive_samples']} positive points from mine...")
    positive_samples = sample_points_from_polygon(
        biggest_mine.geometry, 
        CONFIG['positive_samples'], 
        label=1
    )
    print(f"  ✓ Generated {len(positive_samples)} positive samples")
    
    # Negative samples from anywhere in Zambia
    print(f"\nSampling {CONFIG['negative_samples']} negative points from Zambia...")
    negative_samples = sample_negative_points_zambia(
        CONFIG['negative_samples'],
        biggest_mine.geometry
    )
    
    training_samples = positive_samples + negative_samples
    print(f"\n  Total training samples: {len(training_samples)}")
    print(f"    Positive (mine): {len(positive_samples)}")
    print(f"    Negative (non-mine): {len(negative_samples)}")
    
    # Extract features
    print(f"\n{'='*70}")
    print(f"STEP 2: EXTRACT SPECTRAL FEATURES (2024)")
    print(f"{'='*70}")
    
    df_features = extract_feature_values_batch(training_samples, year=2024)
    
    if df_features is None:
        print("✗ Failed to extract features")
        return
    
    # Train classifier
    print(f"\n{'='*70}")
    print(f"STEP 3: TRAIN CLASSIFIER")
    print(f"{'='*70}")
    
    X = df_features.drop('label', axis=1)
    y = df_features['label']
    
    print(f"\n  Training samples: {len(X)}")
    print(f"    Mines: {(y==1).sum()}")
    print(f"    Non-mines: {(y==0).sum()}")
    
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    
    clf.fit(X, y)
    print(f"  ✓ Classifier trained")
    
    # Feature importance
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    print(f"\n  Top 5 features:")
    for i in range(5):
        idx = indices[i]
        print(f"    {i+1}. {X.columns[idx]}: {importances[idx]:.4f}")
    
    feature_names = X.columns.tolist()
    
    # Apply to all years
    print(f"\n{'='*70}")
    print(f"STEP 4: EXTRACT POLYGONS FOR ALL YEARS")
    print(f"{'='*70}")
    
    results = {}
    
    for year in CONFIG['years']:
        print(f"\n{'='*70}")
        print(f"YEAR: {year}")
        print(f"{'='*70}")
        
        polygon_data = classify_and_extract_polygon(
            biggest_mine.geometry,
            clf,
            feature_names,
            year
        )
        
        if polygon_data:
            results[year] = polygon_data
            
            # Save individual GeoJSON
            gdf = gpd.GeoDataFrame([polygon_data], crs='EPSG:4326')
            output_file = os.path.join(CONFIG['output_dir'], f'test_mine_{year}.geojson')
            gdf.to_file(output_file, driver='GeoJSON')
            
            print(f"  ✓ Saved to {output_file}")
        else:
            print(f"  ✗ No polygon extracted for {year}")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    
    for year in CONFIG['years']:
        if year in results:
            r = results[year]
            print(f"  ✓ {year}: {r['n_pixels']} pixels, conf={r['confidence']:.3f}, area={r['geometry'].area:.8f}")
        else:
            print(f"  ✗ {year}: No detection")
    
    print(f"\n✓ Test complete! Check output/test/ for GeoJSON files")


if __name__ == "__main__":
    main()