#!/usr/bin/env python3
"""
TEST SCRIPT: Mine #142 Temporal Analysis
Tests ONLY Mine #142 across 2007, 2014, 2018, 2024
Samples positive data ONLY from this mine
Shows AREA for all 4 years
"""

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from shapely.geometry import Point, Polygon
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
    'output_dir': 'output/mine_142',
    'mine_id': 142,  # SPECIFIC MINE TO TEST
    'years': [2007, 2014, 2018, 2024],
    'cloud_cover_max': 20,
    'classification_threshold': 0.3,
    'positive_samples': 500,  # From THIS mine only
    'negative_samples': 500,  # Random from Zambia
    'min_pixels': 5,
}

print("="*70)
print("MINE #142 TEMPORAL ANALYSIS")
print("="*70)
print(f"\nLocation: -12.253702, 25.310824")
print(f"Testing years: {CONFIG['years']}")
print(f"Expected runtime: ~15-20 minutes")
print("="*70)

# ============================================================================
# INITIALIZE
# ============================================================================

print("\nInitializing Google Earth Engine...")
try:
    ee.Initialize(project='ed-sayandasgupta97')
    print("✓ Earth Engine initialized")
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)

print(f"\nLoading mines from {CONFIG['input_geojson']}...")
mines_gdf = gpd.read_file(CONFIG['input_geojson'])

if mines_gdf.crs != 'EPSG:4326':
    mines_gdf = mines_gdf.to_crs('EPSG:4326')

# Get ONLY Mine #142
target_mine = mines_gdf.iloc[CONFIG['mine_id']]

print(f"\n✓ Loaded Mine #{CONFIG['mine_id']}")
print(f"  Area: {target_mine.geometry.area:.8f} sq degrees")
print(f"  Bounds: {target_mine.geometry.bounds}")

os.makedirs(CONFIG['output_dir'], exist_ok=True)

# ============================================================================
# FUNCTIONS
# ============================================================================

def get_landsat_collection(year):
    """Get Landsat collection."""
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
    """Calculate spectral indices."""
    if landsat_type == 'L8':
        image = image.select(
            ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'],
            ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
        )
    else:
        image = image.select(
            ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'],
            ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
        )
    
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
    """Sample points from polygon."""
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
    """Sample negative points from Zambia."""
    zambia_bounds = [21.999371, -18.079473, 33.705704, -8.224257]
    
    points = []
    attempts = 0
    max_attempts = n_points * 20
    
    while len(points) < n_points and attempts < max_attempts:
        x = np.random.uniform(zambia_bounds[0], zambia_bounds[2])
        y = np.random.uniform(zambia_bounds[1], zambia_bounds[3])
        point = Point(x, y)
        
        if not mine_geom.contains(point):
            points.append({'geometry': point, 'label': 0})
        attempts += 1
    
    return points


def extract_feature_values_batch(training_samples, year, batch_size=1000):
    """Extract features in batches."""
    collection, landsat_type = get_landsat_collection(year)
    
    count = collection.size().getInfo()
    print(f"  Available images for {year}: {count}")
    
    if count == 0:
        print(f"  ⚠ No imagery available for {year}")
        return None
    
    image = collection.median()
    image_with_indices = calculate_indices(image, landsat_type)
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
    """Classify and extract polygon."""
    from shapely.geometry import mapping
    
    print(f"\n  Classifying {year}...")
    
    collection, landsat_type = get_landsat_collection(year)
    ee_mine_geom = ee.Geometry(mapping(mine_geom))
    
    count = collection.filterBounds(ee_mine_geom).size().getInfo()
    print(f"  Images covering mine: {count}")
    
    if count == 0:
        print(f"  ⚠ No imagery covering mine for {year}")
        return None
    
    image = collection.filterBounds(ee_mine_geom).median()
    image_with_indices = calculate_indices(image, landsat_type)
    feature_bands = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'NDVI', 'NDBI', 'NDWI', 'BSI']
    features = image_with_indices.select(feature_bands)
    
    mine_image = features.clip(ee_mine_geom)
    sample_points = mine_image.sample(
        region=ee_mine_geom,
        scale=30,
        numPixels=2000,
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
    
    for fname in feature_names:
        if fname not in df.columns:
            df[fname] = 0
    
    X = df[feature_names]
    
    probs = clf.predict_proba(X)[:, 1]
    
    print(f"  Probability distribution:")
    print(f"    Min: {probs.min():.3f}")
    print(f"    Mean: {probs.mean():.3f}")
    print(f"    Max: {probs.max():.3f}")
    print(f"    Pixels > {CONFIG['classification_threshold']}: {(probs >= CONFIG['classification_threshold']).sum()}")
    
    mine_mask = probs >= CONFIG['classification_threshold']
    
    if mine_mask.sum() < CONFIG['min_pixels']:
        print(f"  ⚠ Only {mine_mask.sum()} pixels above threshold (need {CONFIG['min_pixels']})")
        return None
    
    mine_coords = coords[mine_mask]
    
    if len(mine_coords) >= 3:
        try:
            hull = ConvexHull(mine_coords)
            polygon = Polygon(mine_coords[hull.vertices])
            
            # Calculate area in km²
            area_sq_deg = polygon.area
            area_km2 = area_sq_deg * 111 * 111  # rough conversion
            
            print(f"  ✓ Created polygon with {len(hull.vertices)} vertices")
            print(f"    Area: {area_sq_deg:.8f} sq degrees = {area_km2:.2f} km²")
            
            return {
                'geometry': polygon,
                'year': year,
                'confidence': float(probs[mine_mask].mean()),
                'n_pixels': int(mine_mask.sum()),
                'area_sq_deg': float(area_sq_deg),
                'area_km2': float(area_km2)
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
    print(f"STEP 1: TRAIN CLASSIFIER ON 2024 DATA")
    print(f"{'='*70}")
    
    # Positive samples from THIS mine only
    print(f"\nSampling {CONFIG['positive_samples']} positive points from Mine #142...")
    positive_samples = sample_points_from_polygon(
        target_mine.geometry, 
        CONFIG['positive_samples'], 
        label=1
    )
    print(f"  ✓ Generated {len(positive_samples)} positive samples")
    
    # Negative samples from Zambia
    print(f"\nSampling {CONFIG['negative_samples']} negative points from Zambia...")
    negative_samples = sample_negative_points_zambia(
        CONFIG['negative_samples'],
        target_mine.geometry
    )
    print(f"  ✓ Generated {len(negative_samples)} negative samples")
    
    training_samples = positive_samples + negative_samples
    print(f"\n  Total training samples: {len(training_samples)}")
    
    # Extract features from 2024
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
            target_mine.geometry,
            clf,
            feature_names,
            year
        )
        
        if polygon_data:
            results[year] = polygon_data
            
            gdf = gpd.GeoDataFrame([polygon_data], crs='EPSG:4326')
            output_file = os.path.join(CONFIG['output_dir'], f'mine_142_{year}.geojson')
            gdf.to_file(output_file, driver='GeoJSON')
            
            print(f"  ✓ Saved to {output_file}")
        else:
            print(f"  ✗ No polygon extracted for {year}")
    
    # Summary
    print(f"\n{'='*70}")
    print(f"AREA PROGRESSION FOR MINE #142")
    print(f"{'='*70}")
    
    if len(results) > 0:
        print(f"\n📊 AREA OVER TIME:")
        print("-"*70)
        
        base_area = None
        for year in sorted(results.keys()):
            r = results[year]
            if base_area is None:
                base_area = r['area_km2']
                change_pct = 0
            else:
                change_pct = ((r['area_km2'] - base_area) / base_area) * 100
            
            print(f"  {year}: {r['area_km2']:8.2f} km² | {r['n_pixels']:5d} pixels | conf={r['confidence']:.3f} | change: {change_pct:+6.1f}%")
        
        # Analysis
        if len(results) >= 2:
            first_year = min(results.keys())
            last_year = max(results.keys())
            first_area = results[first_year]['area_km2']
            last_area = results[last_year]['area_km2']
            total_change = ((last_area - first_area) / first_area) * 100
            
            print(f"\n📈 OVERALL CHANGE ({first_year} → {last_year}):")
            print(f"  Area: {first_area:.2f} km² → {last_area:.2f} km²")
            print(f"  Change: {total_change:+.1f}%")
            
            if abs(total_change) < 5:
                print(f"  ✓ STABLE - mine size barely changed")
            elif total_change > 0:
                print(f"  ↗ EXPANSION - mine grew significantly!")
            else:
                print(f"  ↘ CONTRACTION - mine area decreased")
    
    print(f"\n{'='*70}")
    print(f"✓ Analysis complete! Check {CONFIG['output_dir']}/ for GeoJSON files")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()