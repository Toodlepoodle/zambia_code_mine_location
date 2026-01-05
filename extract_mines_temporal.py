#!/usr/bin/env python3
"""
Zambia Mine Temporal Polygon Extraction - INDIVIDUALIZED APPROACH
==================================================================
For EACH mine:
1. Train multiple ML models (RandomForest, XGBoost, GradientBoosting)
2. Test different hyperparameters
3. Validate on 2024 to pick best model
4. Extract 2007, 2014, 2018 using best model

Author: Tutu
Date: January 2026
"""

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from shapely.geometry import Point, Polygon, mapping
from scipy.spatial import ConvexHull
import json
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'input_geojson': 'data/mines_16_12_25.geojson',
    'output_dir': 'output',
    'validation_report': 'output/validation_report.csv',
    'years': [2007, 2014, 2018],  # Historical years to extract
    'cloud_cover_max': 20,
    'min_pixels': 5,
    'positive_samples': 500,  # Per mine
    'negative_samples': 500,  # Per mine
    
    # Models to test
    'models': {
        'RandomForest': RandomForestClassifier,
        'XGBoost': XGBClassifier,
        'GradientBoosting': GradientBoostingClassifier,
        'ExtraTrees': ExtraTreesClassifier
    },
    
    # Hyperparameter grid
    'thresholds': [0.3, 0.4, 0.5, 0.6],
    'n_estimators_options': [50, 100, 200],
    'max_depth_options': [10, 20, 30],
}

print("="*70)
print("INDIVIDUALIZED MINE TEMPORAL EXTRACTION")
print("="*70)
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

mines_gdf['mine_id'] = range(len(mines_gdf))
print(f"✓ Loaded {len(mines_gdf)} mines")

os.makedirs(CONFIG['output_dir'], exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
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


def extract_features_for_samples(training_samples, year):
    """Extract features from Landsat for training samples."""
    collection, landsat_type = get_landsat_collection(year)
    
    count = collection.size().getInfo()
    if count == 0:
        return None
    
    image = collection.median()
    image_with_indices = calculate_indices(image, landsat_type)
    feature_bands = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'NDVI', 'NDBI', 'NDWI', 'BSI']
    features = image_with_indices.select(feature_bands)
    
    # Process in batches
    batch_size = 500
    all_dfs = []
    
    for i in range(0, len(training_samples), batch_size):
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
        except:
            continue
    
    if not all_dfs:
        return None
    
    df = pd.concat(all_dfs, ignore_index=True)
    return df


def calculate_iou(pred_polygon, actual_polygon):
    """Calculate Intersection over Union."""
    try:
        intersection = pred_polygon.intersection(actual_polygon).area
        union = pred_polygon.union(actual_polygon).area
        
        if union == 0:
            return 0.0
        
        return intersection / union
    except:
        return 0.0


def extract_polygon_for_year(mine_geom, clf, feature_names, threshold, year):
    """Extract mine polygon for given year."""
    collection, landsat_type = get_landsat_collection(year)
    ee_mine_geom = ee.Geometry(mapping(mine_geom))
    
    count = collection.filterBounds(ee_mine_geom).size().getInfo()
    if count == 0:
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
        return None
    
    df = pd.DataFrame([f['properties'] for f in sample_data['features']])
    coords = np.array([[f['geometry']['coordinates'][0], 
                       f['geometry']['coordinates'][1]] 
                      for f in sample_data['features']])
    
    for fname in feature_names:
        if fname not in df.columns:
            df[fname] = 0
    
    X = df[feature_names]
    probs = clf.predict_proba(X)[:, 1]
    
    mine_mask = probs >= threshold
    
    if mine_mask.sum() < CONFIG['min_pixels']:
        return None
    
    mine_coords = coords[mine_mask]
    
    if len(mine_coords) >= 3:
        try:
            hull = ConvexHull(mine_coords)
            polygon = Polygon(mine_coords[hull.vertices])
            
            area_sq_deg = polygon.area
            area_km2 = area_sq_deg * 111 * 111
            
            return {
                'polygon': polygon,
                'area_km2': area_km2,
                'n_pixels': int(mine_mask.sum()),
                'confidence': float(probs[mine_mask].mean())
            }
        except:
            return None
    
    return None


def process_single_mine(mine_id, mine_row):
    """Process a single mine: tune model, extract temporal polygons."""
    
    print(f"\n{'='*70}")
    print(f"MINE #{mine_id}")
    print(f"{'='*70}")
    
    mine_geom = mine_row.geometry
    actual_2024_polygon = mine_geom
    
    # Generate training samples
    positive_samples = sample_points_from_polygon(
        mine_geom, 
        CONFIG['positive_samples'], 
        label=1
    )
    
    negative_samples = sample_negative_points_zambia(
        CONFIG['negative_samples'],
        mine_geom
    )
    
    training_samples = positive_samples + negative_samples
    
    # Extract features
    df_features = extract_features_for_samples(training_samples, year=2024)
    
    if df_features is None or len(df_features) < 100:
        print(f"  ✗ Failed to extract features")
        return None
    
    X = df_features.drop('label', axis=1)
    y = df_features['label']
    feature_names = X.columns.tolist()
    
    print(f"  Training samples: {len(X)} (mines: {(y==1).sum()}, non-mines: {(y==0).sum()})")
    
    # Test different models and hyperparameters
    print(f"\n  Testing models...")
    
    best_score = 0
    best_config = None
    best_clf = None
    
    results = []
    
    for model_name, ModelClass in CONFIG['models'].items():
        for n_est in CONFIG['n_estimators_options']:
            for max_depth in CONFIG['max_depth_options']:
                for threshold in CONFIG['thresholds']:
                    
                    # Train model
                    if model_name == 'XGBoost':
                        clf = ModelClass(
                            n_estimators=n_est,
                            max_depth=max_depth,
                            random_state=42,
                            n_jobs=-1,
                            verbosity=0
                        )
                    else:
                        clf = ModelClass(
                            n_estimators=n_est,
                            max_depth=max_depth,
                            random_state=42,
                            n_jobs=-1
                        )
                    
                    try:
                        clf.fit(X, y)
                    except:
                        continue
                    
                    # Predict 2024
                    result_2024 = extract_polygon_for_year(
                        mine_geom, clf, feature_names, threshold, 2024
                    )
                    
                    if result_2024 is None:
                        continue
                    
                    # Calculate IoU
                    iou = calculate_iou(result_2024['polygon'], actual_2024_polygon)
                    
                    # Area ratio
                    actual_area = actual_2024_polygon.area * 111 * 111
                    pred_area = result_2024['area_km2']
                    area_ratio = min(pred_area, actual_area) / max(pred_area, actual_area)
                    
                    # Combined score (IoU + area_ratio)
                    score = (iou + area_ratio) / 2
                    
                    results.append({
                        'model': model_name,
                        'n_est': n_est,
                        'depth': max_depth,
                        'threshold': threshold,
                        'iou': iou,
                        'area_ratio': area_ratio,
                        'score': score
                    })
                    
                    if score > best_score:
                        best_score = score
                        best_config = {
                            'model': model_name,
                            'n_est': n_est,
                            'depth': max_depth,
                            'threshold': threshold
                        }
                        best_clf = clf
    
    if best_config is None:
        print(f"  ✗ No valid configuration found")
        return None
    
    # Print best result
    print(f"\n  ✓ Best model: {best_config['model']}")
    print(f"    - n_estimators: {best_config['n_est']}")
    print(f"    - max_depth: {best_config['depth']}")
    print(f"    - threshold: {best_config['threshold']}")
    print(f"    - IoU: {best_score:.3f}")
    
    # Extract temporal polygons with best model
    print(f"\n  Extracting temporal polygons...")
    
    temporal_data = {}
    
    for year in [2007, 2014, 2018, 2024]:
        result = extract_polygon_for_year(
            mine_geom, 
            best_clf, 
            feature_names, 
            best_config['threshold'], 
            year
        )
        
        if result:
            temporal_data[year] = result
            print(f"    {year}: {result['area_km2']:7.2f} km² | {result['n_pixels']:4d} px | conf={result['confidence']:.3f}")
        else:
            print(f"    {year}: Not detected")
    
    # Calculate change
    if 2007 in temporal_data and 2024 in temporal_data:
        area_2007 = temporal_data[2007]['area_km2']
        area_2024 = temporal_data[2024]['area_km2']
        change_pct = ((area_2024 - area_2007) / area_2007) * 100
        
        if abs(change_pct) < 5:
            status = "STABLE"
        elif change_pct > 0:
            status = "EXPANSION"
        else:
            status = "CONTRACTION"
        
        print(f"\n  Change 2007→2024: {change_pct:+.1f}% ({status})")
    
    return {
        'mine_id': mine_id,
        'best_config': best_config,
        'best_score': best_score,
        'temporal_data': temporal_data
    }


# ============================================================================
# MAIN PROCESSING
# ============================================================================

def main():
    print(f"\n{'='*70}")
    print(f"PROCESSING {len(mines_gdf)} MINES")
    print(f"{'='*70}")
    
    all_results = []
    
    # Process each mine
    for idx, row in mines_gdf.iterrows():
        result = process_single_mine(idx, row)
        
        if result:
            all_results.append(result)
    
    print(f"\n{'='*70}")
    print(f"AGGREGATING RESULTS")
    print(f"{'='*70}")
    
    # Collect all polygons by year
    polygons_by_year = {year: [] for year in [2007, 2014, 2018]}
    
    validation_records = []
    
    for result in all_results:
        mine_id = result['mine_id']
        best_config = result['best_config']
        best_score = result['best_score']
        temporal_data = result['temporal_data']
        
        # Validation record
        val_rec = {
            'mine_id': mine_id,
            'best_model': best_config['model'],
            'best_threshold': best_config['threshold'],
            'best_n_est': best_config['n_est'],
            'best_depth': best_config['depth'],
            'iou_2024': best_score
        }
        
        for year in [2007, 2014, 2018, 2024]:
            if year in temporal_data:
                val_rec[f'area_{year}'] = temporal_data[year]['area_km2']
            else:
                val_rec[f'area_{year}'] = 0
        
        if 2007 in temporal_data and 2024 in temporal_data:
            change = ((temporal_data[2024]['area_km2'] - temporal_data[2007]['area_km2']) / temporal_data[2007]['area_km2']) * 100
            val_rec['change_pct'] = change
        else:
            val_rec['change_pct'] = np.nan
        
        validation_records.append(val_rec)
        
        # Add to year collections
        for year in [2007, 2014, 2018]:
            if year in temporal_data:
                polygons_by_year[year].append({
                    'geometry': temporal_data[year]['polygon'],
                    'mine_id': mine_id,
                    'year': year,
                    'area_km2': temporal_data[year]['area_km2'],
                    'confidence': temporal_data[year]['confidence']
                })
    
    # Save GeoJSON files
    print(f"\n  Saving GeoJSON files...")
    
    for year in [2007, 2014, 2018]:
        if polygons_by_year[year]:
            gdf = gpd.GeoDataFrame(polygons_by_year[year], crs='EPSG:4326')
            output_file = os.path.join(CONFIG['output_dir'], f'mines_{year}.geojson')
            gdf.to_file(output_file, driver='GeoJSON')
            
            total_area = gdf['area_km2'].sum()
            print(f"    ✓ {year}: {len(gdf)} mines, {total_area:.2f} km²")
        else:
            print(f"    ✗ {year}: No mines detected")
    
    # Save validation report
    df_val = pd.DataFrame(validation_records)
    df_val.to_csv(CONFIG['validation_report'], index=False)
    print(f"\n  ✓ Validation report: {CONFIG['validation_report']}")
    
    print(f"\n{'='*70}")
    print(f"COMPLETE!")
    print(f"{'='*70}")
    print(f"\nProcessed: {len(all_results)}/{len(mines_gdf)} mines")
    print(f"Output: 3 GeoJSON files + validation CSV")


if __name__ == "__main__":
    main()