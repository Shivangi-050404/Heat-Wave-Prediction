
"""
import xarray as xr
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score, mean_squared_error

def load_nc(path, var):
    ds = xr.open_dataset(path, chunks={"time": 100})
    
    ds = ds.isel(valid_time=slice(0, 2000), latitude=slice(0, 10), longitude=slice(0, 10))
    
    return ds[var].to_dataframe().reset_index()


base = "D:/heatwave_random_forest/data"
ds = xr.open_dataset(f"{base}/tmax_1980-2024_DM.nc")  # valid_time_bnds,mx2t
print(list(ds.data_vars))
ds1 = xr.open_dataset(f"{base}/tmin_1980-2024_DM.nc")
print(list(ds1.data_vars))
ds2 = xr.open_dataset(f"{base}/u10-1980-2024_DM.nc")
print(list(ds2.data_vars))
ds3 = xr.open_dataset(f"{base}/v10-1980-2024_DM.nc")
print(list(ds3.data_vars))
ds4 = xr.open_dataset(f"{base}/Dew_P_T_1980-2024_DM.nc")
print(list(ds4.data_vars))
ds5 = xr.open_dataset(f"{base}/era5_2m_temp_1980-2024_Daily.nc")
print(list(ds5.data_vars))
ds6 = xr.open_dataset(f"{base}/Ev_1980-2024_DM.nc")
print(list(ds6.data_vars))
ds7 = xr.open_dataset(f"{base}/S_N_Rad_1980-2024_DM_new.nc")
print(list(ds7.data_vars))
ds8 = xr.open_dataset(f"{base}/S_N_Rad_D_1980-2024_DM.nc")
print(list(ds8.data_vars))


import xarray as xr
import os

base = "D:/heatwave_random_forest/data"

files = [
    "tmax_1980-2024_DM.nc",
    "tmin_1980-2024_DM.nc",
    "u10-1980-2024_DM.nc",
    "v10-1980-2024_DM.nc",
    "Dew_P_T_1980-2024_DM.nc",
    "era5_2m_temp_1980-2024_Daily.nc",
    "Ev_1980-2024_DM.nc",
    "S_N_Rad_1980-2024_DM_new.nc",
    "S_N_Rad_D_1980-2024_DM.nc"
]

for file in files:
    
    print(f"Checking: {file}")
   

    path = os.path.join(base, file)

    # Check file exists
    if not os.path.exists(path):
        print("File NOT found!")
        continue

    # Open dataset
    ds = xr.open_dataset(path)

    # Print variables
    print("Variables:", list(ds.data_vars))

    # Print dimensions
    print("Dimensions:", ds.dims)

    # Detect time dimension automatically
    time_dim = None
    for dim in ds.dims:
        if "time" in dim.lower():
            time_dim = dim
            break

    if time_dim is None:
        print(" No time dimension found!")
        continue

    print(f"Time dimension detected: {time_dim}")

    # Length of time
    print(f"Total timesteps: {ds.dims[time_dim]}")

    # Print time range
    try:
        print("Start time:", ds[time_dim].min().values)
        print("End time  :", ds[time_dim].max().values)
    except:
        print(" Could not read time values")

    # File size
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"File size: {size_mb:.2f} MB")

"""

import xarray as xr
import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score

# import
location="D:/heatwave_random_forest/data"
start_year,end_year=1985, 2024
lat_slice, lon_slice=slice(0, 10), slice(0, 10)
threshold=313.15  # 40°C

chunks=[(1985, 1995), (1996, 2005), (2006, 2015), (2016, 2024)]

def load_all_data(start, end):
    def load_nc(file, var, new_name):
        path=os.path.join(location, file)
        ds=xr.open_dataset(path).sel(valid_time=slice(f"{start}-01-01", f"{end}-12-31"))
        ds=ds.isel(latitude=lat_slice, longitude=lon_slice)
        return ds[var].to_dataframe().reset_index().rename(columns={"valid_time": "time", var: new_name})

    # Loading all features
    df= load_nc("tmax_1980-2024_DM.nc", "mx2t", "tmax")
    df= df.merge(load_nc("tmin_1980-2024_DM.nc", "mn2t", "tmin"), on=["time","latitude","longitude"])
    df= df.merge(load_nc("u10-1980-2024_DM.nc", "u10", "u10"), on=["time","latitude","longitude"])
    df= df.merge(load_nc("v10-1980-2024_DM.nc", "v10", "v10"), on=["time","latitude","longitude"])
    df= df.merge(load_nc("Dew_P_T_1980-2024_DM.nc", "d2m", "dew"), on=["time","latitude","longitude"])
    df= df.merge(load_nc("era5_2m_temp_1980-2024_Daily.nc", "t2m", "t2m"), on=["time","latitude","longitude"])
    df= df.merge(load_nc("Ev_1980-2024_DM.nc", "e", "evap"), on=["time","latitude","longitude"])
    df= df.merge(load_nc("S_N_Rad_1980-2024_DM_new.nc", "ssr", "ssr"), on=["time","latitude","longitude"])
    df= df.merge(load_nc("S_N_Rad_D_1980-2024_DM.nc", "ssrd", "ssrd"), on=["time","latitude","longitude"])

    df= df.sort_values(["latitude", "longitude", "time"])

    # Shifting all features by 1 day  (predicting "today" using "yesterday's" data)
    
    original_cols= ["tmin", "u10", "v10", "dew", "t2m", "evap", "ssr", "ssrd", "tmax"]
    for col in original_cols:
        df[f"{col}_lag1"] = df.groupby(["latitude","longitude"])[col].shift(1)
    
    return df.dropna()

features= [f"{col}_lag1" for col in ["tmin", "u10", "v10", "dew", "t2m", "evap", "ssr", "ssrd", "tmax"]]
target= "tmax"

# Storage for results
rf_results= []
xgb_results= []

for start, end in chunks:
    print(f"Processing Chunk: {start}-{end}")
    df_chunk= load_all_data(start, end)
    
    # Spliting into train/test
    split_idx= int(len(df_chunk) * 0.8)
    train,test= df_chunk.iloc[:split_idx], df_chunk.iloc[split_idx:]
    
    # 1. Random Forest
    rf= RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
    rf.fit(train[features], train[target])
    rf_predict= rf.predict(test[features])
    
    # 2. XGBoost
    xgb= XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, n_jobs=-1)
    xgb.fit(train[features], train[target])
    xgb_predict= xgb.predict(test[features])

   
    # Results calculation
    def get_metrics(y_true, y_pred):
        r2= r2_score(y_true, y_pred)
        rmse= np.sqrt(mean_squared_error(y_true, y_pred))
        y_true_bin= (y_true>threshold).astype(int)
        try:
            auc= roc_auc_score(y_true_bin, y_pred)
        except:
            auc= np.nan
        return r2, rmse, auc

    # Calculate metrics for this specific chunk
    rf_m= get_metrics(test[target], rf_predict)
    xgb_m= get_metrics(test[target], xgb_predict)

    rf_results.append(rf_m)
    xgb_results.append(xgb_m)

    print(f"\n Results for Chunk {start}-{end}:")
    print(f"  Random Forest -> R2: {rf_m[0]:.4f} | RMSE: {rf_m[1]:.4f} | AUC: {rf_m[2]:.4f}")
    print(f"  XGBoost       -> R2: {xgb_m[0]:.4f} | RMSE: {xgb_m[1]:.4f} | AUC: {xgb_m[2]:.4f}")
    print("-" * 50)
    
# --- FINAL AVERAGING ---
rf_avg= np.nanmean(rf_results, axis=0)
xgb_avg= np.nanmean(xgb_results, axis=0)

print("\n" + "="*30)
print(f"Average result (Across all chunks)")
print("-" * 30)
print(f"Random Forest -> R2: {rf_avg[0]:.3f}, RMSE: {rf_avg[1]:.3f}, AUC: {rf_avg[2]:.3f}")
print(f"XGBoost       -> R2: {xgb_avg[0]:.3f}, RMSE: {xgb_avg[1]:.3f}, AUC: {xgb_avg[2]:.3f}")
print("="*30)