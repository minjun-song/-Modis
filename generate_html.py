import os
import numpy as np
import pandas as pd
import plotly.express as px
from pyhdf.SD import SD, SDC
import rad

# Settings
DATA_DIR = './data/radiance'
GEO_DIR = './data/geo'
OUTPUT_FILE = 'modis_map.html'
DOWNSAMPLE_RATE = 10 # Increase this if the resulting HTML is too large

def get_file_lists():
    if not os.path.exists(DATA_DIR):
        print(f"Error: {DATA_DIR} directory not found.")
        return [], []
    data_files = sorted([f for f in os.listdir(DATA_DIR) if f.lower().endswith('.hdf')])
    geo_files = sorted([f for f in os.listdir(GEO_DIR) if f.lower().endswith('.hdf')])
    return data_files, geo_files

def load_all_data():
    data_flist, geo_flist = get_file_lists()
    
    all_bt, all_lat, all_lon = [], [], []
    
    for data_fn in data_flist:
        fn_indicator = '.'.join(data_fn.strip().split('.')[1:4])
        geo_fn = next((f for f in geo_flist if fn_indicator in f), None)
        
        if not geo_fn:
            print(f"Warning: No matching geo file for {data_fn}")
            continue
            
        print(f"Processing: {data_fn}...")
        
        # Load Radiance
        data_path = os.path.join(DATA_DIR, data_fn)
        hdf = SD(data_path, SDC.READ)
        var_name = 'EV_1KM_Emissive'
        data_2d = hdf.select(var_name)
        raw_data = data_2d[10,:,:] # Band 31
        
        attr = data_2d.attributes(full=1)
        add_offset = attr["radiance_offsets"][0][10]
        scale_factor = attr["radiance_scales"][0][10]
        
        data = (raw_data - add_offset) * scale_factor
        bt = rad.RAD2BT(11.0, data)
        
        # Load Geo
        geo_path = os.path.join(GEO_DIR, geo_fn)
        hdf_geo = SD(geo_path, SDC.READ)
        lat = hdf_geo.select('Latitude')[:,:]
        lon = hdf_geo.select('Longitude')[:,:]
        
        # Downsample and append
        all_bt.append(bt[::DOWNSAMPLE_RATE, ::DOWNSAMPLE_RATE].flatten())
        all_lat.append(lat[::DOWNSAMPLE_RATE, ::DOWNSAMPLE_RATE].flatten())
        all_lon.append(lon[::DOWNSAMPLE_RATE, ::DOWNSAMPLE_RATE].flatten())
        
    return np.concatenate(all_bt), np.concatenate(all_lat), np.concatenate(all_lon)

def main():
    print("Starting static HTML generation...")
    try:
        bt, lat, lon = load_all_data()
        
        if len(bt) == 0:
            print("No data found to plot.")
            return

        df = pd.DataFrame({
            'Latitude': lat,
            'Longitude': lon,
            'Brightness Temp (K)': bt
        })
        
        # Remove NaN values if any
        df = df.dropna()
        
        print(f"Creating map with {len(df):,} data points...")
        
        fig = px.scatter_mapbox(
            df, 
            lat="Latitude", 
            lon="Longitude", 
            color="Brightness Temp (K)",
            color_continuous_scale="jet",
            range_color=[220, 310],
            zoom=3,
            center={"lat": np.mean(lat), "lon": np.mean(lon)},
            mapbox_style="carto-positron",
            title="MODIS Band 31 Brightness Temperature"
        )
        fig.update_traces(marker={'size': 4})
        fig.update_layout(margin={"r":0,"t":40,"l":0,"b":0}, height=800)
        
        print(f"Saving to {OUTPUT_FILE}...")
        fig.write_html(OUTPUT_FILE)
        print("Done! You can now open modis_map.html in your browser.")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        print("\nNote: Make sure you have the following packages installed:")
        print("pip install pandas plotly pyhdf")

if __name__ == "__main__":
    main()
