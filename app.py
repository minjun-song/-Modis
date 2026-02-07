import streamlit as st
import os
import numpy as np
import plotly.express as px
from pyhdf.SD import SD, SDC
import rad
import pandas as pd

# Page config
st.set_page_config(page_title="MODIS Satellite Data Viewer", layout="wide")

st.title("🛰️ MODIS Satellite Data Visualization")
st.markdown("""
이 프로그램은 Terra/MODIS 데이터를 웹에서 인터랙티브하게 시각화합니다. 
왼쪽 사이드바에서 파일을 선택하고 시각화 옵션을 조절할 수 있습니다.
""")

# Constants
DATA_DIR = './data/radiance'
GEO_DIR = './data/geo'

@st.cache_data
def get_file_lists():
    if not os.path.exists(DATA_DIR):
        return [], []
    data_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith('.hdf')]
    geo_files = [f for f in os.listdir(GEO_DIR) if f.lower().endswith('.hdf')]
    return sorted(data_files), sorted(geo_files)

@st.cache_data
def load_modis_data(data_fname, geo_fname):
    # Read Radiance Data
    hdf = SD(data_fname, SDC.READ)
    var_name = 'EV_1KM_Emissive'
    data_2d = hdf.select(var_name)
    raw_data = data_2d[:,:]
    raw_data = raw_data[10,:,:] # Band 31
    
    attr = data_2d.attributes(full=1)
    add_offset = attr["radiance_offsets"][0][10]
    scale_factor = attr["radiance_scales"][0][10]
    
    # Get Radiance
    data = (raw_data - add_offset) * scale_factor
    BT = rad.RAD2BT(11.0, data)
    
    # Read Geolocation Data
    hdf_geo = SD(geo_fname, SDC.READ)
    lat = hdf_geo.select('Latitude')[:,:]
    lon = hdf_geo.select('Longitude')[:,:]
    
    return BT, lat, lon

# Sidebar
st.sidebar.header("Settings")
data_flist, geo_flist = get_file_lists()

if not data_flist:
    st.error(f"데이터 파일이 {DATA_DIR} 폴더에 없습니다.")
    st.stop()

selected_data_fn = st.sidebar.selectbox("Select Data File", data_flist)

# Find matching geo file
fn_indicator = '.'.join(selected_data_fn.strip().split('.')[1:4])
selected_geo_fn = None
for geo_fn in geo_flist:
    if fn_indicator in geo_fn:
        selected_geo_fn = geo_fn
        break

if not selected_geo_fn:
    st.sidebar.error(f"Matching Geo file not found for {fn_indicator}")
    st.stop()

st.sidebar.success(f"Matched Geo file: {selected_geo_fn}")

# Visualization options
st.sidebar.subheader("Visualization Options")
vmin = st.sidebar.slider("Min Temperature (K)", 200, 300, 220)
vmax = st.sidebar.slider("Max Temperature (K)", 240, 340, 310)
colormap = st.sidebar.selectbox("Colormap", ["jet", "RdYlBu_r", "viridis", "magma"], index=0)
downsample = st.sidebar.number_input("Downsampling Rate (1=Full, 10=Fast)", 1, 50, 5)

# Load and process data
with st.spinner("Loading data..."):
    data_path = os.path.join(DATA_DIR, selected_data_fn)
    geo_path = os.path.join(GEO_DIR, selected_geo_fn)
    bt, lat, lon = load_modis_data(data_path, geo_path)

    # Downsample for performance
    bt_sub = bt[::downsample, ::downsample].flatten()
    lat_sub = lat[::downsample, ::downsample].flatten()
    lon_sub = lon[::downsample, ::downsample].flatten()
    
    df = pd.DataFrame({
        'Latitude': lat_sub,
        'Longitude': lon_sub,
        'Brightness Temp (K)': bt_sub
    })

# Main display
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("Map View")
    
    fig = px.scatter_mapbox(
        df, 
        lat="Latitude", 
        lon="Longitude", 
        color="Brightness Temp (K)",
        color_continuous_scale=colormap,
        range_color=[vmin, vmax],
        size_max=2,
        zoom=3,
        center={"lat": np.mean(lat_sub), "lon": np.mean(lon_sub)},
        mapbox_style="carto-positron"
    )
    fig.update_traces(marker={'size': 3})
    fig.update_layout(margin={"r":0,"t":0,"l":0,"b":0}, height=700)
    
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Statistics")
    st.write(f"**Data points displayed:** {len(df):,}")
    st.write(f"**Mean BT:** {df['Brightness Temp (K)'].mean():.2f} K")
    st.write(f"**Max BT:** {df['Brightness Temp (K)'].max():.2f} K")
    st.write(f"**Min BT:** {df['Brightness Temp (K)'].min():.2f} K")
    
    st.subheader("About")
    st.info("""
    - **Variable:** Band 31 (11 μm) Brightness Temperature
    - **Original Script:** 01_read_MODIS.py
    - **Platform:** Terra/MODIS
    """)

st.divider()
st.caption("Developed by Antigravity AI")
