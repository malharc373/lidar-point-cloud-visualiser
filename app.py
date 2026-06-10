import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="LiDAR Point Cloud Visualiser", page_icon="📡", layout="wide")
st.title("📡 LiDAR Point Cloud Visualiser & Classifier")
st.markdown("Simulates airborne LiDAR returns, classifies ground/vegetation/building points, generates a DTM, and computes canopy height model (CHM).")

with st.sidebar:
    st.header("Point Cloud")
    n_points   = st.slider("Total Points", 1000, 50000, 15000, 1000)
    seed       = st.number_input("Seed", value=42)
    area_size  = st.slider("Area Size (m)", 50, 500, 200)
    st.header("Scene Composition")
    pct_ground  = st.slider("Ground (%)",    10, 60, 35)
    pct_low_veg = st.slider("Low Veg (%)",   5,  30, 20)
    pct_med_veg = st.slider("Med Veg (%)",   5,  30, 20)
    pct_high_veg= st.slider("High Veg (%)",  5,  30, 15)
    pct_building= st.slider("Buildings (%)", 5,  30, 10)
    st.header("Classification")
    eps_cluster = st.slider("DBSCAN eps (m)", 0.5, 10.0, 3.0, 0.5)
    min_samples = st.slider("DBSCAN min_samples", 3, 20, 5)
    st.header("Visualisation")
    point_size  = st.slider("Point Size", 1, 5, 2)
    max_display = st.slider("Max Display Points", 1000, 20000, 8000, 500)

np.random.seed(int(seed))
N = int(n_points)
A = int(area_size)

total_p = pct_ground + pct_low_veg + pct_med_veg + pct_high_veg + pct_building
counts  = np.array([pct_ground, pct_low_veg, pct_med_veg, pct_high_veg, pct_building],
                    dtype=float)
counts  = (counts / counts.sum() * N).astype(int)
counts[-1] = N - counts[:-1].sum()

CLASS_NAMES  = ["Ground","Low Vegetation","Medium Vegetation","High Vegetation","Building"]
CLASS_COLORS = ["#8B4513","#90EE90","#228B22","#006400","#FF6B6B"]

def make_ground(n):
    x = np.random.uniform(0, A, n)
    y = np.random.uniform(0, A, n)
    z = (2 * np.sin(x/A * 2*np.pi) + 2 * np.cos(y/A * 2*np.pi)
         + np.random.normal(0, 0.3, n))
    return x, y, z, np.zeros(n, dtype=int)

def make_vegetation(n, min_h, max_h, cls_idx):
    n_clusters = max(1, n // 50)
    cx = np.random.uniform(5, A-5, n_clusters)
    cy = np.random.uniform(5, A-5, n_clusters)
    idx = np.random.randint(0, n_clusters, n)
    x   = cx[idx] + np.random.normal(0, 2.5, n)
    y   = cy[idx] + np.random.normal(0, 2.5, n)
    h   = np.random.uniform(min_h, max_h, n)
    gnd = (2 * np.sin(x/A * 2*np.pi) + 2 * np.cos(y/A * 2*np.pi))
    z   = gnd + h
    return x.clip(0, A), y.clip(0, A), z, np.full(n, cls_idx, dtype=int)

def make_buildings(n):
    n_buildings = max(1, n // 80)
    bx = np.random.uniform(10, A-10, n_buildings)
    by = np.random.uniform(10, A-10, n_buildings)
    bh = np.random.uniform(8, 25, n_buildings)
    bw = np.random.uniform(8, 20, n_buildings)
    idx = np.random.randint(0, n_buildings, n)
    x   = bx[idx] + np.random.uniform(-bw[idx]/2, bw[idx]/2)
    y   = by[idx] + np.random.uniform(-bw[idx]/2, bw[idx]/2)
    z_type = np.random.choice(["roof","wall"], n, p=[0.7, 0.3])
    z   = np.where(z_type == "roof",
                   bh[idx] + np.random.normal(0, 0.2, n),
                   np.random.uniform(0, bh[idx], n))
    return x.clip(0, A), y.clip(0, A), z, np.full(n, 4, dtype=int)

all_pts = []
all_pts.append(make_ground(counts[0]))
all_pts.append(make_vegetation(counts[1], 0.1, 1.0, 1))
all_pts.append(make_vegetation(counts[2], 1.0, 5.0, 2))
all_pts.append(make_vegetation(counts[3], 5.0, 25.0, 3))
all_pts.append(make_buildings(counts[4]))

xs = np.concatenate([p[0] for p in all_pts])
ys = np.concatenate([p[1] for p in all_pts])
zs = np.concatenate([p[2] for p in all_pts])
cs = np.concatenate([p[3] for p in all_pts])

pts = pd.DataFrame({"X": xs, "Y": ys, "Z": zs, "Class": cs,
                     "ClassName": [CLASS_NAMES[c] for c in cs]})

# ── DTM / DSM / CHM ───────────────────────────────────────────────────────────
res = 5
gx = np.arange(0, A, res)
gy = np.arange(0, A, res)
GX, GY = np.meshgrid(gx, gy)
DTM = np.zeros_like(GX, dtype=float)
DSM = np.zeros_like(GX, dtype=float)

ground_pts = pts[pts["Class"] == 0]
all_pts_df = pts

for i in range(len(gy)):
    for j in range(len(gx)):
        mask_g = ((ground_pts["X"] >= gx[j]) & (ground_pts["X"] < gx[j]+res) &
                  (ground_pts["Y"] >= gy[i]) & (ground_pts["Y"] < gy[i]+res))
        mask_a = ((all_pts_df["X"] >= gx[j]) & (all_pts_df["X"] < gx[j]+res) &
                  (all_pts_df["Y"] >= gy[i]) & (all_pts_df["Y"] < gy[i]+res))
        DTM[i,j] = ground_pts[mask_g]["Z"].min() if mask_g.sum() > 0 else np.nan
        DSM[i,j] = all_pts_df[mask_a]["Z"].max() if mask_a.sum() > 0 else np.nan

CHM = np.where(~np.isnan(DTM) & ~np.isnan(DSM), DSM - DTM, np.nan)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Points",      f"{N:,}")
c2.metric("Ground Points",     f"{(cs==0).sum():,}")
c3.metric("Vegetation Points", f"{((cs>=1)&(cs<=3)).sum():,}")
c4.metric("Building Points",   f"{(cs==4).sum():,}")
c5.metric("Max Height (m)",    f"{zs.max():.1f}")

tab1, tab2, tab3, tab4 = st.tabs(["☁️ 3D Point Cloud", "🗺️ DTM / CHM",
                                    "📊 Height Distribution", "🏗️ Building Detection"])

with tab1:
    disp_idx = np.random.choice(len(pts), min(int(max_display), len(pts)), replace=False)
    disp     = pts.iloc[disp_idx]
    fig = go.Figure()
    for cls_idx, (cls_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        sub = disp[disp["Class"] == cls_idx]
        if len(sub) == 0: continue
        fig.add_trace(go.Scatter3d(
            x=sub["X"], y=sub["Y"], z=sub["Z"],
            mode="markers",
            marker=dict(size=point_size, color=color, opacity=0.7),
            name=cls_name))
    fig.update_layout(template="plotly_dark", height=600,
                      scene=dict(xaxis_title="Easting (m)",
                                  yaxis_title="Northing (m)",
                                  zaxis_title="Elevation (m)",
                                  camera=dict(eye=dict(x=1.5, y=1.5, z=0.8))))
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = make_subplots(rows=1, cols=3,
                          subplot_titles=("DTM (Ground)", "DSM (Surface)", "CHM (Canopy Height)"))
    fig2.add_trace(go.Heatmap(z=DTM, colorscale="earth",
                               colorbar=dict(title="m", x=0.3)), 1, 1)
    fig2.add_trace(go.Heatmap(z=DSM, colorscale="earth",
                               colorbar=dict(title="m", x=0.65)), 1, 2)
    fig2.add_trace(go.Heatmap(z=CHM, colorscale="Greens",
                               colorbar=dict(title="m", x=1.0)), 1, 3)
    fig2.update_layout(template="plotly_dark", height=380)
    st.plotly_chart(fig2, use_container_width=True)

    chm_flat = CHM[~np.isnan(CHM)]
    if len(chm_flat) > 0:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Mean Canopy Height", f"{chm_flat.mean():.1f} m")
        d2.metric("Max Canopy Height",  f"{chm_flat.max():.1f} m")
        d3.metric("75th Percentile",    f"{np.percentile(chm_flat, 75):.1f} m")
        d4.metric("Cover > 2m",         f"{(chm_flat > 2).mean()*100:.1f}%")

with tab3:
    fig3 = go.Figure()
    for cls_idx, (cls_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        vals = pts[pts["Class"] == cls_idx]["Z"]
        if len(vals) == 0: continue
        fig3.add_trace(go.Histogram(x=vals, name=cls_name,
                                     marker_color=color, opacity=0.7,
                                     nbinsx=50))
    fig3.update_layout(template="plotly_dark", height=400, barmode="overlay",
                       title="Point Height Distribution by Class",
                       xaxis_title="Height (m)", yaxis_title="Count")
    st.plotly_chart(fig3, use_container_width=True)

    class_counts = pts["ClassName"].value_counts()
    fig4 = go.Figure(go.Pie(labels=class_counts.index, values=class_counts.values,
                             marker_colors=CLASS_COLORS, hole=0.4))
    fig4.update_layout(template="plotly_dark", height=320,
                       title="Point Classification Distribution")
    st.plotly_chart(fig4, use_container_width=True)

with tab4:
    bld_pts = pts[pts["Class"] == 4][["X","Y","Z"]].copy()
    if len(bld_pts) < 10:
        st.info("Not enough building points for clustering.")
    else:
        scaler_xy = StandardScaler()
        bld_xy = scaler_xy.fit_transform(bld_pts[["X","Y"]])
        db = DBSCAN(eps=float(eps_cluster)/A, min_samples=int(min_samples))
        bld_pts["Cluster"] = db.fit_predict(bld_xy)
        n_buildings = (bld_pts["Cluster"] >= 0).sum()
        n_clusters  = bld_pts["Cluster"].nunique() - (1 if -1 in bld_pts["Cluster"].values else 0)

        c1, c2 = st.columns(2)
        c1.metric("Detected Building Clusters", n_clusters)
        c2.metric("Building Points Classified",  n_buildings)

        fig5 = go.Figure()
        for cluster_id in sorted(bld_pts["Cluster"].unique()):
            sub = bld_pts[bld_pts["Cluster"] == cluster_id]
            color = "#607D8B" if cluster_id == -1 else f"hsl({(cluster_id * 47) % 360},70%,60%)"
            name  = "Noise" if cluster_id == -1 else f"Building {cluster_id+1}"
            fig5.add_trace(go.Scatter3d(
                x=sub["X"], y=sub["Y"], z=sub["Z"],
                mode="markers",
                marker=dict(size=3, color=color, opacity=0.8),
                name=name))
        fig5.update_layout(template="plotly_dark", height=480,
                           scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)",
                                       zaxis_title="Z (m)"),
                           title="Building Cluster Detection (DBSCAN)")
        st.plotly_chart(fig5, use_container_width=True)