import numpy as np
from .locus import compute_echo_points
import pandas as pd
import math

def process_row_to_bev(sensor_id_map, x_min,x_max, y_min,y_max, echo_indices, sensor_positions, sensor_mounts, row, pbar=None):
    """Convert one CSV row to BEV image."""
    # grid params
    res_x=res_y=0.05; Nx=int((x_max-x_min)/res_x); Ny=int((y_max-y_min)/res_y)
    count=np.zeros((Nx,Ny),int)
    amp_min=np.full((Nx,Ny),np.inf)
    amp_max=np.full((Nx,Ny),-np.inf)
    amp_sum = np.zeros((Nx,Ny))
    amp_cnt = np.zeros((Nx,Ny))
    ang_x=np.zeros((Nx,Ny)); ang_y=np.zeros((Nx,Ny))

    # --- NEW: initialize 3D echo collector (for side-view) ---
    echo_points = []   # will store only [x, y, z] of each echo
    
    tx = sensor_id_map.get(row['Sent_Sensors'])
    if tx is None: 
        return None, None

    for rx in sensor_positions:
        for e in echo_indices:
            dcol,fcol=f'{rx}_dist{e}',f'{rx}_h{e}'
            if dcol not in row or fcol not in row: continue
            dist_cm, amp=row[dcol], row[fcol]
            if pd.isna(dist_cm) or dist_cm<=0: continue
            total_path_m = dist_cm/100.0  # cm → m
            amp_abs = abs(amp)
            geometry = 'sphere' if tx==rx else 'ellipsoid'
            # For direct: total_path is two-way; radius = half
            path_for_geom = total_path_m/2 if geometry=='sphere' else total_path_m
            
            if rx == 'ROL':
                print(f"Frame {int(row.name):04d}: tx={tx}, ROL_dist1={row.get('ROL_dist1')}, amp={row.get('ROL_h1')}")
    
            pts = compute_echo_points(tx, rx, path_for_geom, geometry, sensor_mounts)
            if pts.size==0: continue

            # --- apply horizontal FOV filtering ---
            H_FOV_DEG = 45.0  # choose e.g. 35–60 for USS; tune later
            def wrap_pi(a):
                # wrap any angle to (-pi, pi]
                return (a + np.pi) % (2*np.pi) - np.pi
            if pts.size > 0:
                rx_pos = sensor_mounts[rx]['pos']          # [x_rx, y_rx, z_rx]
                rx_yaw = sensor_mounts[rx]['alpha']        # radians!
                # global bearing from receiver to each point
                bear = np.arctan2(pts[:, 1] - rx_pos[1], pts[:, 0] - rx_pos[0])  # radians
                # shortest signed difference between bearing and sensor yaw
                d = wrap_pi(bear - rx_yaw)
                # keep BOTH sides: |d| <= FOV/2
                half_fov = np.deg2rad(H_FOV_DEG)
                keep = np.abs(d) <= half_fov
                pts = pts[keep]
                if pts.size == 0:
                    continue
            
            # original
            inb=(pts[:,0]>=x_min)&(pts[:,0]<x_max)&(pts[:,1]>=y_min)&(pts[:,1]<y_max)
            pts=pts[inb]
            if pts.size==0: continue
            
            # --- NEW: keep these echo points for side-view ---
            echo_points.append(pts[pts[:,2] >= 0.0])   # only (x,y,z>0) (z>0 is important)
            
            # project each 3D point to 2D BEV grid
            ix=((pts[:,0]-x_min)/res_x).astype(int)
            iy=((pts[:,1]-y_min)/res_y).astype(int)
            uniq=set(zip(ix,iy))
            alpha = sensor_mounts[rx]['alpha']
            ca,sa=math.cos(alpha),math.sin(alpha)
            for i,j in uniq:
                if 0<=i<Nx and 0<=j<Ny:
                    count[i,j]+=1
                    amp_min[i,j]=min(amp_min[i,j],amp_abs)
                    amp_max[i,j]=max(amp_max[i,j],amp_abs)
                    ang_x[i,j]+=ca; ang_y[i,j]+=sa
                    amp_sum[i,j] += amp_abs
                    amp_cnt[i,j] += 1

            if pbar is not None:
                pbar.update(1)
                
    # --- compute amplitude difference ---
    amp_min[np.isinf(amp_min)] = 0
    amp_max[np.isinf(amp_max)] = 0
    amp_diff = amp_max - amp_min

    # --- compute average angle ---
    avg_angle = np.zeros_like(amp_diff)
    nz = count > 0
    avg_angle[nz] = np.degrees(np.arctan2(ang_y[nz], ang_x[nz]))

    # --- compute mean amplitude (avoid division by 0) ---
    mean_amp = np.zeros_like(amp_diff)
    valid = amp_cnt > 0
    mean_amp[valid] = amp_sum[valid] / amp_cnt[valid]

    # --- stack all four channels ---
    bev = np.stack([
        count.astype(float),   # 0
        amp_diff,              # 1
        avg_angle,             # 2
        mean_amp               # 3
    ], axis=-1)
    
     # ---- return BEV + all echo points for side-view ----
    if len(echo_points):
        echo_points = np.vstack(echo_points)  # (N,3)
    else:
        echo_points = np.empty((0, 3))

    return bev, echo_points