from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import os
from tqdm import tqdm
import yaml
from pathlib import Path

from lib.bev.sensor import sensor_mounting_parsing
from lib.bev.data import data_parsing
from lib.bev.util import aggregate_bevs, aggregate_points
from lib.bev.main import process_row_to_bev
from lib.bev.vis import visualize_bev
from lib.bev.gt import compute_distance_to_object

WINDOW_SIZE = 16   # number of frames to aggregate
X_MIN,X_MAX, Y_MIN,Y_MAX = -0.0, 10.0, -4.0, 4.0
MIN_ECHOS = 5
visualization_savedir = 'visualizations'

if __name__ == "__main__":
    
    # 1. Set configuration for data parsing
    bumper_type = 'tungsten'  # 'tungsten' or other types if available
    bumper_position = 'front'   # 'front' or 'rear'
    object_type = 'pole'       # 'wall' or 'curb'
    approach = 'perpendicular' # 'perpendicular' or other approaches if available
    
    # 2.1 Get sensor mounting info
    echo_indices, sensor_positions, sensor_mounts = sensor_mounting_parsing(bumper_type, bumper_position)
    print(f"echo_indices {echo_indices}, sensor_positions {sensor_positions}, sensor_mounts {sensor_mounts}")
    
    # 2.2 Get selected videos based on configuration
    selected_videos = data_parsing(bumper_position, object_type, approach)

    # 2.3 Create output directory
    output_dir = os.path.join(visualization_savedir, "test1")
    if not os.path.exists(output_dir): os.makedirs(output_dir, exist_ok=True)

    # 3. Process each selected video
    for csv_path, sensor_id_map in selected_videos[1:]:
        
        # Create Output dir
        filename = csv_path.split('/')[-1].replace('.csv','')
        visualization_savedir = os.path.join(output_dir, filename)
        if not os.path.exists(visualization_savedir): os.makedirs(visualization_savedir)
        
        print(f"Processing file: {csv_path}")
        df = pd.read_csv(csv_path)

        # Compute distance to object
        df = compute_distance_to_object(df, sensor_mounts, stop_distance_cm=55.0)

        n_rows = len(df)
        print(f"Processing {n_rows} frames...")

        bev_buffer = deque(maxlen=WINDOW_SIZE)
        points_buffer = deque(maxlen=2)
        
        for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc="Frames")):
            bev, points = process_row_to_bev(sensor_id_map,\
                                                X_MIN,X_MAX, Y_MIN,Y_MAX, \
                                            echo_indices, sensor_positions, sensor_mounts, row)
            
            if bev is None: 
                print(f"bev is None at frame {i}, skipping...")
                continue
            bev_buffer.append(bev)

            if points.size > 0: points_buffer.append(points)
    
            # aggregate last N frames (smoothing)
            if len(bev_buffer) == 0: continue
            if len(points_buffer) == 0: continue
            bev_smooth = aggregate_bevs(bev_buffer)
            points_smooth = aggregate_points(points_buffer)
            
            # TODO:
            # Filter bev and then visualize
            # currently filtering is done inside vis which is incorrect
            save_path = os.path.join(visualization_savedir, f"bev_frame_{i:04d}.png")
            visualize_bev(bev_smooth, points_smooth, save_path, sensor_mounts=sensor_mounts, \
                sensor_positions=sensor_positions, extent=[X_MIN, X_MAX, Y_MIN, Y_MAX],
                min_echoes=MIN_ECHOS)
        
