import yaml
import os
from pathlib import Path

def data_parsing(bumper_position='front_bumper', object_type='wall', approach='perpendicular'):

    with open("config/dataset.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    dataset_root = Path(cfg["dataset_root"])
    print("Dataset root:", dataset_root)
    
    # Example: access all wall recordings from front bumper
    selected_videos_cfg = cfg["recordings"][bumper_position][object_type][approach]
    # selected_videos = [os.path.join(dataset_root, p) for p in selected_videos_cfg]
    
    selected_videos = []
    for selected_video in selected_videos_cfg:
        
        if 'sensor_id_map' not in selected_video or 'path' not in selected_video:
            raise ValueError("sensor_id_map or path is missing in dataset.yaml for the selected video.")

        video_path = selected_video['path']
        sensor_id_map = selected_video['sensor_id_map']
        
        full_path = os.path.join(dataset_root, video_path)
        selected_videos.append((full_path, sensor_id_map))
    return selected_videos