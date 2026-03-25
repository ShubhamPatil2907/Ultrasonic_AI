import yaml
import os
import math
import numpy as np

def sensor_mounting_parsing(bumper_type='tungsten', bumper_position='front'):
    """Return sensor mounting info based on bumper position."""

    with open("config/sensor.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # 1. Get echo indices
    echo_indices = cfg['echo_indices']
    
    # 2. Sensor Positions
    sensor_positions = list(cfg[bumper_type][bumper_position].keys())
    
    # 3. Sensor mounting table (X,Y,Z in mm, Alpha/Beta in degrees)
    sensor_mounts_mm = {}
    for sensor_position in sensor_positions:
        sensor_mounts_mm[sensor_position] = {'pos': np.array(cfg[bumper_type][bumper_position][sensor_position]['pos']),
                                             'alpha': cfg[bumper_type][bumper_position][sensor_position]['alpha'],
                                             'beta': cfg[bumper_type][bumper_position][sensor_position]['beta']}
    
    # convert to meters + radians
    sensor_mounts = {}
    for k,v in sensor_mounts_mm.items():
        alpha_deg = v['alpha']
        beta_deg  = v['beta']
        sensor_mounts[k] = {
            'pos': v['pos'] / 1000.0,                 # mm → m
            'alpha': math.radians(alpha_deg),          # degrees → radians
            'beta':  math.radians(beta_deg)            # degrees → radians
        }
    
    if bumper_position == 'rear':
        raise ValueError("Rear bumper processing is not supported in this version.")
        # sensor_mounts = normalize_rear_yaws(sensor_mounts)
    
    return echo_indices, sensor_positions, sensor_mounts

