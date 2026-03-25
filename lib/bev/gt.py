import numpy as np
import pandas as pd

def compute_distance_to_object(df, sensor_mounts, odo_col='Odo_x',
                               stop_distance_cm=55.0):
    """
    Compute distance from front sensors to object for each frame.

    Parameters
    ----------
    df : pd.DataFrame
        CSV data containing 'Odo_x' in cm (increasing toward wall).
    sensor_mounts : dict
        From your sensor.yaml parser; positions in meters.
    odo_col : str
        Column name of odometry.
    stop_distance_cm : float
        Known final distance (in cm) between front bumper/sensor and object.

    Returns
    -------
    df : pd.DataFrame
        Original dataframe with new column 'Dist_to_Object_cm'.
    """

    # 1. Get mean x-position of front sensors (convert m→cm)
    x_front_sensor_cm = 100 * np.mean([
        sm['pos'][0] for name, sm in sensor_mounts.items()
        if name.upper().startswith('F')
    ])

    # 2. Final odometry reading (cm)
    odo_final = df[odo_col].iloc[-1]

    # 3. Object absolute x position
    x_object = odo_final + x_front_sensor_cm + stop_distance_cm

    # 4. Distance from each sensor to object in meters
    df['Dist_to_Object_m'] = (x_object - (df[odo_col] + x_front_sensor_cm)) / 100.0

    return df
