import os
import pandas as pd
from matplotlib import pyplot as plt
import matplotlib.patches as patches

FORWARD_SENSORS = ['FOL', 'FIL', 'FIR', 'FOR']
MARKERS = {1: 'o', 2: 's', 3: '^'}  # circle, square, triangle
COLORS  = {'FOL': 'red', 'FIL': 'green', 'FIR': 'blue', 'FOR': 'orange'}
    
def return_df(file_path):
    """
    Reads the CSV file and returns a DataFrame.

    Parameters:
    - file_path: str, path to the CSV file.

    Returns:
    - df: pd.DataFrame, DataFrame containing the dataset.
    """
    df = pd.read_csv(file_path)
    return df

def plot_vehicle_top_view(ax=None, position=(0.72, 0.50, 0.25, 0.35), colors=None):
    """
    Draws a top-view schematic of the vehicle with forward sensor positions.
    
    Parameters:
    - ax: matplotlib Axes object to draw on. If None, creates a new inset axes.
    - position: tuple (left, bottom, width, height) defining inset placement 
                when ax is None (fractional figure coords).
    - colors: dict mapping sensor names -> color. Optional; defaults used if not provided.
    """
    # Default colors for sensors if not provided
    if colors is None:
        colors = {'FOL':'red','FIL':'green','FIR':'blue','FOR':'orange'}
    
    # Create inset axes if not supplied
    if ax is None:
        ax = plt.axes(position)
    ax.set_aspect('equal')
    ax.axis('off')

    # Draw vehicle rectangle
    car = patches.Rectangle((-1.5, -3), 3, 6, linewidth=1.5,
                            edgecolor='black', facecolor='#d0d0d0')
    ax.add_patch(car)

    # Label front and rear
    ax.text(0, 2.8, "F", ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(0, -2.8, "R", ha='center', va='center', fontsize=10, fontweight='bold')

    # Define sensor mount positions (approx. coordinates, meters)
    sensor_positions = {
        'FOL': (-1.3,  3.0),
        'FIL': (-0.5,  3.0),
        'FIR': ( 0.5,  3.0),
        'FOR': ( 1.3,  3.0)
    }

    # Plot each sensor
    for sensor, (x, y) in sensor_positions.items():
        color = colors.get(sensor, 'black')
        ax.plot(x, y, 'o', color=color, markersize=10)
        ax.text(x, y+0.25, sensor, color=color, fontsize=8, ha='center', fontweight='bold')

    ax.set_xlim(-2, 2)
    ax.set_ylim(-3.5, 3.5)
    return ax


def read_forward_sensor_data(df):
    """
    Reads the DataFrame and extracts forward sensor data.

    Parameters:
    - df: pd.DataFrame, DataFrame containing the dataset.

    Returns:
    - forward_data: pd.DataFrame, DataFrame containing only forward sensor data.
    - total_frames: int, total number of frames in the dataset.
    """

    # List forward sensor columns for convenience
    forward_cols = []
    for sensor in FORWARD_SENSORS:
        for echo in [3, 2, 1]:  # echo numbers 3,2,1 as in column names
            forward_cols += [f"{sensor}_w{echo}", f"{sensor}_conf{echo}", 
                             f"{sensor}_h{echo}", f"{sensor}_dist{echo}"]

    # Create a DataFrame with only forward sensor data
    forward_data = df[forward_cols]

    # Get total number of frames
    total_frames = len(df)

    return forward_data, total_frames

def analyze_forward_sensor_data(df):
    """
    Analyzes forward sensor data to find the first detection of a wall echo.

    Parameters:
    - df: pd.DataFrame, DataFrame containing forward sensor data.
    """
    # Find the first detection frame for each forward sensor (echo1, nearest echo)
    for sensor in FORWARD_SENSORS:
        dist_col = f"{sensor}_dist1"
        # Mask where a real distance (<10000 and >0) is reported
        dist = abs(df[dist_col]) # NOTE:- dist +ve: direct, -ve: indirect
        detections = df[(dist > 0) & (dist < 10000)] # valid detections
        if not detections.empty:
            first_idx = detections.index[0]
            first_dist = df.loc[first_idx, dist_col]
            print(f"{sensor} first wall echo detected at frame {first_idx}, distance = {first_dist} mm.")

def plot_amp_vs_dist(df, plot_save_path):
    # Scatter plot of amplitude vs distance for all forward sensor echoes
    plt.figure(figsize=(7,5))

    for sensor in FORWARD_SENSORS:
        for echo in [1, 2, 3]:
            dist_col = f"{sensor}_dist{echo}"
            amp_col  = f"{sensor}_h{echo}"
            # Take points where a valid distance is recorded
            mask = (df[dist_col] > 0) & (df[dist_col] < 10000)
            plt.scatter(df[dist_col][mask], df[amp_col][mask],
                        color=COLORS[sensor], marker=MARKERS[echo], 
                        alpha=0.7, label=f"{sensor} echo{echo}")
    plt.xlabel('Distance to wall (cm)')
    plt.ylabel('Echo amplitude (arb. units)')
    plt.title('Echo Amplitude vs Distance for Forward Sensors')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.savefig(os.path.join(plot_save_path, 'forward_sensors_amp_vs_dist.png'), bbox_inches='tight')


def plot_time_vs_dist(df, plot_save_path):
    """
    Plots distance to obstacle vs time for forward sensors using Firing_Timestamp.
    
    Parameters:
    - df: pd.DataFrame, DataFrame containing the dataset.
    """
    # Normalize timestamps: start from zero and convert ms → seconds
    time_s = (df['Firing_Timestamp'] - df['Firing_Timestamp'].iloc[0]) / 1000.0

    plt.figure(figsize=(8,5))
    for sensor in FORWARD_SENSORS:
        dist_col = f"{sensor}_dist1"
        mask = (df[dist_col] > 0) & (df[dist_col] < 10000)
        plt.plot(time_s[mask], df[dist_col][mask],
                label=sensor, linewidth=1.5)

    plt.xlabel("Time (s)")
    plt.ylabel("Distance to obstacle (mm)")
    plt.title("Forward Sensor Distance vs Time (using Firing_Timestamp)")
    plt.grid(True)

    # Plot Vehicle Top View 
    plot_vehicle_top_view(colors=COLORS, position=(0.72, 0.50, 0.25, 0.35))

    plt.savefig(os.path.join(plot_save_path, 'forward_sensors_distance_vs_time.png'), bbox_inches='tight')

    