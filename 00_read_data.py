from lib.data_visualization.utils import plot_amp_vs_dist, plot_time_vs_dist, read_forward_sensor_data, return_df, analyze_forward_sensor_data

def main():
    file_path = 'data/approaching_wall/DT_CVADAS_VIN103_FPA_ForcedNoise_55cmWall_4kph_T011_4(in).csv'  

    # 1. Read the CSV file into a DataFrame
    df = return_df(file_path)
    
    # 2. Read forward sensor data
    forward_data, total_frames = read_forward_sensor_data(df)
    print(f"Total Frames: {total_frames}")
    # print("Forward Sensor Data Sample:")
    # print(forward_data.head())
    
    # 3. Analyze forward sensor data
    analyze_forward_sensor_data(forward_data)
    
    # 4. Plot amplitude vs distance for forward sensors
    plot_save_path = 'data/approaching_wall/vis'
    plot_amp_vs_dist(forward_data, plot_save_path)

    # 5. Plot time vs distance for forward sensors 
    # plot_time_vs_dist(df, plot_save_path)
    
if __name__ == "__main__":
    main()