import cv2
import os
# from natsort import natsorted

def create_video_from_images(image_dir, output_path, fps=10):
    """
    Combines all .png images in a folder into a .mp4 video.

    Parameters
    ----------
    image_dir : str
        Directory containing sequential images.
    output_path : str
        Full path of output video file (.mp4).
    fps : int, optional
        Frames per second for output video, default = 10.
    """
    # Get sorted list of PNG images
    images = [img for img in os.listdir(image_dir) if img.endswith(".png")]
    images = sorted(images)  # natural sort: 1,2,3,... not 1,10,2,...

    if len(images) == 0:
        print(f"No PNG images found in {image_dir}. Skipping video creation.")
        return

    # Read first image to get dimensions
    first_img = cv2.imread(os.path.join(image_dir, images[0]))
    if first_img is None:
        print(f"Could not read first image: {images[0]}")
        return
    height, width, layers = first_img.shape

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for .mp4
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Write frames
    for img_name in images:
        img_path = os.path.join(image_dir, img_name)
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"Warning: Skipping unreadable image {img_name}")
            continue
        out.write(frame)

    out.release()
    print(f"✅ Video saved: {output_path}")

def main():
    output_video_path = '/mnt/dev/uss_od/data/vis/'  # Output video path
    
    # Example usage
    image_directory = 'visualizations/test1/VIN103_F_Case4_Pole_Corner_2kph_T030'  # Directory with images
    videoname = image_directory.split('/')[-1]
    output_video_path = os.path.join(output_video_path, f"{videoname}.mp4")
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)

    create_video_from_images(image_directory, output_video_path, fps=10)

if __name__ == "__main__":  
    main()