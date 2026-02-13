import pyrealsense2 as rs
import numpy as np
import open3d as o3d

# --- CONFIGURATION ---
MAX_VIEW_DEPTH_METERS = 2.0  # Only show points within 2 meters (ignores deep background)

def main():
    # 1. Setup the RealSense Pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Enable streams (Note: Open3D expects RGB, not BGR like OpenCV!)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)

    print("Starting Camera... Preparing 3D Space.")
    profile = pipeline.start(config)
    
    # 2. Optimize Depth Sensor
    depth_sensor = profile.get_device().first_depth_sensor()
    if depth_sensor.supports(rs.option.visual_preset):
        depth_sensor.set_option(rs.option.visual_preset, 4) # High Density

    # Align depth to color so the textures paint perfectly on the 3D points
    align = rs.align(rs.stream.color)

    # Grab camera intrinsics (Open3D needs this to calculate perspective distortion)
    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    pinhole_camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(
        intrinsics.width, intrinsics.height, 
        intrinsics.fx, intrinsics.fy, 
        intrinsics.ppx, intrinsics.ppy
    )

    # 3. Setup the Open3D Visualizer Window
    vis = o3d.visualization.Visualizer()
    vis.create_window("Pipe 3D Point Cloud", width=1024, height=768)
    
    # Create an empty point cloud object to hold our data
    pcd = o3d.geometry.PointCloud()
    is_first_frame = True

    print("--- Controls ---")
    print("Left Click + Drag  : Rotate")
    print("Right Click + Drag : Pan / Move")
    print("Scroll Wheel       : Zoom")
    print("Close the window to exit.")

    try:
        while True:
            # 4. Get Frames
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue

            # Convert to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            # 5. Convert to Open3D Image formats
            o3d_depth = o3d.geometry.Image(depth_image)
            o3d_color = o3d.geometry.Image(color_image)

            # 6. Create RGBD (Red-Green-Blue-Depth) Image
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d_color, o3d_depth, 
                depth_scale=1000.0, 
                depth_trunc=MAX_VIEW_DEPTH_METERS, 
                convert_rgb_to_intensity=False
            )

            # 7. Generate the 3D Point Cloud from the RGBD data
            temp_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
                rgbd, pinhole_camera_intrinsic
            )

            # By default, 3D math puts the camera upside down. We flip it right-side up.
            temp_pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])

            # Update our main point cloud with the new data
            pcd.points = temp_pcd.points
            pcd.colors = temp_pcd.colors

            # 8. Render the View
            if is_first_frame:
                vis.add_geometry(pcd)
                is_first_frame = False
            else:
                vis.update_geometry(pcd)
            
            # Keep the window responsive and draw the new frame
            if not vis.poll_events():
                break # Exit if the user closes the window
                
            vis.update_renderer()

    finally:
        pipeline.stop()
        vis.destroy_window()
        print("Camera Stopped.")

if __name__ == "__main__":
    main()