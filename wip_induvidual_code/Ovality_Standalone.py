import pyrealsense2 as rs
import numpy as np
import cv2

# --- CONFIGURATION FOR 12-INCH PIPE ---
SLICE_DEPTH_MM = 500       # INCREASED: Look ~2.3 feet down the pipe
OVALITY_THRESHOLD = 0.15   # 10% deviation triggers defect
MIN_CONTOUR_SIZE = 4000    # Tunnel hole must be large
MIN_DIAMETER = 80         # INCREASED: The open tunnel should be at least 100px wide
VIEW_RADIUS = 230          # INCREASED: Give the camera maximum vertical view

def main():
    pipeline = rs.pipeline()
    config = rs.config()
    
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

    print(f"Starting Camera... Looking down 12-inch pipe at {SLICE_DEPTH_MM}mm")
    profile = pipeline.start(config)

    depth_sensor = profile.get_device().first_depth_sensor()
    if depth_sensor.supports(rs.option.visual_preset):
        depth_sensor.set_option(rs.option.visual_preset, 4) # High Density

    align = rs.align(rs.stream.color)
    spatial = rs.spatial_filter()
    temporal = rs.temporal_filter()
    hole_filling = rs.hole_filling_filter()

    H, W = 480, 640
    Y, X = np.ogrid[:H, :W]
    center_y, center_x = H/2, W/2
    dist_from_center = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
    
    ignore_mask = dist_from_center > VIEW_RADIUS

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue

            # Apply temporal and spatial filters
            depth_frame = spatial.process(depth_frame)
            depth_frame = temporal.process(depth_frame)
            depth_frame = hole_filling.process(depth_frame)

            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            # Black out the corners
            depth_image[ignore_mask] = 0

            # Find the "Open Tunnel" (Everything further than 700mm)
            mask = cv2.inRange(depth_image, SLICE_DEPTH_MM, 10000) 
            
            kernel = np.ones((7,7), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            largest_cnt = None
            max_area = 0

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > MIN_CONTOUR_SIZE:
                    pts = cnt.reshape(-1, 2)
                    distances = np.sqrt((pts[:, 0] - center_x)**2 + (pts[:, 1] - center_y)**2)
                    
                    # Boundary check: If the open tunnel touches the very edge of our mask, skip it.
                    if np.max(distances) >= (VIEW_RADIUS - 3):
                        continue
                        
                    if len(cnt) >= 5:
                        temp_ellipse = cv2.fitEllipse(cnt)
                        (temp_xc, temp_yc), (temp_d1, temp_d2), temp_angle = temp_ellipse
                        if min(temp_d1, temp_d2) < MIN_DIAMETER:
                            continue 
                    else:
                        continue 
                        
                    if area > max_area:
                        max_area = area
                        largest_cnt = cnt

            status_color = (0, 255, 0)
            status_text = "Searching..."
            ovality_score = 0.0

            if largest_cnt is not None:
                # Draw the jagged real-world shape (Green)
                cv2.drawContours(color_image, [largest_cnt], 0, (0, 255, 0), 4)

                if len(largest_cnt) >= 5:
                    ellipse = cv2.fitEllipse(largest_cnt)
                    (xc, yc), (d1, d2), angle = ellipse
                    
                    major = max(d1, d2)
                    minor = min(d1, d2)

                    if major > 0:
                        ovality_score = 1.0 - (minor / major)

                    # Draw the perfect math shape (Orange)
                    cv2.ellipse(color_image, ellipse, (0, 165, 255), 2)
                    
                    if ovality_score > OVALITY_THRESHOLD:
                        status_color = (0, 0, 255) # Red
                        status_text = f"DEFECT: OVAL {ovality_score:.1%}"
                        cv2.line(color_image, (int(xc), int(yc)), (int(xc+d1/2), int(yc)), (0,0,255), 2)
                    else:
                        status_text = f"OK: {ovality_score:.1%}"

            # GUI
            cv2.circle(color_image, (int(center_x), int(center_y)), VIEW_RADIUS, (100, 100, 100), 2)

            # Debug window in corner
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            mask_small = cv2.resize(mask_bgr, (160, 120))
            color_image[0:120, 0:160] = mask_small
            cv2.rectangle(color_image, (0,0), (160,120), (255,255,255), 1)

            cv2.putText(color_image, f"Ovality: {ovality_score:.3f}", (180, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(color_image, status_text, (180, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(color_image, f"Wall Depth: {SLICE_DEPTH_MM}mm", (180, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

            cv2.imshow('Inside Pipe Inspector', color_image)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()