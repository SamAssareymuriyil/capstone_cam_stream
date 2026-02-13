"""
RealSense Video Streaming Server with Pipe Inspection
Captures RealSense depth+color feed and performs ovality analysis for pipe inspection
"""

from flask import Flask, render_template, Response, request
import pyrealsense2 as rs
import numpy as np
import cv2
import sys
import threading
import time


class RealSenseCamera:
    """
    Singleton RealSense camera handler with depth + color streaming
    """
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        """Singleton pattern - only one instance allowed"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize RealSense pipeline (only once)"""
        if self._initialized:
            return
            
        # --- CONFIGURATION FOR 12-INCH PIPE ---
        self.SLICE_DEPTH_MM = 500       # Look ~2.3 feet down the pipe
        self.OVALITY_THRESHOLD = 0.15   # 15% deviation triggers defect
        self.MIN_CONTOUR_SIZE = 4000    # Tunnel hole must be large
        self.MIN_DIAMETER = 80          # The open tunnel should be at least 80px wide
        self.VIEW_RADIUS = 230          # Camera maximum vertical view
        
        # Pipeline setup
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        print(f"Starting RealSense Camera... Looking down 12-inch pipe at {self.SLICE_DEPTH_MM}mm")
        
        try:
            self.profile = self.pipeline.start(self.config)
        except RuntimeError as e:
            raise RuntimeError(
                f"Error: Could not start RealSense pipeline. "
                f"Please ensure your RealSense camera is connected. Details: {e}"
            )
        
        # Set depth sensor to High Density preset
        depth_sensor = self.profile.get_device().first_depth_sensor()
        if depth_sensor.supports(rs.option.visual_preset):
            depth_sensor.set_option(rs.option.visual_preset, 4)  # High Density
        
        # Initialize filters
        self.align = rs.align(rs.stream.color)
        self.spatial = rs.spatial_filter()
        self.temporal = rs.temporal_filter()
        self.hole_filling = rs.hole_filling_filter()
        
        # Pre-calculate ignore mask for circular viewport
        H, W = 480, 640
        Y, X = np.ogrid[:H, :W]
        center_y, center_x = H / 2, W / 2
        dist_from_center = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2)
        self.ignore_mask = dist_from_center > self.VIEW_RADIUS
        self.center_x = center_x
        self.center_y = center_y
        
        # Frame storage
        self.color_image = None
        self.depth_image = None
        self.lock = threading.Lock()
        
        # Start background frame capture thread
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.capture_thread.start()
        
        self._initialized = True
        print("RealSense Camera initialized successfully")
    
    def _capture_frames(self):
        """Background thread to continuously capture frames"""
        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=5000)
                aligned_frames = self.align.process(frames)
                
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()
                
                if not depth_frame or not color_frame:
                    continue
                
                # Apply filters to depth
                depth_frame = self.spatial.process(depth_frame)
                depth_frame = self.temporal.process(depth_frame)
                depth_frame = self.hole_filling.process(depth_frame)
                
                # Convert to numpy arrays
                depth_image = np.asanyarray(depth_frame.get_data())
                color_image = np.asanyarray(color_frame.get_data())
                
                # Black out the corners
                depth_image[self.ignore_mask] = 0
                
                # Store frames
                with self.lock:
                    self.depth_image = depth_image.copy()
                    self.color_image = color_image.copy()
                    
            except Exception as e:
                print(f"Warning: Frame capture error: {e}")
                time.sleep(0.1)
    
    def get_raw_frame(self):
        """
        Get raw color frame as JPEG bytes
        
        Returns:
            bytes: JPEG-encoded frame data, or None if no frame available
        """
        with self.lock:
            if self.color_image is None:
                return None
            
            color = self.color_image.copy()
        
        # Add simple overlay
        cv2.putText(color, "RAW MODE", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(color, "RealSense D435", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Encode as JPEG
        ret, jpeg = cv2.imencode('.jpg', color, [cv2.IMWRITE_JPEG_QUALITY, 85])
        
        if not ret:
            return None
        
        return jpeg.tobytes()
    
    def get_ovality_frame(self):
        """
        Process frame with ovality inspection logic and return as JPEG bytes
        
        Returns:
            bytes: JPEG-encoded processed frame, or None if processing fails
        """
        with self.lock:
            if self.color_image is None or self.depth_image is None:
                return None
            
            color_image = self.color_image.copy()
            depth_image = self.depth_image.copy()
        
        # Find the "Open Tunnel" (Everything further than SLICE_DEPTH_MM)
        mask = cv2.inRange(depth_image, self.SLICE_DEPTH_MM, 10000)
        
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        largest_cnt = None
        max_area = 0
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > self.MIN_CONTOUR_SIZE:
                pts = cnt.reshape(-1, 2)
                distances = np.sqrt((pts[:, 0] - self.center_x) ** 2 + 
                                   (pts[:, 1] - self.center_y) ** 2)
                
                # Boundary check: skip if touches edge
                if np.max(distances) >= (self.VIEW_RADIUS - 3):
                    continue
                
                if len(cnt) >= 5:
                    temp_ellipse = cv2.fitEllipse(cnt)
                    (temp_xc, temp_yc), (temp_d1, temp_d2), temp_angle = temp_ellipse
                    if min(temp_d1, temp_d2) < self.MIN_DIAMETER:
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
                
                if ovality_score > self.OVALITY_THRESHOLD:
                    status_color = (0, 0, 255)  # Red
                    status_text = f"DEFECT: OVAL {ovality_score:.1%}"
                    cv2.line(color_image, (int(xc), int(yc)), 
                            (int(xc + d1 / 2), int(yc)), (0, 0, 255), 2)
                else:
                    status_text = f"OK: {ovality_score:.1%}"
        
        # GUI Elements
        cv2.circle(color_image, (int(self.center_x), int(self.center_y)), 
                  self.VIEW_RADIUS, (100, 100, 100), 2)
        
        # Debug window in corner
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_small = cv2.resize(mask_bgr, (160, 120))
        color_image[0:120, 0:160] = mask_small
        cv2.rectangle(color_image, (0, 0), (160, 120), (255, 255, 255), 1)
        
        # Status text
        cv2.putText(color_image, f"Ovality: {ovality_score:.3f}", (180, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(color_image, status_text, (180, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(color_image, f"Wall Depth: {self.SLICE_DEPTH_MM}mm", (180, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Encode as JPEG
        ret, jpeg = cv2.imencode('.jpg', color_image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        
        if not ret:
            return None
        
        return jpeg.tobytes()
    
    def __del__(self):
        """Release RealSense resources"""
        if hasattr(self, 'running'):
            self.running = False
        
        if hasattr(self, 'capture_thread') and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)
        
        if hasattr(self, 'pipeline'):
            try:
                self.pipeline.stop()
                print("RealSense pipeline stopped")
            except:
                pass


def gen(camera, mode='raw'):
    """
    Generator function that yields frame data in MJPEG format
    
    Args:
        camera (RealSenseCamera): Instance of RealSenseCamera class
        mode (str): Processing mode - 'raw' or 'ovality'
        
    Yields:
        bytes: Frame data in multipart HTTP format
    """
    while True:
        if mode == 'ovality':
            frame = camera.get_ovality_frame()
        else:
            frame = camera.get_raw_frame()
        
        if frame is None:
            # Wait a bit and try again
            time.sleep(0.03)
            continue
        
        # Yield frame in multipart format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# Initialize Flask app
app = Flask(__name__)

# Global camera instance
camera = None


def get_camera():
    """
    Lazy initialization of camera instance
    
    Returns:
        RealSenseCamera: Global camera instance
    """
    global camera
    if camera is None:
        try:
            camera = RealSenseCamera()
        except RuntimeError as e:
            print(f"Error initializing RealSense camera: {e}", file=sys.stderr)
            raise
    return camera


@app.route('/')
def index():
    """
    Home page route - renders the video streaming interface
    
    Returns:
        str: Rendered HTML template
    """
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """
    Video streaming route - returns MJPEG stream
    Query parameter 'mode' can be 'raw' or 'ovality'
    
    Returns:
        Response: Flask response with multipart MJPEG stream
    """
    mode = request.args.get('mode', 'raw')
    
    if mode not in ['raw', 'ovality']:
        return "Invalid mode. Use 'raw' or 'ovality'", 400
    
    try:
        return Response(
            gen(get_camera(), mode=mode),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )
    except RuntimeError as e:
        return f"RealSense Camera Error: {e}", 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return "Page not found", 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return f"Internal server error: {error}", 500


if __name__ == '__main__':
    print("Starting RealSense Pipe Inspection Server...")
    print("Access the stream at: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    
    try:
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=True,
            threaded=True,
            use_reloader=False  # Disable reloader to prevent duplicate camera initialization
        )
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        # Cleanup camera on exit
        if camera is not None:
            del camera
