# RealSense Pipe Inspection Server

A production-ready Python application that streams Intel RealSense D435 camera feed with real-time pipe ovality analysis for industrial inspection.

## Features

- **RealSense Integration**: Captures both depth and color streams from Intel RealSense D435
- **Singleton Pattern**: Thread-safe camera initialization with proper resource management
- **Dual Modes**: 
  - **Raw Mode**: Unprocessed color video feed
  - **Ovality Analysis**: Real-time pipe deformation detection with visual overlays
- **MJPEG Streaming**: Low-latency video delivery via Flask
- **NumPy 2.x Compatible**: Uses OpenCV 4.10.x for full NumPy 2.x support
- **Responsive UI**: Modern web interface with mode switching buttons

## Project Structure

```
.
├── app.py                 # Main Flask application with RealSense integration
├── templates/
│   └── index.html        # Web interface with mode selector
└── requirements.txt      # Python dependencies
```

## Hardware Requirements

- **Intel RealSense D435** (or compatible depth camera)
- USB 3.0 port
- Recommended: Intel i5 or better for real-time processing

## Installation

### 1. Install RealSense SDK

**Ubuntu/Linux:**
```bash
sudo apt-key adv --keyserver keyserver.ubuntu.com --recv-key F6E65AC044F831AC80A06380C8B3A55A6F3EFCDE
sudo add-apt-repository "deb https://librealsense.intel.com/Debian/apt-repo $(lsb_release -cs) main"
sudo apt-get update
sudo apt-get install librealsense2-dkms librealsense2-utils librealsense2-dev
```

**Windows:**
Download and install the [Intel RealSense SDK](https://github.com/IntelRealSense/librealsense/releases)

**macOS:**
```bash
brew install librealsense
```

### 2. Create Python Environment

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Running the Server

```bash
python app.py
```

The server will start on `http://localhost:5000`

### Accessing the Interface

1. Open your web browser
2. Navigate to: `http://localhost:5000`
3. Use the mode selector buttons to switch between:
   - **Raw Feed**: Unprocessed camera view
   - **Ovality Analysis**: Real-time pipe inspection

### Remote Access

To access from other devices on your network:
```bash
# Find your IP address
# Linux/Mac: ifconfig or ip addr
# Windows: ipconfig

# Access from other device
http://YOUR_IP:5000
```

## Configuration

### Pipe Inspection Parameters

Edit the configuration constants in `app.py` (lines 35-40):

```python
SLICE_DEPTH_MM = 500       # Depth to analyze (mm)
OVALITY_THRESHOLD = 0.15   # Defect threshold (15%)
MIN_CONTOUR_SIZE = 4000    # Minimum tunnel area (px²)
MIN_DIAMETER = 80          # Minimum tunnel diameter (px)
VIEW_RADIUS = 230          # Circular viewport radius (px)
```

### Camera Settings

Modify RealSense stream resolution (lines 45-47):

```python
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
```

Available resolutions: 1920×1080, 1280×720, 640×480, 424×240

## How It Works

### Ovality Detection Algorithm

1. **Frame Acquisition**: Captures aligned depth + color frames
2. **Depth Filtering**: Applies spatial, temporal, and hole-filling filters
3. **Slice Extraction**: Isolates pipe cross-section at configured depth (500mm)
4. **Contour Detection**: Finds the largest valid pipe boundary
5. **Ellipse Fitting**: Fits an ideal ellipse to the contour
6. **Ovality Calculation**: `ovality = 1 - (minor_axis / major_axis)`
7. **Defect Detection**: Flags if ovality > 15% threshold

### Visual Indicators

- **Green Contour**: Actual detected pipe boundary
- **Orange Ellipse**: Fitted ideal circular shape
- **Red Line**: Major axis (shown when defect detected)
- **Corner Preview**: Binary mask showing depth slice

## API Endpoints

### GET `/`
Returns the main web interface

### GET `/video_feed?mode=<mode>`
Returns MJPEG video stream

**Parameters:**
- `mode`: `raw` or `ovality` (default: `raw`)

**Example:**
```
http://localhost:5000/video_feed?mode=ovality
```

## Troubleshooting

### Camera Not Found

**Error**: `Could not start RealSense pipeline`

**Solutions:**
1. Verify camera connection with Intel RealSense Viewer
2. Check USB 3.0 connection (blue port)
3. Try different USB port
4. Run with sudo (Linux): `sudo python app.py`
5. Check camera permissions (Linux):
   ```bash
   sudo usermod -a -G video $USER
   # Log out and log back in
   ```

### NumPy 2.x Import Error

**Error**: `ImportError: numpy.core.multiarray failed to import`

**Solution:**
Ensure you're using OpenCV 4.10.0.84 or newer:
```bash
pip install --upgrade opencv-python==4.10.0.84
```

### Performance Issues

If the stream is slow or laggy:

1. **Lower resolution** (edit app.py):
   ```python
   config.enable_stream(rs.stream.depth, 424, 240, rs.format.z16, 30)
   config.enable_stream(rs.stream.color, 424, 240, rs.format.bgr8, 30)
   ```

2. **Reduce JPEG quality** (edit app.py, line 152):
   ```python
   ret, jpeg = cv2.imencode('.jpg', color, [cv2.IMWRITE_JPEG_QUALITY, 70])
   ```

3. **Disable depth filters** (comment out lines 104-106)

### Flask Debug Mode Issues

If you see duplicate camera initialization:

The app already sets `use_reloader=False` to prevent this. If issues persist, run in production mode:
```bash
gunicorn -w 1 -b 0.0.0.0:5000 --threads 4 app:app
```

## Production Deployment

For production use:

1. **Install Gunicorn**:
   ```bash
   pip install gunicorn
   ```

2. **Run with Gunicorn**:
   ```bash
   gunicorn -w 1 -b 0.0.0.0:5000 --threads 4 --timeout 120 app:app
   ```
   
   **Note**: Use only 1 worker (`-w 1`) to prevent multiple camera instances

3. **Set up HTTPS** with nginx reverse proxy

4. **Add authentication** for production access

## Technical Details

### Threading Model

- **Main Thread**: Flask request handling
- **Background Thread**: Continuous frame capture from RealSense
- **Lock Protection**: Thread-safe access to shared frame buffers

### Memory Management

- Frames are copied to prevent buffer corruption
- Camera resources automatically released on shutdown
- Singleton pattern prevents duplicate initialization

### Filter Pipeline

1. **Spatial Filter**: Reduces depth noise
2. **Temporal Filter**: Smooths across frames
3. **Hole Filling Filter**: Fills missing depth data

## Dependencies

- **Flask** (3.0.0): Web framework
- **OpenCV** (4.10.0.84): Computer vision (NumPy 2.x compatible)
- **NumPy** (2.4.2): Numerical computing
- **pyrealsense2** (2.55.1): Intel RealSense SDK Python bindings

## Future Enhancements

- [ ] Add 3D point cloud visualization (Open3D integration)
- [ ] Record inspection sessions to video files
- [ ] Export defect reports as PDF
- [ ] Multi-camera support
- [ ] Machine learning defect classification
- [ ] REST API for automated inspection

## License

This project is provided as-is for industrial inspection and development purposes.

## Support

For RealSense SDK issues, consult the [Intel RealSense documentation](https://dev.intelrealsense.com/).

For application issues, check the console output for detailed error messages.

## Author

Built for industrial pipe inspection using Intel RealSense depth sensing technology.
