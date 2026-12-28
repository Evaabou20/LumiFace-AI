# ✨ LumiFace AI

### Intelligent Photo Enhancement & Virtual Beauty Studio

LumiFace AI is an AI-powered facial enhancement and photo editing application that combines computer vision, facial landmark detection, image processing, and virtual makeup to deliver customizable beauty transformations.

Built with Python, MediaPipe, OpenCV, NumPy, and Streamlit, LumiFace AI provides an interactive editing experience with adjustable enhancement controls, virtual makeup presets, facial reshaping, and before-and-after image comparisons.

## 🌐 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lumiface-ai.streamlit.app/)

**[Launch LumiFace AI](https://lumiface-ai.streamlit.app/)**

Explore LumiFace AI directly in your browser without installing any software.

The application is deployed on Streamlit Community Cloud and integrates real-time facial landmark detection, customizable facial enhancements, virtual makeup, and interactive image comparisons.

## 🎯 Project Objectives

- Develop an intelligent facial enhancement application.
- Apply AI-powered facial landmark detection for targeted image editing.
- Implement facial reshaping using geometric transformations.
- Create customizable virtual makeup and retouching tools.
- Optimize image processing through vectorization and session-based caching.
- Deliver an intuitive and interactive user interface.

## 👩🏻‍💻 Developer

**Eva Abou Harb**

Artificial Intelligence & Robotics | Computer Vision | Machine Learning

Developed as an independent AI engineering portfolio project.

## 🚀 Key Features

### ✨ Intelligent Facial Retouching

- Skin smoothing with facial region masking.
- Automated blemish detection and removal.
- Teeth whitening.
- Eye enhancement.

### 💎 Facial Reshaping

- Face slimming.
- Jawline reshaping.
- Nose reshaping using Delaunay triangulation and affine transformations.
- Eye enlargement.
- Lip enhancement.

### 💄 Virtual Makeup

- Foundation.
- Lipstick.
- Blush.
- Eyeshadow.
- Highlighter.
- Customizable colors and intensity controls.

### 🌸 Makeup Presets

- Natural Beauty
- Soft Glam
- Golden Hour
- Evening Glam

### 🎚️ Image Adjustments

- Brightness adjustment.
- Contrast adjustment.
- One-click reset of all editing controls.

### 🖼️ Interactive Editing Experience

- Side-by-side image comparison.
- Interactive before-and-after slider.
- Enhanced-only preview.
- PNG image export.
- Support for JPG, JPEG, and PNG uploads.
- Detection of up to five faces per image.

### ⚡ Performance & Reliability

- Vectorized image processing.
- Facial landmark reuse.
- Session-based image caching.
- Real-time processing duration display.
- Automatic AI model downloading.
- SHA-256 model integrity verification.
- Invalid image error handling.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13.5 | Core application development |
| Streamlit | Interactive web application and user interface |
| MediaPipe | AI-powered facial landmark detection |
| OpenCV | Computer vision and geometric image transformations |
| NumPy | Numerical computing and vectorized image processing |
| Pillow | Image loading, orientation correction, and export |
| Streamlit Image Comparison | Interactive before-and-after visualization |
| Hashlib | SHA-256 model verification and image cache identifiers |
| Urllib | Automatic AI model downloading |
| Tempfile | Temporary model download management |
| Git & GitHub | Version control and source code management |

## 🧠 AI & Computer Vision Techniques

- Pretrained facial landmark detection.
- Facial region segmentation using landmark-based masks.
- Delaunay triangulation.
- Piecewise affine transformations.
- Triangle inversion prevention.
- Inverse image remapping.
- Bilateral filtering.
- Image inpainting.
- Gaussian smoothing.
- LAB and HSV color space processing.
- Alpha blending.
- Connected component analysis.
- NumPy vectorization.
- Session-based caching.

## 🏗️ System Architecture

LumiFace AI uses a modular architecture that separates the user interface from the computer vision and image processing engine.

```mermaid
flowchart TD
    A[User Image Upload] --> B[Image Validation and Preprocessing]
    B --> C{Session Cache Hit?}
    C -->|Yes| J[Enhanced Image]
    C -->|No| D[MediaPipe Facial Landmark Detection]
    D --> E[Facial Retouching]
    E --> F[Foundation and Eye Enhancement]
    F --> G[Eye and Lip Reshaping]
    G --> H[Virtual Makeup]
    H --> I[Facial Reshaping and Image Adjustments]
    I --> K[Update Session Cache]
    K --> J
    J --> L[Interactive Image Preview]
    L --> M[PNG Image Export]
```

### Core Components

| Component | Responsibility |
|---|---|
| `app.py` | User interface, editing controls, processing pipeline, caching, and image export |
| `face_editor.py` | Facial landmark detection, computer vision algorithms, geometric transformations, and model management |
| `requirements.txt` | Version-pinned Python dependencies |
| `.streamlit/config.toml` | Application theme and visual configuration |
| `models/` | Automatically downloaded and verified AI model |
| `.gitignore` | Exclusion of private, temporary, and environment-specific files |

## ⚡ Performance Optimization

LumiFace AI incorporates several optimization techniques to reduce image processing latency and improve responsiveness.

### Optimization Strategies

- Replaced repeated connected component scans with vectorized NumPy operations.
- Reused facial landmarks across compatible editing operations.
- Refreshed facial landmarks when geometric transformations required updated coordinates.
- Implemented session-based caching using SHA-256 image identifiers and editing parameters.
- Avoided unnecessary image processing when cached results were available.

### Performance Benchmarks

Local testing using a 2.9 MB image with Soft Glam, Skin Smoothing at 70, and Blemish Removal at 50 produced the following results:

| Processing Stage | Execution Time |
|---|---:|
| Original implementation | 36.81 seconds |
| After vectorization | 6.54 seconds |
| After landmark reuse | 6.76 seconds (average of 3 runs) |
| Session cache miss | 7.29 seconds |
| Session cache hit | 0.14 seconds |

### Key Results

- **82.23% reduction** in processing time after vectorization.
- **5.63x processing speedup** compared with the original implementation.
- **98.08% reduction** in measured processing time when retrieving cached results.
- **52.07x speedup** for cached versus uncached processing in the cache test.

### Benchmark Limitations

These measurements were collected locally on macOS. Most measurements represent individual test runs rather than statistically controlled benchmarks.

Landmark reuse did not demonstrate an additional measurable speedup in these tests.

Processing times exclude preview rendering and PNG export encoding. Results may vary depending on image resolution, hardware, active editing effects, and deployment environment.

## 📦 Installation & Setup

### Prerequisites

- Python 3.13.5 (tested version)
- Git
- Internet connection for dependency installation and initial AI model download

### 1. Clone the Repository

```bash
git clone https://github.com/Evaabou20/LumiFace-AI.git
cd LumiFace-AI
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

### 3. Activate the Virtual Environment

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Launch the Application

```bash
python -m streamlit run app.py
```

The facial landmark model will be automatically downloaded and verified during the first launch if a valid local copy is unavailable.

## 📖 How to Use

1. Upload a JPG, JPEG, or PNG image.
2. Select facial retouching or reshaping tools.
3. Adjust enhancement intensity using the sliders.
4. Customize virtual makeup or select a makeup preset.
5. Compare the original and enhanced images.
6. Download the enhanced photo in PNG format.

## 🔧 Troubleshooting

If Python encounters an SSL certificate verification error on macOS, users of the official Python 3.13 installer can run:

```bash
open "/Applications/Python 3.13/Install Certificates.command"
```

Restart the application after certificate installation completes.

## 🤖 AI Model Management

LumiFace AI uses Google's pretrained MediaPipe Face Landmarker model for facial landmark detection.

### Model Information

- Model: MediaPipe Face Landmarker
- Format: `.task`
- Precision: Float16
- Size: Approximately 3.6 MB
- Maximum configured faces: 5

### Automatic Model Initialization

The application implements an automated model management system that:

1. Checks whether the model exists locally.
2. Verifies its SHA-256 checksum.
3. Downloads the model from Google's official storage if necessary.
4. Validates the downloaded file before initialization.
5. Removes temporary download files.

### Model Integrity

SHA-256 checksum of the tested model:

```text
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
```

### Model Source

[Official MediaPipe Face Landmarker Model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task)

The pretrained model is not distributed directly within this repository.

If the upstream model changes, checksum verification will reject the updated file until it has been reviewed.

All facial enhancement algorithms are implemented separately from the pretrained landmark detection model.

## 🔒 Privacy and Security

LumiFace AI is designed with privacy-conscious image processing.

- Uploaded photos are processed in application memory.
- The application does not intentionally save uploaded photos to disk.
- Image processing results are cached within the user's session.
- The AI model is verified using SHA-256 checksum validation.
- Private images, credentials, and virtual environments are excluded from the repository.

When deployed online, uploaded images are transmitted to the hosting server for processing.

## ⚠️ Current Limitations

- Facial landmark accuracy depends on image quality, lighting, and facial orientation.
- Extreme reshaping intensities may introduce visual distortions.
- Images exceeding 12 megapixels are automatically resized using Lanczos resampling while preserving their aspect ratio.
- Exported images may have a lower resolution than the original upload.
- Extremely large images may still be rejected for memory and security reasons.
- Virtual makeup results may vary across skin tones and lighting conditions.
- Facial detection supports up to five faces per image.
- Cross-platform compatibility requires further testing.
- The interactive comparison component may require a future dependency update.

LumiFace AI is an independent portfolio project and is not intended for medical or biometric identification purposes.

## 🧪 Testing and Validation

LumiFace AI was tested locally on macOS using Python 3.13.5.

| Test Case | Result |
|---|---|
| Valid image upload | Passed |
| Invalid image handling | Passed |
| Single-face detection | Passed |
| Multiple-face detection | Passed |
| Images without faces | Passed |
| Combined facial enhancements | Passed |
| Virtual makeup presets | Passed |
| Nose reshaping | Passed |
| Interactive before-and-after comparison | Passed |
| PNG image export | Passed |
| Session cache reuse | Passed |
| Automatic model download | Passed |
| Model checksum verification | Passed |
| Clean virtual environment installation | Passed |
| Automatic high-resolution image resizing | Passed |
| Streamlit Community Cloud deployment | Passed |
| Linux dependency compatibility | Passed |
| Cloud-based facial landmark detection | Passed |
| Cloud-based facial enhancement | Passed |
| Cloud-based interactive comparison | Passed |
| Cloud-based PNG export | Passed |

### Testing Methodology

- Manual functional testing
- Visual inspection of enhanced images
- Processing time measurements
- Cache performance evaluation
- Dependency compatibility testing
- Model integrity verification

These results reflect manual functional testing on macOS and Streamlit Community Cloud. Automated regression testing, broader image diversity testing, concurrent-user testing, and long-term reliability evaluation remain future improvements.

## 🚀 Future Development

LumiFace AI is designed as an extensible computer vision application with opportunities for further development.

- [ ] Real-time facial enhancement using webcam input
- [ ] Deep learning-based skin retouching
- [ ] Intelligent skin tone matching
- [ ] AI-powered hairstyle and hair color simulation
- [ ] Background removal and replacement
- [ ] Automatic facial enhancement recommendations
- [ ] GPU-accelerated image processing
- [ ] Mobile-friendly user interface
- [ ] Automated unit and regression testing
- [ ] Expanded cross-platform compatibility
- [x] Streamlit Community Cloud deployment
- [ ] Multi-user load testing and scalability optimization

## 👩🏻‍💻 Developer

**Eva Abou Harb**

AI & Robotics | Machine Learning | Computer Vision | Software Development

- GitHub: [Evaabou20](https://github.com/Evaabou20)

## 🙏 Acknowledgments

- Google MediaPipe
- OpenCV
- Streamlit
- NumPy
- Pillow
- Streamlit Image Comparison

---

**LumiFace AI — Where Artificial Intelligence Meets Beauty.**