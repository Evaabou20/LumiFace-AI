import cv2 # type: ignore
import numpy as np # type: ignore
import mediapipe as mp # type: ignore

from pathlib import Path
import hashlib
import urllib.request
import tempfile
from mediapipe.tasks import python # type: ignore
from mediapipe.tasks.python import vision # type: ignore
from threading import Lock

# Load the facial landmark model
MODEL_PATH = (
    Path(__file__).parent / "models" / "face_landmarker.task"
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/"
    "face_landmarker.task"
)

MODEL_SHA256 = (
    "64184e229b263107bc2b804c6625db1341"
    "ff2bb731874b0bcc2fe6544e0bc9ff"
)

def verify_model_checksum(model_path):
    """Verify the integrity of the facial landmark model."""
    if not model_path.is_file():
        return False

    sha256 = hashlib.sha256()

    with model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest() == MODEL_SHA256

def ensure_model_exists():
    """Download and verify the facial landmark model if needed."""
    if verify_model_checksum(MODEL_PATH):
        return

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=MODEL_PATH.parent,
            suffix=".task",
            delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)

            with urllib.request.urlopen(
                MODEL_URL, timeout=60
            ) as response:
                while chunk := response.read(8192):
                    temp_file.write(chunk)

        if not verify_model_checksum(temp_path):
            raise RuntimeError("Model checksum verification failed.")

        temp_path.replace(MODEL_PATH)

    except Exception as error:
        raise RuntimeError(
            "Unable to download or verify the facial landmark model."
        ) from error

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

# Ensure the verified AI model is available
ensure_model_exists()

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=5,
    min_face_detection_confidence=0.6,
    min_face_presence_confidence=0.6
)

landmarker = vision.FaceLandmarker.create_from_options(options)

landmarker_lock = Lock()

def detect_faces(image, cached_landmarks=None):
    if cached_landmarks is not None:
        return cached_landmarks

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(image)
    )

    with landmarker_lock:
        result = landmarker.detect(mp_image)

    return result.face_landmarks

def create_skin_mask(image, landmarks):
    """Create a facial mask while protecting facial features."""

    height, width = image.shape[:2]

    mask = np.zeros((height, width), dtype=np.uint8)

    points = np.array([
        (int(p.x * width), int(p.y * height))
        for p in landmarks
    ], dtype=np.int32)

    # Facial contour
    face_outline = [
        10, 338, 297, 332, 284, 251, 389, 356,
        454, 323, 361, 288, 397, 365, 379, 378,
        400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21,
        54, 103, 67, 109
    ]

    cv2.fillPoly(mask, [points[face_outline]], 255)

    # Protect eyes, eyebrows and lips
    protected_regions = [
        [33, 160, 158, 133, 153, 144],
        [362, 385, 387, 263, 373, 380],
        [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
        [336, 296, 334, 293, 300, 276, 283, 282, 295, 285],
        [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91]
    ]

    protected = np.zeros_like(mask)

    for region in protected_regions:
        hull = cv2.convexHull(points[region])
        cv2.fillConvexPoly(protected, hull, 255)

    kernel = np.ones((9, 9), np.uint8)
    protected = cv2.dilate(protected, kernel)

    mask = cv2.subtract(mask, protected)

    # Soften mask edges
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    mask[protected > 0] = 0

    return mask


def smooth_skin(image, intensity=50, cached_landmarks=None):
    """Apply targeted skin smoothing."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image, cached_landmarks)

    if not faces:
        return image.copy()

    combined_mask = np.zeros(
        image.shape[:2], dtype=np.uint8
    )

    for landmarks in faces:
        mask = create_skin_mask(image, landmarks)
        combined_mask = np.maximum(combined_mask, mask)

    smoothed = cv2.bilateralFilter(
        image,
        d=15,
        sigmaColor=100,
        sigmaSpace=100
    )

    strength = intensity / 100.0

    alpha = (
        combined_mask.astype(np.float32) / 255.0
    ) * strength

    alpha = alpha[:, :, np.newaxis]

    result = image * (1 - alpha) + smoothed * alpha

    return np.clip(result, 0, 255).astype(np.uint8)


def adjust_brightness(image, brightness=0):
    """Adjust image brightness."""

    result = image.astype(np.float32) + brightness

    return np.clip(result, 0, 255).astype(np.uint8)


def adjust_contrast(image, contrast=1.0):
    """Adjust image contrast."""

    result = (
        image.astype(np.float32) - 127.5
    ) * contrast + 127.5

    return np.clip(result, 0, 255).astype(np.uint8)

def remove_blemishes(image, intensity=50, debug=False, cached_landmarks=None):
    """Detect and retouch localized facial blemishes."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image, cached_landmarks)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = intensity / 100.0

    final_mask = np.zeros((height, width), dtype=np.uint8)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, redness, _ = cv2.split(lab)

    for landmarks in faces:

        points = np.array([
            (int(p.x * width), int(p.y * height))
            for p in landmarks
        ], dtype=np.int32)

        face_width = max(1, np.ptp(points[:, 0]))

        # Scale parameters according to face size
        blur_size = max(15, int(face_width * 0.09))
        blur_size |= 1

        skin_mask = create_skin_mask(image, landmarks)

        # Improve protection around facial boundaries
        safe_mask = np.where(
            skin_mask > 240, 255, 0
        ).astype(np.uint8)

        margin = max(3, int(face_width * 0.025))
        margin |= 1

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (margin, margin)
        )

        safe_mask = cv2.erode(safe_mask, kernel)

        # Protect nose and nostril edges
        nose_points = [
            98, 97, 2, 326, 327, 294, 278,
            4, 48, 64
        ]

        nose_mask = np.zeros_like(safe_mask)

        cv2.fillConvexPoly(
            nose_mask,
            cv2.convexHull(points[nose_points]),
            255
        )

        nose_mask = cv2.dilate(nose_mask, kernel)
        safe_mask[nose_mask > 0] = 0

        # Detect localized redness and dark spots
        red_diff = cv2.subtract(
            redness,
            cv2.GaussianBlur(
                redness, (blur_size, blur_size), 0
            )
        )

        dark_diff = cv2.subtract(
            cv2.GaussianBlur(
                lightness, (blur_size, blur_size), 0
            ),
            lightness
        )

        red_threshold = int(9 - strength * 6)
        dark_threshold = int(20 - strength * 9)

        candidates = np.where(
            (red_diff > red_threshold) |
            (dark_diff > dark_threshold),
            255, 0
        ).astype(np.uint8)

        candidates[safe_mask == 0] = 0

        # Filter detected regions by size and shape
        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                candidates, connectivity=8
            )
        )

        min_area = max(3, int(face_width ** 2 * 0.00002))
        max_area = max(min_area + 1,
                       int(face_width ** 2 * 0.003))

        # Filter components using vectorized operations
        widths = stats[:, cv2.CC_STAT_WIDTH]
        heights = stats[:, cv2.CC_STAT_HEIGHT]
        areas = stats[:, cv2.CC_STAT_AREA]

        aspect_ratios = (
            np.maximum(widths, heights)
            / np.maximum(1, np.minimum(widths, heights))
        )

        compactness = areas / np.maximum(
            1, widths.astype(np.int64) * heights
        )

        valid = (
            (areas >= min_area)
            & (areas <= max_area)
            & (aspect_ratios < 3.0)
            & (compactness > 0.25)
        )

        # Exclude background
        valid[0] = False

        filtered = valid[labels].astype(np.uint8) * 255

        # Expand accepted spots
        radius = max(1, int(face_width * 0.008))

        spot_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (radius * 2 + 1, radius * 2 + 1)
        )

        filtered = cv2.dilate(filtered, spot_kernel)
        filtered[safe_mask == 0] = 0

        final_mask = np.maximum(final_mask, filtered)

    # Debug visualization
    if debug:
        preview = image.copy()
        preview[final_mask > 0] = [255, 0, 0]

        return cv2.addWeighted(
            image, 0.5, preview, 0.5, 0
        )

        # Return original image if no spots are detected
    if not np.any(final_mask):
        return image.copy()

    # Localized inpainting
    repaired = cv2.inpaint(
        image,
        final_mask,
        7,
        cv2.INPAINT_TELEA
    )

    # Convert to LAB color space
    repaired_lab = cv2.cvtColor(
        repaired, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    # Estimate surrounding skin tone
    local_tone = cv2.GaussianBlur(
        repaired_lab, (31, 31), 0
    )

    # Correct localized redness and uneven tone
    corrected_lab = repaired_lab.copy()

    corrected_lab[:, :, 1] = (
        repaired_lab[:, :, 1] * 0.3
        + local_tone[:, :, 1] * 0.7
    )

    corrected_lab[:, :, 0] = (
        repaired_lab[:, :, 0] * 0.6
        + local_tone[:, :, 0] * 0.4
    )

    corrected = cv2.cvtColor(
        np.clip(corrected_lab, 0, 255).astype(np.uint8),
        cv2.COLOR_LAB2RGB
    )

    # Create soft blending mask
    alpha = cv2.GaussianBlur(
        final_mask, (7, 7), 0
    ).astype(np.float32) / 255.0

    alpha[final_mask == 0] = 0
    alpha *= strength
    alpha = alpha[:, :, np.newaxis]

    # Blend corrections with original image
    result = image * (1 - alpha) + corrected * alpha

    return np.clip(result, 0, 255).astype(np.uint8)

def whiten_teeth(image, intensity=50, cached_landmarks=None):
    """Whiten visible teeth while protecting the lips."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image, cached_landmarks)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = intensity / 100.0

    teeth_mask = np.zeros((height, width), dtype=np.uint8)

    # Inner mouth landmarks
    inner_lips = [
        78, 191, 80, 81, 82, 13, 312, 311,
        310, 415, 308, 324, 318, 402, 317,
        14, 87, 178, 88, 95
    ]

    for landmarks in faces:

        points = np.array([
            (int(p.x * width), int(p.y * height))
            for p in landmarks
        ], dtype=np.int32)

        # Check whether the mouth is open
        mouth_opening = np.linalg.norm(
            points[13] - points[14]
        )

        mouth_width = np.linalg.norm(
            points[78] - points[308]
        )

        if mouth_opening < mouth_width * 0.05:
            continue

        cv2.fillPoly(
            teeth_mask,
            [points[inner_lips]],
            255
        )

    # Identify bright, low-saturation pixels
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    saturation = hsv[:, :, 1]
    brightness = hsv[:, :, 2]

    color_mask = np.where(
        (saturation < 145) & (brightness > 95),
        255, 0
    ).astype(np.uint8)

    teeth_mask = cv2.bitwise_and(
        teeth_mask, color_mask
    )

    if not np.any(teeth_mask):
        return image.copy()

    # Reduce yellow tones and increase brightness
    lab = cv2.cvtColor(
        image, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    corrected = lab.copy()

    corrected[:, :, 2] -= (
        np.maximum(lab[:, :, 2] - 128, 0) * 1.0
    )

    corrected[:, :, 0] += 35

    whitened = cv2.cvtColor(
        np.clip(corrected, 0, 255).astype(np.uint8),
        cv2.COLOR_LAB2RGB
    )

    # Soft blending
    alpha = cv2.GaussianBlur(
        teeth_mask, (5, 5), 0
    ).astype(np.float32) / 255.0

    alpha[teeth_mask == 0] = 0
    alpha *= strength
    alpha = alpha[:, :, np.newaxis]

    result = image * (1 - alpha) + whitened * alpha

    return np.clip(result, 0, 255).astype(np.uint8)

def enhance_eyes(image, intensity=50, cached_landmarks=None):
    """Enhance eyes using selective iris and sclera processing."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image, cached_landmarks)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = intensity / 100.0

    eye_mask = np.zeros((height, width), dtype=np.uint8)
    iris_mask = np.zeros((height, width), dtype=np.uint8)
    pupil_mask = np.zeros((height, width), dtype=np.uint8)

    left_eye = [
        33, 7, 163, 144, 145, 153, 154, 155,
        133, 173, 157, 158, 159, 160, 161, 246
    ]

    right_eye = [
        362, 382, 381, 380, 374, 373, 390, 249,
        263, 466, 388, 387, 386, 385, 384, 398
    ]

    left_iris = [469, 470, 471, 472]
    right_iris = [474, 475, 476, 477]

    for landmarks in faces:

        points = np.array([
            (int(p.x * width), int(p.y * height))
            for p in landmarks
        ], dtype=np.int32)

        # Detect visible eye regions
        for eye in [left_eye, right_eye]:
            cv2.fillPoly(eye_mask, [points[eye]], 255)

        # Detect iris and approximate pupil regions
        if len(points) >= 478:

            for iris in [left_iris, right_iris]:

                center, radius = cv2.minEnclosingCircle(
                    points[iris]
                )

                center = tuple(map(int, center))
                radius = max(1, int(radius))

                cv2.circle(
                    iris_mask, center, radius, 255, -1
                )

                cv2.circle(
                    pupil_mask,
                    center,
                    max(1, int(radius * 0.4)),
                    255,
                    -1
                )

    # Protect eyelids and surrounding skin
    iris_mask = cv2.bitwise_and(iris_mask, eye_mask)

    iris_mask = cv2.bitwise_and(
        iris_mask,
        cv2.bitwise_not(pupil_mask)
    )

    # Identify the whites of the eyes
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    white_mask = np.where(
        (hsv[:, :, 1] < 100) &
        (hsv[:, :, 2] > 100),
        255, 0
    ).astype(np.uint8)

    sclera_mask = cv2.bitwise_and(
        eye_mask, white_mask
    )

    sclera_mask = cv2.bitwise_and(
        sclera_mask,
        cv2.bitwise_not(
            cv2.bitwise_or(iris_mask, pupil_mask)
        )
    )

    # Adaptive sharpening
    blurred = cv2.GaussianBlur(image, (0, 0), 1.2)

    sharpened = cv2.addWeighted(
        image, 1.8, blurred, -0.8, 0
    )

    lab = cv2.cvtColor(
        sharpened, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    iris_alpha = iris_mask.astype(np.float32) / 255.0
    sclera_alpha = sclera_mask.astype(np.float32) / 255.0

    # Enhance natural iris color
    lab[:, :, 0] += 22 * iris_alpha

    lab[:, :, 1] += (
        (lab[:, :, 1] - 128) * 0.25 * iris_alpha
    )

    lab[:, :, 2] += (
        (lab[:, :, 2] - 128) * 0.25 * iris_alpha
    )

    # Brighten the whites of the eyes
    lab[:, :, 0] += 20 * sclera_alpha

    lab[:, :, 2] -= (
        np.maximum(lab[:, :, 2] - 128, 0)
        * 0.6 * sclera_alpha
    )

    enhanced = cv2.cvtColor(
        np.clip(lab, 0, 255).astype(np.uint8),
        cv2.COLOR_LAB2RGB
    )

    # Blend enhanced regions naturally
    combined_mask = cv2.bitwise_or(
        iris_mask, sclera_mask
    )

    alpha = cv2.GaussianBlur(
        combined_mask, (5, 5), 0
    ).astype(np.float32) / 255.0

    alpha[eye_mask == 0] = 0
    alpha[pupil_mask > 0] = 0

    alpha *= strength
    alpha = alpha[:, :, np.newaxis]

    result = image * (1 - alpha) + enhanced * alpha

    return np.clip(result, 0, 255).astype(np.uint8)

def slim_face(image, intensity=50):
    """Apply localized face slimming using facial landmarks."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = intensity / 100.0

    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    original_x = map_x.copy()
    original_y = map_y.copy()

    for landmarks in faces:

        points = np.array([
            (p.x * width, p.y * height)
            for p in landmarks
        ], dtype=np.float32)

        # Facial reference points
        left_cheek = points[234]
        right_cheek = points[454]
        face_center = points[1]

        face_width = np.linalg.norm(
            right_cheek - left_cheek
        )

        if face_width < 1:
            continue

        radius = face_width * 0.25

        # Target cheek and jawline regions
        reshape_points = [
            234, 93, 132, 58, 172,
            454, 323, 361, 288, 397
        ]

        for index in reshape_points:

            point = points[index]

            direction = face_center - point
            distance = np.linalg.norm(direction)

            if distance < 1:
                continue

            direction /= distance

            movement = (
                direction * face_width * 0.025 * strength
            )

            dx = original_x - point[0]
            dy = original_y - point[1]

            distance_map = np.sqrt(dx**2 + dy**2)

            weight = np.clip(
                1 - distance_map / radius,
                0, 1
            ) ** 2

            map_x -= movement[0] * weight
            map_y -= movement[1] * weight

    result = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )

    return result

def reshape_jawline(image, intensity=50):
    """Reshape the jawline using localized geometric warping."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = intensity / 100.0

    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    original_x = map_x.copy()
    original_y = map_y.copy()

    for landmarks in faces:

        points = np.array([
            (p.x * width, p.y * height)
            for p in landmarks
        ], dtype=np.float32)

        left_cheek = points[234]
        right_cheek = points[454]
        chin = points[152]

        face_width = np.linalg.norm(
            right_cheek - left_cheek
        )

        if face_width < 1:
            continue

        radius = face_width * 0.20

        # Target lower facial contours
        jawline_points = [
            58, 172, 136, 150, 149, 176, 148,
            288, 397, 365, 379, 378, 400, 377
        ]

        # Horizontal facial axis
        axis = (right_cheek - left_cheek) / face_width

        for index in jawline_points:

            point = points[index]

            offset = np.dot(chin - point, axis)

            movement = (
                axis * offset * 0.18 * strength
            )

            dx = original_x - point[0]
            dy = original_y - point[1]

            distance_map = np.sqrt(dx**2 + dy**2)

            weight = np.clip(
                1 - distance_map / radius,
                0, 1
            ) ** 2

            # Protect the chin
            chin_distance = np.sqrt(
                (original_x - chin[0])**2 +
                (original_y - chin[1])**2
            )

            chin_protection = np.clip(
                chin_distance / (face_width * 0.12),
                0, 1
            )

            weight *= chin_protection

            map_x -= movement[0] * weight
            map_y -= movement[1] * weight

    result = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )

    return result

def reshape_nose(image, intensity=50):
    """Reshape the nose using facial mesh deformation."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = np.clip(intensity / 100.0, 0, 1)

    result = image.copy()

    for landmarks in faces:

        source_points = np.array([
            (p.x * width, p.y * height)
            for p in landmarks
        ], dtype=np.float32)

        target_points = source_points.copy()

        left = source_points[98]
        right = source_points[327]

        nose_width = np.linalg.norm(right - left)

        if nose_width < 1:
            continue

        center = (left + right) / 2
        axis = (right - left) / nose_width

        # Calculate smooth landmark displacement
        vertical_axis = np.array(
            [-axis[1], axis[0]],
            dtype=np.float32
        )

        radius_x = nose_width * 1.35
        radius_y = nose_width * 0.90

        for index, point in enumerate(source_points):

            delta = point - center

            local_x = np.dot(delta, axis)
            local_y = np.dot(delta, vertical_axis)

            distance = np.sqrt(
                (local_x / radius_x) ** 2
                + (local_y / radius_y) ** 2
            )

            if distance >= 1.0:
                continue

            weight = (1.0 - distance ** 2) ** 2

            movement = local_x * 0.45 * strength * weight

            target_points[index] = point - axis * movement

        # Generate facial mesh
        triangles = get_delaunay_triangles(
            source_points,
            width,
            height
        )

        # Prevent triangle inversion
        target_points = prevent_triangle_inversion(
            source_points,
            target_points,
            triangles
        )

        # Measure actual displacement
        actual = np.linalg.norm(
            target_points - source_points,
            axis=1
        )

        # Transform all affected triangles
        for triangle in triangles:

            indices = list(triangle)

            if not np.any(actual[indices] > 0):
                continue

            warp_triangle(
                image,
                result,
                source_points[indices],
                target_points[indices]
            )

    # Identify the deformed region
    difference = cv2.absdiff(image, result)

    mask = np.any(difference > 0, axis=2)
    mask = mask.astype(np.uint8) * 255

    # Expand the blending region
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # Blend with the original image
    result = blend_deformed_region(
        image,
        result,
        mask
    )

    return result

def visualize_nose_landmarks(image):
    """Visualize nose landmarks for debugging."""

    result = image.copy()
    faces = detect_faces(image)

    height, width = image.shape[:2]

    nose_indices = [
        1, 2, 4, 5, 6, 19, 94,
        98, 97, 64, 129,
        327, 326, 294, 358,
        168, 195, 197, 45, 275,
        220, 440, 115, 344
    ]

    for landmarks in faces:

        for index in nose_indices:

            point = landmarks[index]

            x = int(point.x * width)
            y = int(point.y * height)

            # Draw landmark
            cv2.circle(
                result,
                (x, y),
                3,
                (255, 0, 0),
                -1
            )

            # Display landmark number
            cv2.putText(
                result,
                str(index),
                (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

    return result

def warp_triangle(source, destination, src_triangle, dst_triangle):
    """Warp a triangle using localized affine transformation."""

    src_triangle = np.float32(src_triangle)
    dst_triangle = np.float32(dst_triangle)

    # Calculate bounding rectangles
    sx, sy, sw, sh = cv2.boundingRect(src_triangle)
    dx, dy, dw, dh = cv2.boundingRect(dst_triangle)

    height, width = source.shape[:2]

    if min(sw, sh, dw, dh) <= 0:
        return

    if (
        min(sx, sy, dx, dy) < 0
        or sx + sw > width
        or sy + sh > height
        or dx + dw > width
        or dy + dh > height
    ):
        return

    # Convert to local coordinates
    src_local = src_triangle - np.float32([sx, sy])
    dst_local = dst_triangle - np.float32([dx, dy])

    source_crop = source[sy:sy + sh, sx:sx + sw]

    matrix = cv2.getAffineTransform(
        src_local,
        dst_local
    )

    warped = cv2.warpAffine(
        source_crop,
        matrix,
        (dw, dh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )

    mask = np.zeros((dh, dw), dtype=np.uint8)

    cv2.fillConvexPoly(
        mask,
        np.int32(np.round(dst_local)),
        255
    )

    region = destination[dy:dy + dh, dx:dx + dw]

    region[mask > 0] = warped[mask > 0]

def get_delaunay_triangles(points, width, height):
    """Generate Delaunay triangles from facial landmarks."""

    subdiv = cv2.Subdiv2D((0, 0, width, height))

    valid_points = np.array(points, dtype=np.float32)

    for x, y in valid_points:
        if 0 <= x < width and 0 <= y < height:
            subdiv.insert((float(x), float(y)))

    triangle_list = subdiv.getTriangleList()

    triangles = []

    for triangle in triangle_list:

        vertices = triangle.reshape(3, 2)
        indices = []

        for vertex in vertices:

            distances = np.linalg.norm(
                valid_points - vertex,
                axis=1
            )

            index = int(np.argmin(distances))

            if distances[index] < 1.0:
                indices.append(index)

        if len(indices) == 3 and len(set(indices)) == 3:
            triangles.append(tuple(indices))

    return triangles

def compare_nose_regions(original, edited):
    """Compare original and edited nose regions."""

    faces = detect_faces(original)

    if not faces:
        return None, None, 0.0

    height, width = original.shape[:2]

    landmarks = faces[0]

    indices = [
        98, 327, 168, 1, 2,
        64, 294, 129, 358, 19
    ]

    points = np.array([
        (landmarks[i].x * width,
         landmarks[i].y * height)
        for i in indices
    ])

    padding = int(np.ptp(points[:, 0]) * 0.35)

    x1 = max(0, int(points[:, 0].min()) - padding)
    x2 = min(width, int(points[:, 0].max()) + padding)

    y1 = max(0, int(points[:, 1].min()) - padding)
    y2 = min(height, int(points[:, 1].max()) + padding)

    original_crop = original[y1:y2, x1:x2]
    edited_crop = edited[y1:y2, x1:x2]

    difference = cv2.absdiff(original_crop, edited_crop)

    changed_pixels = np.any(difference > 5, axis=2)

    percentage = float(np.mean(changed_pixels) * 100)

    return original_crop, edited_crop, percentage

def prevent_triangle_inversion(source_points, target_points, triangles):
    """Reduce deformation until all triangles remain valid."""

    displacement = target_points - source_points
    scale = 1.0

    for _ in range(20):

        candidate = source_points + displacement * scale
        valid = True

        for triangle in triangles:

            indices = list(triangle)

            src = source_points[indices]
            dst = candidate[indices]

            src_area = cv2.contourArea(src, oriented=True)
            dst_area = cv2.contourArea(dst, oriented=True)

            if abs(src_area) < 0.001:
                continue

            if (
                src_area * dst_area <= 0
                or abs(dst_area) < abs(src_area) * 0.20
            ):
                valid = False
                break

        if valid:
            return candidate

        scale *= 0.8

    return source_points.copy()

def blend_deformed_region(original, deformed, mask):
    """Smoothly blend a deformed region into the original image."""

    alpha = cv2.GaussianBlur(mask, (15, 15), 0)

    alpha = alpha.astype(np.float32) / 255.0
    alpha = alpha[:, :, np.newaxis]

    blended = (
        deformed.astype(np.float32) * alpha
        + original.astype(np.float32) * (1 - alpha)
    )

    return np.clip(blended, 0, 255).astype(np.uint8)

def enlarge_eyes(image, intensity=50):
    """Enlarge eyes using localized geometric warping."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = np.clip(intensity / 100.0, 0, 1)

    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    original_x = map_x.copy()
    original_y = map_y.copy()

    eye_regions = [
        [33, 133, 159, 145],
        [362, 263, 386, 374]
    ]

    for landmarks in faces:

        points = np.array([
            (p.x * width, p.y * height)
            for p in landmarks
        ], dtype=np.float32)

        for eye in eye_regions:

            eye_points = points[eye]
            center = np.mean(eye_points, axis=0)

            eye_width = np.linalg.norm(
                eye_points[0] - eye_points[1]
            )

            if eye_width < 1:
                continue

            radius = eye_width * 0.85

            dx = original_x - center[0]
            dy = original_y - center[1]

            distance = np.sqrt(dx**2 + dy**2)

            weight = np.clip(
                1 - (distance / radius)**2,
                0, 1
            ) ** 2

            scale = 0.15 * strength * weight

            map_x -= dx * scale
            map_y -= dy * scale

    result = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )

    return result

def enhance_lips(image, intensity=50):
    """Enhance lip volume using localized geometric warping."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = np.clip(intensity / 100.0, 0, 1)

    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    original_x = map_x.copy()
    original_y = map_y.copy()

    for landmarks in faces:

        points = np.array([
            (p.x * width, p.y * height)
            for p in landmarks
        ], dtype=np.float32)

        left = points[61]
        right = points[291]
        upper = points[0]
        lower = points[17]

        lip_width = np.linalg.norm(right - left)
        lip_height = np.linalg.norm(lower - upper)

        if lip_width < 1 or lip_height < 1:
            continue

        center = (upper + lower) / 2

        axis = (right - left) / lip_width

        vertical_axis = np.array(
            [-axis[1], axis[0]],
            dtype=np.float32
        )

        radius_x = lip_width * 0.65
        radius_y = lip_height * 1.5

        dx = original_x - center[0]
        dy = original_y - center[1]

        local_x = dx * axis[0] + dy * axis[1]

        local_y = (
            dx * vertical_axis[0]
            + dy * vertical_axis[1]
        )

        distance = np.sqrt(
            (local_x / radius_x)**2
            + (local_y / radius_y)**2
        )

        weight = np.clip(
            1 - distance**2, 0, 1
        ) ** 2

        movement = local_y * 0.20 * strength * weight

        map_x -= movement * vertical_axis[0]
        map_y -= movement * vertical_axis[1]

    result = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )

    return result

def apply_lipstick(image, color=(165, 45, 75), intensity=50, cached_landmarks=None):
    """Apply virtual lipstick while preserving lip texture."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image, cached_landmarks)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = np.clip(intensity / 100.0, 0, 1)

    lip_mask = np.zeros((height, width), dtype=np.uint8)

    outer_lips = [
        61, 185, 40, 39, 37, 0, 267, 269,
        270, 409, 291, 375, 321, 405, 314,
        17, 84, 181, 91, 146
    ]

    inner_lips = [
        78, 191, 80, 81, 82, 13, 312, 311,
        310, 415, 308, 324, 318, 402, 317,
        14, 87, 178, 88, 95
    ]

    protected = np.zeros_like(lip_mask)

    for landmarks in faces:

        points = np.array([
            (int(p.x * width), int(p.y * height))
            for p in landmarks
        ], dtype=np.int32)

        cv2.fillPoly(
            lip_mask,
            [points[outer_lips]],
            255
        )

        cv2.fillPoly(
            protected,
            [points[inner_lips]],
            255
        )

    lip_mask[protected > 0] = 0

    # Soften lipstick boundaries
    alpha = cv2.GaussianBlur(
        lip_mask, (7, 7), 0
    ).astype(np.float32) / 255.0

    alpha[protected > 0] = 0
    alpha[lip_mask == 0] = 0
    alpha *= strength * 0.85

    # Convert image to LAB color space
    lab = cv2.cvtColor(
        image, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    lipstick_rgb = np.array(
        [[color]], dtype=np.uint8
    )

    lipstick_lab = cv2.cvtColor(
        lipstick_rgb, cv2.COLOR_RGB2LAB
    )[0, 0].astype(np.float32)

    result = lab.copy()

    # Blend lipstick color while preserving texture
    result[:, :, 1] = (
        lab[:, :, 1] * (1 - alpha)
        + lipstick_lab[1] * alpha
    )

    result[:, :, 2] = (
        lab[:, :, 2] * (1 - alpha)
        + lipstick_lab[2] * alpha
    )

    result[:, :, 0] += (
        lipstick_lab[0] - lab[:, :, 0]
    ) * alpha * 0.25

    colored = cv2.cvtColor(
        np.clip(result, 0, 255).astype(np.uint8),
        cv2.COLOR_LAB2RGB
    )

    colored[lip_mask == 0] = image[lip_mask == 0]

    return colored

def apply_blush(image, color=(220, 100, 120), intensity=50, cached_landmarks=None):
    """Apply virtual blush using soft cheek gradients."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image, cached_landmarks)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = np.clip(intensity / 100.0, 0, 1)

    blush_mask = np.zeros((height, width), dtype=np.float32)

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    for landmarks in faces:

        points = np.array([
            (p.x * width, p.y * height)
            for p in landmarks
        ], dtype=np.float32)

        face_width = np.linalg.norm(
            points[454] - points[234]
        )

        if face_width < 1:
            continue

        axis = (points[454] - points[234]) / face_width

        vertical_axis = np.array(
            [-axis[1], axis[0]],
            dtype=np.float32
        )

        cheek_regions = [
            [50, 101, 205, 187],
            [280, 330, 425, 411]
        ]

        face_mask = np.zeros_like(blush_mask)

        for cheek in cheek_regions:

            center = np.mean(points[cheek], axis=0)

            radius_x = face_width * 0.18
            radius_y = face_width * 0.11

            dx = grid_x - center[0]
            dy = grid_y - center[1]

            local_x = dx * axis[0] + dy * axis[1]

            local_y = (
                dx * vertical_axis[0]
                + dy * vertical_axis[1]
            )

            distance = (
                (local_x / radius_x)**2
                + (local_y / radius_y)**2
            )

            gradient = np.clip(
                1 - distance, 0, 1
            ) ** 2

            face_mask = np.maximum(
                face_mask, gradient
            )

        skin_mask = create_skin_mask(
            image, landmarks
        ).astype(np.float32) / 255.0

        face_mask *= skin_mask

        blush_mask = np.maximum(
            blush_mask, face_mask
        )

    alpha = blush_mask * strength * 0.40

    lab = cv2.cvtColor(
        image, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    blush_rgb = np.array(
        [[color]], dtype=np.uint8
    )

    blush_lab = cv2.cvtColor(
        blush_rgb, cv2.COLOR_RGB2LAB
    )[0, 0].astype(np.float32)

    result = lab.copy()

    # Blend blush color while preserving skin texture
    result[:, :, 1] = (
        lab[:, :, 1] * (1 - alpha)
        + blush_lab[1] * alpha
    )

    result[:, :, 2] = (
        lab[:, :, 2] * (1 - alpha)
        + blush_lab[2] * alpha
    )

    colored = cv2.cvtColor(
        np.clip(result, 0, 255).astype(np.uint8),
        cv2.COLOR_LAB2RGB
    )

    colored[alpha == 0] = image[alpha == 0]

    return colored

def apply_eyeshadow(image, color=(145, 95, 110), intensity=50, cached_landmarks=None):
    """Apply virtual eyeshadow using facial landmarks."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image, cached_landmarks)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = np.clip(intensity / 100.0, 0, 1)

    shadow_mask = np.zeros((height, width), dtype=np.float32)

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    eye_regions = [
        {
            "upper": [33, 246, 161, 160, 159, 158, 157, 173, 133],
            "lower": [133, 155, 154, 153, 145, 144, 163, 7, 33],
            "brow": [70, 63, 105, 66, 107]
        },
        {
            "upper": [362, 398, 384, 385, 386, 387, 388, 466, 263],
            "lower": [263, 249, 390, 373, 374, 380, 381, 382, 362],
            "brow": [336, 296, 334, 293, 300]
        }
    ]

    protected = np.zeros((height, width), dtype=np.uint8)

    for landmarks in faces:

        points = np.array([
            (p.x * width, p.y * height)
            for p in landmarks
        ], dtype=np.float32)

        for region in eye_regions:

            upper = points[region["upper"]]
            brow = points[region["brow"]]

            eye_center = np.mean(upper, axis=0)
            brow_center = np.mean(brow, axis=0)

            eye_width = np.linalg.norm(
                upper[-1] - upper[0]
            )

            brow_distance = np.linalg.norm(
                brow_center - eye_center
            )

            if eye_width < 1 or brow_distance < 1:
                continue

            axis = (upper[-1] - upper[0]) / eye_width

            vertical_axis = np.array(
                [-axis[1], axis[0]],
                dtype=np.float32
            )

            center = (
                eye_center
                + (brow_center - eye_center) * 0.30
            )

            radius_x = eye_width * 0.65
            radius_y = brow_distance * 0.48

            dx = grid_x - center[0]
            dy = grid_y - center[1]

            local_x = dx * axis[0] + dy * axis[1]

            local_y = (
                dx * vertical_axis[0]
                + dy * vertical_axis[1]
            )

            distance = (
                (local_x / radius_x)**2
                + (local_y / radius_y)**2
            )

            gradient = np.clip(
                1 - distance, 0, 1
            ) ** 2

            shadow_mask = np.maximum(
                shadow_mask, gradient
            )

            eye_polygon = points[
                region["upper"] + region["lower"]
            ].astype(np.int32)

            cv2.fillPoly(
                protected, [eye_polygon], 255
            )

            brow_points = brow.astype(np.int32)

            cv2.polylines(
                protected,
                [brow_points],
                False,
                255,
                thickness=max(2, int(eye_width * 0.08))
            )

    shadow_mask[protected > 0] = 0

    alpha = shadow_mask * strength * 0.85

    lab = cv2.cvtColor(
        image, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    shadow_rgb = np.array(
        [[color]], dtype=np.uint8
    )

    shadow_lab = cv2.cvtColor(
        shadow_rgb, cv2.COLOR_RGB2LAB
    )[0, 0].astype(np.float32)

    result = lab.copy()

    result[:, :, 1] = (
        lab[:, :, 1] * (1 - alpha)
        + shadow_lab[1] * alpha
    )

    result[:, :, 2] = (
        lab[:, :, 2] * (1 - alpha)
        + shadow_lab[2] * alpha
    )

    result[:, :, 0] += (
        shadow_lab[0] - lab[:, :, 0]
    ) * alpha * 0.70

    colored = cv2.cvtColor(
        np.clip(result, 0, 255).astype(np.uint8),
        cv2.COLOR_LAB2RGB
    )

    colored[alpha == 0] = image[alpha == 0]

    return colored

def apply_foundation(image, color=(210, 170, 140), intensity=50, cached_landmarks=None):
    """Apply virtual foundation while preserving skin texture."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image, cached_landmarks)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = np.clip(intensity / 100.0, 0, 1)

    foundation_mask = np.zeros(
        (height, width), dtype=np.float32
    )

    for landmarks in faces:

        skin_mask = create_skin_mask(
            image, landmarks
        ).astype(np.float32) / 255.0

        foundation_mask = np.maximum(
            foundation_mask, skin_mask
        )

    alpha = foundation_mask * strength * 0.45

    lab = cv2.cvtColor(
        image, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    foundation_rgb = np.array(
        [[color]], dtype=np.uint8
    )

    foundation_lab = cv2.cvtColor(
        foundation_rgb, cv2.COLOR_RGB2LAB
    )[0, 0].astype(np.float32)

    result = lab.copy()

    # Even out skin color
    result[:, :, 1] = (
        lab[:, :, 1] * (1 - alpha)
        + foundation_lab[1] * alpha
    )

    result[:, :, 2] = (
        lab[:, :, 2] * (1 - alpha)
        + foundation_lab[2] * alpha
    )

    # Preserve natural lighting and facial details
    result[:, :, 0] += (
        foundation_lab[0] - lab[:, :, 0]
    ) * alpha * 0.15

    colored = cv2.cvtColor(
        np.clip(result, 0, 255).astype(np.uint8),
        cv2.COLOR_LAB2RGB
    )

    colored[alpha == 0] = image[alpha == 0]

    return colored

def apply_highlighter(image, color=(245, 220, 195), intensity=50, cached_landmarks=None):
    """Apply a soft luminous glow to facial high points."""

    if intensity == 0:
        return image.copy()

    faces = detect_faces(image, cached_landmarks)

    if not faces:
        return image.copy()

    height, width = image.shape[:2]
    strength = np.clip(intensity / 100.0, 0, 1)

    highlight_mask = np.zeros(
        (height, width), dtype=np.float32
    )

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    highlight_regions = [
        ([50, 101], 0.13, 0.045, 0.85),
        ([280, 330], 0.13, 0.045, 0.85),
        ([168, 6, 197], 0.025, 0.085, 0.80),
        ([1, 4], 0.035, 0.035, 0.90),
        ([37, 267], 0.045, 0.020, 0.55),
        ([105, 66], 0.065, 0.025, 0.50),
        ([334, 296], 0.065, 0.025, 0.50),
        ([10, 151], 0.10, 0.055, 0.40)
    ]

    for landmarks in faces:

        points = np.array([
            (p.x * width, p.y * height)
            for p in landmarks
        ], dtype=np.float32)

        face_width = np.linalg.norm(
            points[454] - points[234]
        )

        if face_width < 1:
            continue

        axis = (
            points[454] - points[234]
        ) / face_width

        vertical_axis = np.array(
            [-axis[1], axis[0]],
            dtype=np.float32
        )

        face_mask = np.zeros_like(highlight_mask)

        for indices, rx, ry, weight in highlight_regions:

            center = np.mean(points[indices], axis=0)

            radius_x = face_width * rx
            radius_y = face_width * ry

            dx = grid_x - center[0]
            dy = grid_y - center[1]

            local_x = dx * axis[0] + dy * axis[1]

            local_y = (
                dx * vertical_axis[0]
                + dy * vertical_axis[1]
            )

            distance = (
                (local_x / radius_x)**2
                + (local_y / radius_y)**2
            )

            gradient = (
                np.clip(1 - distance, 0, 1)**2
            ) * weight

            face_mask = np.maximum(
                face_mask, gradient
            )

        skin_mask = create_skin_mask(
            image, landmarks
        ).astype(np.float32) / 255.0

        face_mask *= skin_mask

        highlight_mask = np.maximum(
            highlight_mask, face_mask
        )

    alpha = highlight_mask * strength * 0.85

    lab = cv2.cvtColor(
        image, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    highlight_rgb = np.array(
        [[color]], dtype=np.uint8
    )

    highlight_lab = cv2.cvtColor(
        highlight_rgb, cv2.COLOR_RGB2LAB
    )[0, 0].astype(np.float32)

    result = lab.copy()

    # Increase luminosity without harsh white patches
    result[:, :, 0] += (
        255 - lab[:, :, 0]
    ) * alpha * 0.65

    # Add a subtle highlighter tint
    result[:, :, 1] += (
        highlight_lab[1] - lab[:, :, 1]
    ) * alpha * 0.30

    result[:, :, 2] += (
        highlight_lab[2] - lab[:, :, 2]
    ) * alpha * 0.30

    colored = cv2.cvtColor(
        np.clip(result, 0, 255).astype(np.uint8),
        cv2.COLOR_LAB2RGB
    )

    colored[alpha == 0] = image[alpha == 0]

    return colored