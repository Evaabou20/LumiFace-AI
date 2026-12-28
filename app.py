import streamlit as st # type: ignore
import time
import hashlib
import numpy as np # type: ignore
from PIL import Image, ImageOps, UnidentifiedImageError # type: ignore
from io import BytesIO
from streamlit_image_comparison import image_comparison # type: ignore

from face_editor import (
    detect_faces,
    smooth_skin,
    remove_blemishes,
    whiten_teeth,
    enhance_eyes,
    enlarge_eyes,
    enhance_lips,
    apply_lipstick,
    apply_blush,
    apply_eyeshadow,
    apply_foundation,
    apply_highlighter,
    slim_face,
    reshape_jawline,
    reshape_nose,
    adjust_brightness,
    adjust_contrast
)

st.set_page_config(
    page_title="LumiFace AI",
    page_icon="✨",
    layout="wide"
)

st.title("✨ LumiFace AI")
st.caption("Enhance your beauty, powered by AI.")

st.divider()

# Maximum supported image resolution: 12 megapixels
MAX_IMAGE_PIXELS = 12_000_000

# Upload image
uploaded_file = st.file_uploader(
    "Upload your photo",
    type=["jpg", "jpeg", "png"]
)

# Default editing settings
DEFAULT_SETTINGS = {
    "smoothing": 0,
    "blemishes": 0,
    "teeth_whitening": 0,
    "eye_enhancement": 0,
    "eye_enlargement": 0,
    "lip_enhancement": 0,
    "face_slimming": 0,
    "jawline_reshaping": 0,
    "nose_reshaping": 0,
    "foundation_color": "#D2AA8C",
    "foundation_intensity": 0,
    "lipstick_color": "#A52D4B",
    "lipstick_intensity": 0,
    "blush_color": "#DC6478",
    "blush_intensity": 0,
    "eyeshadow_color": "#915F6E",
    "eyeshadow_intensity": 0,
    "highlighter_color": "#F5DCC3",
    "highlighter_intensity": 0,
    "brightness": 0,
    "contrast": 1.0
}

def reset_all_edits():
    """Restore all editing controls to their default values."""

    for key, value in DEFAULT_SETTINGS.items():
        st.session_state[key] = value

# Virtual makeup presets
MAKEUP_PRESETS = {
    "Natural Beauty": {
        "foundation_color": "#D2AA8C",
        "foundation_intensity": 25,
        "lipstick_color": "#B87880",
        "lipstick_intensity": 30,
        "blush_color": "#C08070",
        "blush_intensity": 35,
        "eyeshadow_color": "#B49A90",
        "eyeshadow_intensity": 20,
        "highlighter_color": "#F5DCC3",
        "highlighter_intensity": 25
    },

    "Soft Glam": {
        "foundation_color": "#D2AA8C",
        "foundation_intensity": 45,
        "lipstick_color": "#A52D4B",
        "lipstick_intensity": 55,
        "blush_color": "#DC6478",
        "blush_intensity": 50,
        "eyeshadow_color": "#915F6E",
        "eyeshadow_intensity": 50,
        "highlighter_color": "#F5DCC3",
        "highlighter_intensity": 45
    },

    "Golden Hour": {
        "foundation_color": "#C49A80",
        "foundation_intensity": 35,
        "lipstick_color": "#B57050",
        "lipstick_intensity": 45,
        "blush_color": "#D89070",
        "blush_intensity": 55,
        "eyeshadow_color": "#A67C52",
        "eyeshadow_intensity": 45,
        "highlighter_color": "#F5D29A",
        "highlighter_intensity": 60
    },

    "Evening Glam": {
        "foundation_color": "#D2AA8C",
        "foundation_intensity": 60,
        "lipstick_color": "#801B40",
        "lipstick_intensity": 85,
        "blush_color": "#B85070",
        "blush_intensity": 65,
        "eyeshadow_color": "#704050",
        "eyeshadow_intensity": 80,
        "highlighter_color": "#F5E4D5",
        "highlighter_intensity": 65
    }
}

def apply_makeup_preset(preset_name):
    """Apply the selected virtual makeup preset."""
    preset = MAKEUP_PRESETS[preset_name]

    for key, value in preset.items():
        if key == "foundation_color":
            continue

        st.session_state[key] = value

# Editing controls
st.sidebar.header("✨ Beauty Studio")
st.sidebar.caption("Your personal AI editing workspace")

# Retouch
with st.sidebar.expander("✨ Retouch", expanded=True):

    smoothing = st.slider(
        "Skin Smoothing", 0, 100, 0,
        key="smoothing"
    )

    blemishes = st.slider(
        "Blemish Removal", 0, 100, 0,
        key="blemishes"
    )

    teeth_whitening = st.slider(
        "Teeth Whitening", 0, 100, 0,
        key="teeth_whitening"
    )

    eye_enhancement = st.slider(
        "Eye Enhancement", 0, 100, 0,
        key="eye_enhancement"
    )

# Face Reshape
with st.sidebar.expander("💎 Face Reshape", expanded=False):

    face_slimming = st.slider(
        "Face Slimming", 0, 100, 0,
        key="face_slimming"
    )

    jawline_reshaping = st.slider(
        "Jawline Reshaping", 0, 100, 0,
        key="jawline_reshaping"
    )

    nose_reshaping = st.slider(
        "Nose Reshaping", 0, 100, 0,
        key="nose_reshaping"
    )

    eye_enlargement = st.slider(
        "Eye Enlargement", 0, 100, 0,
        key="eye_enlargement"
    )

    lip_enhancement = st.slider(
        "Lip Enhancement", 0, 100, 0,
        key="lip_enhancement"
    )

# Virtual Makeup
with st.sidebar.expander("💄 Virtual Makeup", expanded=False):

    st.markdown("**Makeup Presets**")
    st.caption("Choose your signature look")

    for preset_name in MAKEUP_PRESETS:
        st.button(
            preset_name,
            key=f"preset_{preset_name}",
            on_click=apply_makeup_preset,
            args=(preset_name,),
            width="stretch"
        )

    st.divider()

    st.markdown("**Foundation**")

    foundation_color = st.color_picker(
        "Foundation Color",
        value="#D2AA8C",
        key="foundation_color"
    )

    foundation_intensity = st.slider(
        "Foundation Intensity", 0, 100, 0,
        key="foundation_intensity"
    )

    st.divider()

    st.markdown("**Lipstick**")

    lipstick_color = st.color_picker(
        "Lipstick Color",
        value="#A52D4B",
        key="lipstick_color"
    )

    lipstick_intensity = st.slider(
        "Lipstick Intensity", 0, 100, 0,
        key="lipstick_intensity"
    )

    st.divider()

    st.markdown("**Blush**")

    blush_color = st.color_picker(
        "Blush Color",
        value="#DC6478",
        key="blush_color"
    )

    blush_intensity = st.slider(
        "Blush Intensity", 0, 100, 0,
        key="blush_intensity"
    )

    st.divider()

    st.markdown("**Eyeshadow**")

    eyeshadow_color = st.color_picker(
        "Eyeshadow Color",
        value="#915F6E",
        key="eyeshadow_color"
    )

    eyeshadow_intensity = st.slider(
        "Eyeshadow Intensity", 0, 100, 0,
        key="eyeshadow_intensity"
    )

    st.divider()

    st.markdown("**Highlighter**")

    highlighter_color = st.color_picker(
        "Highlighter Color",
        value="#F5DCC3",
        key="highlighter_color"
    )

    highlighter_intensity = st.slider(
        "Highlighter Intensity", 0, 100, 0,
        key="highlighter_intensity"
    )

# Image Adjustments
with st.sidebar.expander("🎚️ Adjustments", expanded=False):

    brightness = st.slider(
        "Brightness", -100, 100, 0,
        key="brightness"
    )

    contrast = st.slider(
        "Contrast", 0.5, 2.0, 1.0, 0.1,
        key="contrast"
    )

st.sidebar.divider()

st.sidebar.button(
    "↩️ Reset All Edits",
    on_click=reset_all_edits,
    width="stretch",
    type="primary"
)

# Initialize the session-local image cache
if "image_processing_cache" not in st.session_state:
    st.session_state.image_processing_cache = {
        "key": None,
        "image": None,
        "face_count": 0
    }

if uploaded_file is not None:
    start_time = time.perf_counter()
    # Generate a unique identifier for the uploaded photo
    image_id = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

    # Generate a cache key based on the photo and editing settings
    cache_key = (
        image_id,
        smoothing,
        blemishes,
        teeth_whitening,
        eye_enhancement,
        eye_enlargement,
        lip_enhancement,
        face_slimming,
        jawline_reshaping,
        nose_reshaping,
        foundation_color,
        foundation_intensity,
        lipstick_color,
        lipstick_intensity,
        blush_color,
        blush_intensity,
        eyeshadow_color,
        eyeshadow_intensity,
        highlighter_color,
        highlighter_intensity,
        brightness,
        contrast,
    )

    # Check whether the enhanced image is already cached
    cache = st.session_state.image_processing_cache

    cache_hit = (
        cache["key"] == cache_key
        and cache["image"] is not None
    )

   # Safely load and validate the uploaded image
    try:
        with Image.open(uploaded_file) as source_image:
            width, height = source_image.size

            original_image = ImageOps.exif_transpose(
                source_image
            ).convert("RGB")

            if width * height > MAX_IMAGE_PIXELS:
                scale = (MAX_IMAGE_PIXELS / (width * height)) ** 0.5

                new_width = max(1, int(original_image.width * scale))
                new_height = max(1, int(original_image.height * scale))

                original_image = original_image.resize(
                    (new_width, new_height),
                    Image.Resampling.LANCZOS
                )

                st.info(
                    "High-resolution photo automatically optimized "
                    "for smoother processing."
                )

        image = np.array(original_image)

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.session_state.image_processing_cache = {
            "key": None,
            "image": None,
            "face_count": 0
        }

        st.error(
            "Unable to process this image. "
            "Please upload a valid JPG, JPEG, or PNG file."
        )
        st.stop()

    # Retrieve the enhanced image when the cache matches
    if cache_hit:
        edited_image = cache["image"].copy()
        face_count = cache["face_count"]
    else:
        # Detect faces
        faces = detect_faces(image)
        face_count = len(faces)

        # Apply editing effects
        edited_image = remove_blemishes(
            image,
            blemishes,
            debug=False,
            cached_landmarks=faces
        )

        edited_image = smooth_skin(
            edited_image,
            smoothing,
            cached_landmarks=faces
        )

        foundation_rgb = tuple(
            int(foundation_color[i:i + 2], 16)
            for i in (1, 3, 5)
        )

        edited_image = apply_foundation(
            edited_image,
            foundation_rgb,
            foundation_intensity,
            cached_landmarks=faces
        )

        edited_image = whiten_teeth(
            edited_image,
            teeth_whitening,
            cached_landmarks=faces
        )

        edited_image = enhance_eyes(
            edited_image,
            eye_enhancement,
            cached_landmarks=faces
        )

        edited_image = enlarge_eyes(edited_image, eye_enlargement)
        edited_image = enhance_lips(edited_image, lip_enhancement)

        # Refresh landmarks if facial geometry has changed
        if eye_enlargement > 0 or lip_enhancement > 0:
            makeup_landmarks = detect_faces(edited_image)
        else:
            makeup_landmarks = faces

        lipstick_rgb = tuple(
            int(lipstick_color[i:i + 2], 16)
            for i in (1, 3, 5)
        )

        edited_image = apply_lipstick(
            edited_image,
            lipstick_rgb,
            lipstick_intensity,
            cached_landmarks=makeup_landmarks
        )

        blush_rgb = tuple(
            int(blush_color[i:i + 2], 16)
            for i in (1, 3, 5)
        )

        edited_image = apply_blush(
            edited_image,
            blush_rgb,
            blush_intensity,
            cached_landmarks=makeup_landmarks
        )

        eyeshadow_rgb = tuple(
            int(eyeshadow_color[i:i + 2], 16)
            for i in (1, 3, 5)
        )

        edited_image = apply_eyeshadow(
            edited_image,
            eyeshadow_rgb,
            eyeshadow_intensity,
            cached_landmarks=makeup_landmarks
        )

        highlighter_rgb = tuple(
            int(highlighter_color[i:i + 2], 16)
            for i in (1, 3, 5)
        )

        edited_image = apply_highlighter(
            edited_image,
            highlighter_rgb,
            highlighter_intensity,
            cached_landmarks=makeup_landmarks
        )

        edited_image = slim_face(edited_image, face_slimming)
        edited_image = reshape_jawline(edited_image, jawline_reshaping)
        edited_image = reshape_nose(edited_image, nose_reshaping)
        edited_image = adjust_brightness(edited_image, brightness)
        edited_image = adjust_contrast(edited_image, contrast)

        # Store the processed image in the session cache
        st.session_state.image_processing_cache = {
            "key": cache_key,
            "image": edited_image.copy(),
            "face_count": face_count
        }

    # Display face detection status
    if face_count > 0:
        st.success(f"{face_count} face(s) detected successfully!")
    else:
        st.warning("No faces detected. Try a clear frontal photo.")
    # Performance measurement
    processing_time = time.perf_counter() - start_time

    st.caption(f"⚡ Processing time: {processing_time:.2f} seconds")

    # Before and after comparison
    st.subheader("✨ Your Transformation")

    view_mode = st.radio(
        "Preview Mode",
        ["Side by Side", "Interactive Comparison", "Enhanced Only"],
        horizontal=True,
        key="view_mode"
    )

    if view_mode == "Side by Side":
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Photo")
            st.image(image, width="stretch")

        with col2:
            st.subheader("Enhanced Photo")
            st.image(edited_image, width="stretch")

    elif view_mode == "Interactive Comparison":
        image_comparison(
            img1=Image.fromarray(image),
            img2=Image.fromarray(edited_image),
            label1="Before",
            label2="After",
            starting_position=50,
            make_responsive=True
        )

    elif view_mode == "Enhanced Only":
        st.image(edited_image, width="stretch")

    # Export edited image
    output = BytesIO()

    Image.fromarray(edited_image).save(
        output,
        format="PNG"
    )

    st.download_button(
        label="⬇️ Download Enhanced Photo",
        data=output.getvalue(),
        file_name="LumiFace_Enhanced.png",
        mime="image/png"
    )

else:
    # Clear the cached image when the uploaded photo is removed
    st.session_state.image_processing_cache = {
        "key": None,
        "image": None,
        "face_count": 0
    }

    st.info("Upload a photo to start your transformation.")

st.divider()

st.caption("LumiFace AI | Intelligent Photo Enhancement")