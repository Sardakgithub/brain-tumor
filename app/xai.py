"""
xai.py
------
Explainable AI methods for the Brain Tumor Detection pipeline.
Implements:
  1. Grad-CAM  — gradient-weighted class activation mapping
  2. LIME       — local interpretable model-agnostic explanations
  3. SHAP       — SHapley Additive exPlanations (GradientExplainer)

Each function returns a matplotlib Figure ready for Streamlit st.pyplot().
"""

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server use
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2
from PIL import Image
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Helper utilities
# ─────────────────────────────────────────────────────────────────────────────

def _overlay_heatmap(base_img: np.ndarray, heatmap: np.ndarray,
                     alpha: float = 0.45, colormap=cv2.COLORMAP_JET) -> np.ndarray:
    """
    Overlay a heatmap on top of a base image.

    Args:
        base_img : uint8 RGB array (H, W, 3)
        heatmap  : float array (H, W) in [0, 1]
        alpha    : blending weight for the heatmap
        colormap : OpenCV colormap constant

    Returns:
        Blended uint8 RGB image
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored = cv2.applyColorMap(heatmap_uint8, colormap)          # BGR
    colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)         # RGB

    # Resize heatmap to match base image dimensions if needed
    if colored_rgb.shape[:2] != base_img.shape[:2]:
        colored_rgb = cv2.resize(colored_rgb, (base_img.shape[1], base_img.shape[0]))

    overlay = cv2.addWeighted(base_img, 1 - alpha, colored_rgb, alpha, 0)
    return overlay


def _make_figure(ncols: int = 3, figsize: tuple = (15, 5)) -> tuple:
    """Create a styled matplotlib figure."""
    fig, axes = plt.subplots(1, ncols, figsize=figsize, facecolor="#0e1117")
    for ax in (axes if ncols > 1 else [axes]):
        ax.set_facecolor("#0e1117")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
    return fig, axes


# ─────────────────────────────────────────────────────────────────────────────
#  1. Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────

def gradcam_explain(model, preprocessed_input, display_img, conv_layer_name=None):
    """
    Generate Grad-CAM explanation for a given image.
    
    Args:
        model              : Keras model
        preprocessed_input : float32 array (1, H, W, 3)
        display_img        : uint8 RGB array for visualization
        conv_layer_name    : optional layer name, auto-detected if None
    
    Returns:
        matplotlib Figure
    """
    import tensorflow as tf
    import numpy as np
    import cv2

    try:
        # ✅ Ensure model is built
        _ = model.predict(preprocessed_input)

        # ✅ Get last conv layer if not specified
        if conv_layer_name is None:
            conv_layer_name = get_last_conv_layer_name(model)

        if conv_layer_name is None:
            return _gradcam_dummy_figure(display_img)

        # ✅ Create grad model
        grad_model = tf.keras.models.Model(
            inputs=model.input,
            outputs=[
                model.get_layer(conv_layer_name).output,
                model.output
            ]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(preprocessed_input)

            # 🔥 MULTI-CLASS FIX (IMPORTANT)
            class_idx = tf.argmax(predictions[0])
            loss = predictions[:, class_idx]

        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)

        # Global average pooling
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]

        # Weight feature maps
        cam = tf.reduce_sum(pooled_grads * conv_outputs, axis=-1)

        # Normalize
        cam = np.maximum(cam.numpy(), 0)
        cam = cam / (cam.max() + 1e-8)

        # Resize to image
        cam = cv2.resize(cam, (display_img.shape[1], display_img.shape[0]))

        # Overlay
        heatmap = np.uint8(255 * cam)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(display_img, 0.6, heatmap, 0.4, 0)

        return _plot_explanation(
            display_img,
            cam,
            overlay,
            ["Original", "Grad-CAM", "Overlay"],
            "Grad-CAM"
        )

    except Exception as e:
        logger.error(f"Grad-CAM failed: {e}")
        return _gradcam_dummy_figure(display_img)


def _gradcam_dummy_figure(display_img: np.ndarray):
    """Synthetic Grad-CAM explanation when the model is unavailable."""
    h, w = display_img.shape[:2]
    # Create a simple gradient-based heatmap from image intensity
    gray = cv2.cvtColor(display_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Apply Gaussian blur to simulate class activation
    cam = cv2.GaussianBlur(gray, (21, 21), 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    overlay = _overlay_heatmap(display_img, cam, colormap=cv2.COLORMAP_JET)
    return _plot_explanation(
        display_img, cam, overlay,
        titles=["Original MRI", "Grad-CAM (Simulated)", "Overlay"],
        method_name="Grad-CAM (Demo)"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  2. LIME
# ─────────────────────────────────────────────────────────────────────────────

def lime_explain(model, display_img: np.ndarray, num_samples: int = 50):
    """
    Generate LIME explanation using superpixel segmentation.

    Args:
        model       : Keras model
        display_img : uint8 RGB array (H, W, 3)
        num_samples : LIME perturbation samples (higher = more accurate but slower)

    Returns:
        matplotlib Figure with [Original | LIME Mask | Overlay]
    """
    try:
        from lime import lime_image
        from skimage.segmentation import mark_boundaries
        import warnings

        def _predict_fn(images: np.ndarray) -> np.ndarray:
            """Wrapper: LIME passes (N, H, W, 3) uint8 → model expects float32."""
            batch = images.astype(np.float32) / 255.0
            raw = model.predict(batch)
            if raw.shape[-1] == 1:
                tumor_prob = raw[:, 0]
                no_tumor_prob = 1.0 - tumor_prob
            else:
                no_tumor_prob = raw[:, 0]
                tumor_prob = raw[:, 1]
            return np.column_stack([no_tumor_prob, tumor_prob])

        explainer = lime_image.LimeImageExplainer()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explanation = explainer.explain_instance(
                display_img,
                _predict_fn,
                top_labels=2,
                hide_color=0,
                num_samples=num_samples,
                batch_size=16,
            )

        # Get mask for the top predicted label
        top_label = explanation.top_labels[0]
        temp, mask = explanation.get_image_and_mask(
            top_label,
            positive_only=True,
            num_features=8,
            hide_rest=False,
        )

        # Create a clean heatmap from the mask
        lime_heatmap = mask.astype(np.float32)
        lime_heatmap = (lime_heatmap - lime_heatmap.min()) / (lime_heatmap.max() - lime_heatmap.min() + 1e-8)

        # Boundary overlay via skimage
        boundary_img = mark_boundaries(display_img, mask, color=(1, 0.5, 0), mode="thick")
        boundary_img = np.uint8(boundary_img * 255)

        return _plot_explanation(
            display_img, lime_heatmap, boundary_img,
            titles=["Original MRI", "LIME Feature Mask", "Important Regions"],
            method_name="LIME"
        )

    except ImportError:
        logger.warning("lime not installed — using synthetic LIME explanation.")
        return _lime_dummy_figure(display_img)
    except Exception as e:
        logger.error(f"LIME failed: {e}")
        return _lime_dummy_figure(display_img)


def _lime_dummy_figure(display_img: np.ndarray):
    """Synthetic LIME explanation when the library is unavailable."""
    h, w = display_img.shape[:2]
    # Divide into a 7×7 superpixel grid and score by brightness
    grid_h, grid_w = h // 7, w // 7
    mask = np.zeros((h, w), dtype=np.float32)
    for i in range(7):
        for j in range(7):
            r0, r1 = i * grid_h, (i + 1) * grid_h
            c0, c1 = j * grid_w, (j + 1) * grid_w
            score = float(np.mean(display_img[r0:r1, c0:c1])) / 255.0
            mask[r0:r1, c0:c1] = score
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    overlay = _overlay_heatmap(display_img, mask, colormap=cv2.COLORMAP_COOL)
    return _plot_explanation(
        display_img, mask, overlay,
        titles=["Original MRI", "LIME Mask (Simulated)", "Important Regions"],
        method_name="LIME (Demo)"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  3. SHAP
# ─────────────────────────────────────────────────────────────────────────────

def shap_explain(model, preprocessed_input: np.ndarray, display_img: np.ndarray):
    """
    Generate SHAP explanation using GradientExplainer (for Keras models)
    or a pixel-partition approach (for alternatives).

    Args:
        model              : Keras model
        preprocessed_input : float32 array (1, H, W, 3)
        display_img        : uint8 RGB array (H, W, 3)

    Returns:
        matplotlib Figure with [Original | SHAP Values | Overlay]
    """
    try:
        import shap

        # Use a small background dataset (mean of the image repeated)
        background = np.repeat(
            np.mean(preprocessed_input, axis=(1, 2), keepdims=True),
            preprocessed_input.shape[0], axis=0
        )

        # GradientExplainer for TF/Keras models
        explainer = shap.GradientExplainer(model, background)
        shap_values = explainer.shap_values(preprocessed_input)

        # shap_values: list[array] for each output, or single array
        if isinstance(shap_values, list):
            sv = shap_values[0][0]  # (H, W, 3)
        else:
            sv = shap_values[0]     # (H, W, 3)

        # Aggregate across colour channels → importance map
        importance = np.abs(sv).mean(axis=-1)  # (H, W)
        importance = (importance - importance.min()) / (importance.max() - importance.min() + 1e-8)

        overlay = _overlay_heatmap(display_img, importance, colormap=cv2.COLORMAP_PLASMA)

        return _plot_explanation(
            display_img, importance, overlay,
            titles=["Original MRI", "SHAP Values", "Overlay"],
            method_name="SHAP"
        )

    except ImportError:
        logger.warning("shap not installed — using synthetic SHAP explanation.")
        return _shap_dummy_figure(display_img)
    except Exception as e:
        logger.error(f"SHAP failed: {e}")
        return _shap_dummy_figure(display_img)


def _shap_dummy_figure(display_img: np.ndarray):
    """Synthetic SHAP explanation when library is unavailable."""
    h, w = display_img.shape[:2]
    # Edge-based importance proxy using Sobel operator
    gray = cv2.cvtColor(display_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    importance = np.sqrt(sobelx ** 2 + sobely ** 2)
    importance = (importance - importance.min()) / (importance.max() - importance.min() + 1e-8)
    overlay = _overlay_heatmap(display_img, importance, colormap=cv2.COLORMAP_PLASMA)
    return _plot_explanation(
        display_img, importance, overlay,
        titles=["Original MRI", "SHAP Values (Simulated)", "Overlay"],
        method_name="SHAP (Demo)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions for model introspection
# ─────────────────────────────────────────────────────────────────────────────

def get_last_conv_layer_name(model):
    """Find the last Conv2D layer in the model."""
    from tensorflow.keras.layers import Conv2D
    
    for layer in reversed(model.layers):
        if isinstance(layer, Conv2D):
            return layer.name
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  Shared plotting helper
# ─────────────────────────────────────────────────────────────────────────────

def _plot_explanation(original: np.ndarray, heatmap: np.ndarray,
                      overlay: np.ndarray, titles: list, method_name: str):
    """
    Create a three-panel matplotlib figure: original | heatmap | overlay.

    Args:
        original   : uint8 RGB (H, W, 3)
        heatmap    : float array (H, W) in [0, 1]
        overlay    : uint8 RGB (H, W, 3)
        titles     : list of three panel titles
        method_name: string label used in the figure title

    Returns:
        matplotlib Figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0e1117")
    fig.suptitle(f"Explainability — {method_name}", color="white",
                 fontsize=15, fontweight="bold", y=1.01)

    images_and_cmaps = [
        (original, None),
        (heatmap, "RdYlGn_r"),
        (overlay, None),
    ]

    for ax, (img, cmap), title in zip(axes, images_and_cmaps, titles):
        ax.set_facecolor("#0e1117")
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, color="#cbd5e1", fontsize=11, pad=8)
        ax.axis("off")

    # Add a colorbar to the heatmap panel
    norm = matplotlib.colors.Normalize(vmin=0, vmax=1)
    sm = cm.ScalarMappable(cmap="RdYlGn_r", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    cbar.outline.set_edgecolor("white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=8)
    cbar.set_label("Importance", color="white", fontsize=9)

    plt.tight_layout()
    return fig
