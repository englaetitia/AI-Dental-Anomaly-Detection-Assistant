import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np
import os
import torch
import urllib.request
from segment_anything import sam_model_registry, SamPredictor


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "model", "best.pt")
SAM_CHECKPOINT = os.path.join(BASE_DIR, "model", "sam_vit_b_01ec64.pth")


# =========================================================
# LOAD YOLO MODEL
# =========================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"YOLO model weights not found at: {MODEL_PATH}")

model = YOLO(MODEL_PATH)
print(f"✅ YOLO model loaded from: {MODEL_PATH}")


# =========================================================
# LOAD SAM MODEL - LIGHTWEIGHT VERSION
# =========================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
SAM_AVAILABLE = False
sam_predictor = None

try:
    if not os.path.exists(SAM_CHECKPOINT):
        print("Downloading lightweight SAM model. This happens only the first time...")
        url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
        urllib.request.urlretrieve(url, SAM_CHECKPOINT)
        print("✅ Lightweight SAM downloaded")

    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
    sam.to(device=device)
    sam_predictor = SamPredictor(sam)
    SAM_AVAILABLE = True
    print(f"✅ Lightweight SAM model loaded on {device}")

except Exception as e:
    SAM_AVAILABLE = False
    print(f"⚠️ SAM not available. Running detection-only mode. Error: {e}")


# =========================================================
# CLASSES AND COLORS
# =========================================================

class_names = {
    0: "Caries",
    1: "Infection",
    2: "Impacted Teeth",
    3: "Fractured Teeth",
    4: "Broken Crown / Root",
    5: "Healthy"
}

BOX_COLORS = {
    0: (40, 40, 220),
    1: (60, 180, 75),
    2: (220, 120, 40),
    3: (180, 60, 180),
    4: (70, 160, 220),
    5: (140, 140, 140)
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_severity_gui(area_px):
    if area_px < 500:
        return "Very Small", (90, 200, 180)
    elif area_px < 1500:
        return "Small", (80, 180, 120)
    elif area_px < 4000:
        return "Moderate", (255, 170, 60)
    else:
        return "Severe", (220, 60, 60)


def corner_negatives(x1, y1, x2, y2, margin=6):
    return np.array([
        [x1 + margin, y1 + margin],
        [x2 - margin, y1 + margin],
        [x1 + margin, y2 - margin],
        [x2 - margin, y2 - margin],
    ])


def get_anomaly_point_prompt_v2(image_rgb, x1, y1, x2, y2, class_id):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    crop = gray[y1:y2, x1:x2].astype(np.float32)

    if crop.size == 0:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        return np.array([[cx, cy]]), corner_negatives(x1, y1, x2, y2)

    threshold = np.percentile(crop, 15)
    dark_mask = (crop <= threshold).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        dark_mask,
        connectivity=8
    )

    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = int(np.argmax(areas)) + 1
        selected = (labels == largest_idx).astype(np.uint8)
    else:
        selected = dark_mask

    M = cv2.moments(selected)

    if M["m00"] > 0:
        local_cx = int(M["m10"] / M["m00"])
        local_cy = int(M["m01"] / M["m00"])
    else:
        local_cx = crop.shape[1] // 2
        local_cy = crop.shape[0] // 2

    cx = x1 + local_cx
    cy = y1 + local_cy

    pos_pts = np.array([[cx, cy]])
    neg_pts = corner_negatives(x1, y1, x2, y2)

    return pos_pts, neg_pts


def refine_anomaly_mask(mask, image_rgb, x1, y1, x2, y2):
    if mask.shape[:2] != image_rgb.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8),
            (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    mask = mask.astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    if num_labels <= 1:
        return mask

    largest_area = 0
    largest_label = 1

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > largest_area:
            largest_area = area
            largest_label = i

    refined = (labels == largest_label).astype(np.uint8)

    return refined


# =========================================================
# DETECTION FUNCTION
# =========================================================

def detect_anomalies(
    image,
    conf_threshold,
    iou_threshold=0.45,
    show_healthy=False,
    enable_segmentation=True
):

    if image is None:
        return None, "Please upload a dental X-ray image.", 0

    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    annotated = image.copy()

    try:
        results = model(image, conf=conf_threshold, iou=iou_threshold)
    except Exception as e:
        return None, f"Detection error: {str(e)}", 0

    boxes_list = []

    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])

                if class_id == 5 and not show_healthy:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                boxes_list.append({
                    "class_id": class_id,
                    "class_name": class_names.get(class_id, f"Class {class_id}"),
                    "confidence": float(box.conf[0]),
                    "coords": (int(x1), int(y1), int(x2), int(y2)),
                    "area_px": 0,
                    "severity": "N/A",
                    "sam_score": 0
                })

    if len(boxes_list) == 0:
        report = """
## Clinical AI Report

✅ No visible anomaly detected by the model.

Please correlate with clinical examination.
"""
        return annotated, report, 0

    use_seg = enable_segmentation and SAM_AVAILABLE

    if use_seg:
        sam_predictor.set_image(image)

        for det in boxes_list:
            x1, y1, x2, y2 = det["coords"]
            class_id = det["class_id"]

            pos_pts, neg_pts = get_anomaly_point_prompt_v2(
                image,
                x1,
                y1,
                x2,
                y2,
                class_id
            )

            all_pts = np.concatenate([pos_pts, neg_pts], axis=0)

            all_labels = np.array(
                [1] * len(pos_pts) + [0] * len(neg_pts),
                dtype=np.int32
            )

            box_prompt = np.array([x1, y1, x2, y2])

            mask_preds, scores, _ = sam_predictor.predict(
                point_coords=all_pts,
                point_labels=all_labels,
                box=box_prompt,
                multimask_output=True
            )

            best_idx = int(np.argmax(scores))
            raw_mask = mask_preds[best_idx]
            sam_score = float(scores[best_idx])

            refined_mask = refine_anomaly_mask(
                raw_mask,
                image,
                x1,
                y1,
                x2,
                y2
            )

            if refined_mask.sum() < 30 and sam_score > 0.8:
                refined_mask = raw_mask.astype(np.uint8)

            area_px = int(refined_mask.sum())
            severity, sev_color = get_severity_gui(area_px)

            det["area_px"] = area_px
            det["severity"] = severity
            det["sam_score"] = sam_score

            overlay = annotated.copy()
            overlay[refined_mask > 0] = sev_color

            annotated = cv2.addWeighted(
                overlay,
                0.38,
                annotated,
                0.62,
                0
            )

            contours, _ = cv2.findContours(
                refined_mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            cv2.drawContours(
                annotated,
                contours,
                -1,
                sev_color,
                2
            )

    for det in boxes_list:
        x1, y1, x2, y2 = det["coords"]
        color = BOX_COLORS.get(det["class_id"], (80, 180, 180))

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        label = f"{det['class_name']} | {det['confidence']:.0%}"

        (tw, th), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            2
        )

        cv2.rectangle(
            annotated,
            (x1, y1 - th - 10),
            (x1 + tw + 8, y1),
            color,
            -1
        )

        cv2.putText(
            annotated,
            label,
            (x1 + 4, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

    report = "## Clinical AI Report\n\n"
    report += f"### Findings Detected: {len(boxes_list)}\n\n"
    report += "| # | Finding | Confidence | Severity | Area | SAM Score |\n"
    report += "|---|---------|------------|----------|------|-----------|\n"

    for i, det in enumerate(boxes_list, 1):
        area = f"{det['area_px']:,} px" if use_seg else "N/A"
        sam_score = f"{det['sam_score']:.2f}" if use_seg else "N/A"

        report += (
            f"| {i} | {det['class_name']} | "
            f"{det['confidence']:.0%} | "
            f"{det['severity']} | "
            f"{area} | "
            f"{sam_score} |\n"
        )

    report += "\n### Clinical Notes\n"
    report += "- AI assists screening and visualization.\n"
    report += "- Final diagnosis must be confirmed clinically.\n"

    report += f"\n**Segmentation:** {'Enabled' if use_seg else 'Disabled'}"

    return annotated, report, len(boxes_list)


# =========================================================
# GUI
# =========================================================

custom_css = """
.gradio-container {
    max-width: 1350px !important;
    margin: auto !important;
    background: #f6fbfc !important;
}

h1, h2, h3 {
    color: #0d5c63 !important;
}

.card {
    background: white;
    border-radius: 18px;
    padding: 18px;
    border: 1px solid #d8ecef;
    box-shadow: 0 4px 14px rgba(13,92,99,0.08);
}

.primary-btn button {
    background: linear-gradient(90deg,#0d8c8f,#22b3a7) !important;
    color: white !important;
    border-radius: 12px !important;
    font-weight: bold !important;
}
"""

with gr.Blocks(
    title="DentalVision AI",
    theme=gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="cyan",
        neutral_hue="slate"
    ),
    css=custom_css
) as demo:

    gr.Markdown("""
# 🦷 DentalVision AI
### Professional Dental X-ray Analysis Assistant
""")

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group(elem_classes="card"):
                gr.Markdown("## Upload Dental X-ray")

                input_image = gr.Image(
                    type="numpy",
                    label="Panoramic Dental X-ray",
                    height=360
                )

                gr.Markdown("## Detection Settings")

                conf_slider = gr.Slider(
                    0.1,
                    0.9,
                    value=0.25,
                    step=0.05,
                    label="Detection Sensitivity"
                )

                iou_slider = gr.Slider(
                    0.2,
                    0.8,
                    value=0.45,
                    step=0.05,
                    label="Overlap Control"
                )

                seg_checkbox = gr.Checkbox(
                    label="Enable AI Segmentation",
                    value=True
                )

                show_healthy_checkbox = gr.Checkbox(
                    label="Show Healthy Teeth",
                    value=False
                )

                with gr.Row():
                    detect_btn = gr.Button(
                        "Analyze X-ray",
                        variant="primary",
                        elem_classes="primary-btn"
                    )

                    clear_btn = gr.Button(
                        "Clear",
                        variant="secondary"
                    )

        with gr.Column(scale=2):
            with gr.Group(elem_classes="card"):
                gr.Markdown("## AI Annotated X-ray")

                output_image = gr.Image(
                    type="numpy",
                    label="Detection Result",
                    height=550
                )

    with gr.Row():
        with gr.Column(scale=2):
            with gr.Group(elem_classes="card"):
                gr.Markdown("## Clinical Report")

                detection_list = gr.Markdown(
                    value="Upload an X-ray to begin analysis."
                )

        with gr.Column(scale=1):
            with gr.Group(elem_classes="card"):
                gr.Markdown("## Summary")

                detection_count = gr.Number(
                    label="Detected Findings",
                    value=0,
                    interactive=False
                )

                gr.Markdown("""
## Bounding Box Colors

- 🔴 Caries
- 🟢 Infection
- 🟠 Impacted Teeth
- 🟣 Fractured Teeth
- 🔵 Broken Crown / Root
- ⚪ Healthy

## Segmentation Severity

- 🟦 Very Small
- 🟢 Small
- 🟠 Moderate
- 🔴 Severe
""")

    gr.Markdown("""
---

### Disclaimer

This tool is intended for clinical support and educational use only.

Final diagnosis must always be confirmed by a qualified dentist.
""")

    detect_btn.click(
        fn=detect_anomalies,
        inputs=[
            input_image,
            conf_slider,
            iou_slider,
            show_healthy_checkbox,
            seg_checkbox
        ],
        outputs=[
            output_image,
            detection_list,
            detection_count
        ]
    )

    def clear_all():
        return None, "Upload an X-ray to begin analysis.", 0

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[
            input_image,
            detection_list,
            detection_count
        ]
    )


# =========================================================
# LAUNCH
# =========================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LAUNCHING DENTALVISION AI")
    print("=" * 60)

    demo.launch(
        share=True,
        debug=False,
        show_error=True,
        server_name="127.0.0.1",
        server_port=7860
    )

    print("✅ GUI running")
