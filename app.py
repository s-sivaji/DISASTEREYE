"""DisasterEye — local disaster-assessment workspace (no external APIs)."""

from __future__ import annotations

import io
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

from modules.flood_detection import detect_flood
from modules.damage_assessment import assess_damage

APP_TITLE = "DisasterEye"
APP_TAGLINE = "AI-Powered Disaster Assessment and Emergency Response System"
ILLUSTRATIVE_NOTE = (
    "Illustrative sample data only. These figures are not real disaster "
    "information and are not connected to any live feed."
)

NAV_ITEMS = (
    "Dashboard",
    "Image Analysis",
    "Damage Assessment",
    "Disaster Map",
    "AI Agents",
    "Rescue Planning",
    "Reports",
)

ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
@st.cache_resource
def load_yolo_model():
    return YOLO("yolo26n.pt")

SAMPLE_METRICS = (
    ("Incidents monitored", "12"),
    ("Images queued", "48"),
    ("Zones flagged", "5"),
    ("Teams listed", "7"),
)

SAMPLE_ACTIVITY = (
    ("08:40", "Sample image batch marked ready for review"),
    ("09:15", "Sample zone status changed to Watch"),
    ("10:02", "Sample rescue checklist drafted"),
    ("11:20", "Sample situation brief saved locally"),
)

SAMPLE_STATUS = (
    {
        "Type": "Flood (sample)",
        "Region": "Sample Region A",
        "Severity": "Watch",
        "Status": "Illustrative",
    },
    {
        "Type": "Wildfire (sample)",
        "Region": "Sample Region B",
        "Severity": "Elevated",
        "Status": "Illustrative",
    },
    {
        "Type": "Storm (sample)",
        "Region": "Sample Region C",
        "Severity": "Advisory",
        "Status": "Illustrative",
    },
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --de-navy: #0b1220;
            --de-card: #111b2e;
            --de-line: rgba(34, 211, 238, 0.28);
            --de-cyan: #22d3ee;
            --de-text: #e6edf7;
            --de-muted: #93a4bd;
        }
        .stApp {
            background: radial-gradient(1200px 500px at 10% -10%, #143049 0%, var(--de-navy) 46%);
            color: var(--de-text);
        }
        [data-testid="stSidebar"] {
            background: #0a1424;
            border-right: 1px solid var(--de-line);
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label {
            color: var(--de-text);
        }
        .de-brand {
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: var(--de-cyan);
            margin-bottom: 0.15rem;
        }
        .de-brand-sub {
            color: var(--de-muted);
            font-size: 0.82rem;
            line-height: 1.35;
            margin-bottom: 0.8rem;
        }
        .de-welcome {
            background: linear-gradient(135deg, #122033 0%, #0e1a2c 100%);
            border: 1px solid var(--de-line);
            border-radius: 16px;
            padding: 1.35rem 1.5rem 1.1rem;
            margin-bottom: 0.4rem;
        }
        .de-kicker {
            color: var(--de-cyan);
            font-size: 0.78rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .de-welcome h2 {
            margin: 0 0 0.4rem 0;
            color: var(--de-text);
            font-size: 1.7rem;
        }
        .de-welcome p {
            margin: 0;
            color: var(--de-muted);
            font-size: 1rem;
        }
        .de-banner {
            background: rgba(34, 211, 238, 0.08);
            border: 1px solid var(--de-line);
            border-left: 4px solid var(--de-cyan);
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            color: #c9f6fd;
            font-size: 0.92rem;
            margin: 0.85rem 0 1.1rem;
        }
        .de-section {
            color: var(--de-text);
            font-size: 1.15rem;
            font-weight: 650;
            margin: 1.1rem 0 0.35rem;
        }
        .de-card {
            background: var(--de-card);
            border: 1px solid var(--de-line);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.55rem;
        }
        .de-card strong {
            color: var(--de-cyan);
            font-weight: 600;
        }
        .de-card span {
            color: var(--de-text);
        }
        [data-testid="stMetric"] {
            background: var(--de-card);
            border: 1px solid var(--de-line);
            border-radius: 14px;
            padding: 0.85rem 1rem 0.7rem;
        }
        [data-testid="stMetricLabel"] {
            color: var(--de-muted);
            white-space: normal;
            overflow: visible;
            min-height: 2.4rem;
        }
        [data-testid="stMetricLabel"] * {
            overflow: visible !important;
            white-space: normal !important;
            text-overflow: clip !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--de-cyan);
        }
        [data-testid="stMetricDelta"] svg {
            display: none;
        }
        [data-testid="stMetricDelta"] {
            color: var(--de-muted) !important;
        }
        div[data-testid="stRadio"] label {
            color: var(--de-text);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            border: 1px solid var(--de-cyan);
        }
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def illustrative_banner() -> None:
    st.markdown(
        f'<div class="de-banner">{ILLUSTRATIVE_NOTE}</div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, summary: str) -> None:
    st.markdown(f"### {title}")
    st.caption(summary)


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown('<div class="de-brand">DisasterEye</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="de-brand-sub">Assessment and response workspace. '
            "Local demo — no live feeds.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")
        page = st.radio(
            "Modules",
            NAV_ITEMS,
            key="active_page",
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption(ILLUSTRATIVE_NOTE)
    return page


def render_dashboard() -> None:
    st.markdown(
        """
        <div class="de-welcome">
            <div class="de-kicker">Command overview</div>
            <h2>Welcome to DisasterEye</h2>
            <p>AI-Powered Disaster Assessment and Emergency Response System.
            This dashboard is a local workspace for reviewing sample status,
            uploading images, and opening the modules that will be connected later.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    illustrative_banner()

    columns = st.columns(4)
    for column, (label, value) in zip(columns, SAMPLE_METRICS):
        column.metric(
            label,
            value,
            delta="Illustrative",
            help="Illustrative sample statistic, not a live count",
        )
    st.caption("Each figure above is an illustrative sample statistic.")

    st.markdown('<div class="de-section">Recent activity</div>', unsafe_allow_html=True)
    st.caption("Illustrative activity log. These events did not occur.")
    for when, detail in SAMPLE_ACTIVITY:
        st.markdown(
            f'<div class="de-card"><strong>{when}</strong> &nbsp; <span>{detail}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="de-section">Disaster status</div>', unsafe_allow_html=True)
    st.caption(
        "Illustrative status board. Region names and severity labels are fictional samples."
    )
    st.dataframe(SAMPLE_STATUS, width="stretch", hide_index=True)

def render_image_analysis() -> None:
    page_header(
        "Image Analysis",
        "Run general object detection and preliminary water-region segmentation.",
    )

    yolo_tab, flood_tab = st.tabs(["YOLO Object Detection", "Flood Detection"])

    with yolo_tab:
        st.info(
            "YOLO detects general object classes. It does NOT directly "
            "measure flood extent, structural damage, or disaster severity."
        )
        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.25,
            step=0.05,
            key="yolo_confidence",
        )
        uploaded = st.file_uploader(
            "Upload an image for object detection",
            type=["jpg", "jpeg", "png"],
            key="yolo_image",
        )

        if uploaded is not None:
            try:
                image = Image.open(uploaded).convert("RGB")
            except Exception:
                st.error("Unable to read the uploaded image.")
            else:
                if st.button("Analyse Objects", key="run_yolo"):
                    try:
                        model = load_yolo_model()
                        with st.spinner("Running YOLO detection..."):
                            results = model(np.array(image), conf=confidence)
                        result = results[0]
                        annotated_image = Image.fromarray(result.plot())

                        col1, col2 = st.columns(2)
                        with col1:
                            st.image(image, caption="Original Image", width="stretch")
                        with col2:
                            st.image(
                                annotated_image,
                                caption="Detected Objects",
                                width="stretch",
                            )

                        rows = []
                        for box in result.boxes:
                            cls_id = int(box.cls[0])
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            rows.append({
                                "Object Class": model.names[cls_id],
                                "Confidence (%)": round(float(box.conf[0]) * 100, 2),
                                "X1": round(x1, 2),
                                "Y1": round(y1, 2),
                                "X2": round(x2, 2),
                                "Y2": round(y2, 2),
                            })

                        st.subheader("Detection Summary")
                        st.metric("Total Objects Detected", len(rows))
                        if rows:
                            st.write(
                                "Detected Objects:",
                                ", ".join(sorted({row["Object Class"] for row in rows})),
                            )
                            st.dataframe(
                                pd.DataFrame(rows),
                                width="stretch",
                                hide_index=True,
                            )
                        else:
                            st.warning(
                                "No detections found at the selected confidence threshold."
                            )
                    except Exception as e:
                        st.error(f"YOLO inference error: {e}")

    with flood_tab:
        st.info(
            "This uses a general-purpose semantic-segmentation model to highlight "
            "water-like classes. The result is preliminary and is not a verified "
            "flood map or flood-extent measurement."
        )
        flood_upload = st.file_uploader(
            "Upload an image for water-region segmentation",
            type=["jpg", "jpeg", "png"],
            key="flood_image",
        )
        if flood_upload is not None:
            try:
                flood_image = Image.open(flood_upload).convert("RGB")
                st.image(flood_image, caption="Input Image", width="stretch")
            except Exception:
                st.error("Unable to read the uploaded image.")
            else:
                if st.button("Detect Water Regions", key="run_flood"):
                    with st.spinner("Running preliminary segmentation..."):
                        result = detect_flood(flood_image)
                    if result.get("success"):
                        st.metric(
                            "Pixels assigned to water-related classes",
                            f'{result["water_percentage"]:.2f}%',
                        )
                        st.caption(
                            "This percentage is the share of image pixels assigned "
                            "to the model's selected labels, not confirmed flooded area."
                        )
                        left, right = st.columns(2)
                        with left:
                            st.image(
                                result["overlay"],
                                caption="Water-region overlay",
                                width="stretch",
                            )
                        with right:
                            st.image(
                                result["mask"],
                                caption="Water-region mask",
                                width="stretch",
                            )
                        st.write(
                            "Model labels:",
                            ", ".join(result.get("water_classes", [])),
                        )
                    else:
                        st.error(result.get("message", "Flood segmentation failed."))


def render_placeholder(title: str, summary: str, upcoming: str) -> None:
    page_header(title, summary)
    st.info(
        "This module is a placeholder. It does not load live data and does not "
        "call external services."
    )
    illustrative_banner()
    st.markdown(
        f'<div class="de-card"><span>{upcoming}</span></div>',
        unsafe_allow_html=True,
    )


def render_damage_assessment() -> None:
    page_header(
        "Damage Assessment",
        "Compare before-and-after images and highlight visible changes.",
    )
    st.warning(
        "This prototype calculates image differences only. It does not confirm "
        "building damage, classify damage severity, or estimate structural safety. "
        "Different camera angles, lighting, weather, and image alignment can affect results."
    )

    col1, col2 = st.columns(2)
    with col1:
        before_upload = st.file_uploader(
            "Before-disaster image",
            type=["jpg", "jpeg", "png"],
            key="damage_before",
        )
        if before_upload is not None:
            st.image(before_upload, caption="Before image", width="stretch")
    with col2:
        after_upload = st.file_uploader(
            "After-disaster image",
            type=["jpg", "jpeg", "png"],
            key="damage_after",
        )
        if after_upload is not None:
            st.image(after_upload, caption="After image", width="stretch")

    if before_upload is not None and after_upload is not None:
        if st.button("Compare Images", type="primary", key="compare_damage"):
            try:
                before_bytes = io.BytesIO(before_upload.getvalue())
                after_bytes = io.BytesIO(after_upload.getvalue())
                with st.spinner("Comparing images..."):
                    result = assess_damage(before_bytes, after_bytes)

                if result.get("success"):
                    st.metric(
                        "Changed pixels (prototype indicator)",
                        f'{result["change_percentage"]:.2f}%',
                    )
                    st.caption(
                        "This is a pixel-change percentage based on a fixed threshold; "
                        "it is not a damage percentage."
                    )
                    heat_col, mask_col = st.columns(2)
                    with heat_col:
                        st.image(
                            result["heatmap"],
                            caption="Image difference heatmap",
                            width="stretch",
                        )
                    with mask_col:
                        st.image(
                            result["mask"],
                            caption="Binary change mask",
                            width="stretch",
                        )

                    heat_buffer = io.BytesIO()
                    result["heatmap"].save(heat_buffer, format="PNG")
                    st.download_button(
                        "Download heatmap",
                        data=heat_buffer.getvalue(),
                        file_name="damage_heatmap.png",
                        mime="image/png",
                    )
                    mask_buffer = io.BytesIO()
                    result["mask"].save(mask_buffer, format="PNG")
                    st.download_button(
                        "Download change mask",
                        data=mask_buffer.getvalue(),
                        file_name="damage_mask.png",
                        mime="image/png",
                    )
                else:
                    st.error(result.get("message", "Image comparison failed."))
            except Exception as e:
                st.error(f"Damage comparison error: {e}")
    else:
        st.caption("Upload both images to enable comparison.")


def render_disaster_map() -> None:
    render_placeholder(
        "Disaster Map",
        "Future workspace for plotting sample zones without calling a map service.",
        "A local zone list will appear here later. This build does not request "
        "map tiles or publish any location as a real incident.",
    )
    st.caption("Illustrative zone list. These places are labels only.")
    st.dataframe(
        [
            {"Zone": "Sample Zone 1", "Label": "Watch", "Source": "Illustrative"},
            {"Zone": "Sample Zone 2", "Label": "Advisory", "Source": "Illustrative"},
        ],
        width="stretch",
        hide_index=True,
    )


def render_ai_agents() -> None:
    render_placeholder(
        "AI Agents",
        "Future workspace for task agents that draft briefs from local inputs.",
        "Agent roles such as scene reviewer and logistics scribe will be listed "
        "here. None of them run, and none call an external model API.",
    )


def render_rescue_planning() -> None:
    render_placeholder(
        "Rescue Planning",
        "Future workspace for drafting team assignments from sample checklists.",
        "A planning form will collect priorities and produce a local checklist. "
        "Nothing on this page dispatches people or contacts an agency.",
    )


def render_reports() -> None:
    render_placeholder(
        "Reports",
        "Future workspace for exporting a local situation brief.",
        "Report export will assemble the illustrative dashboard figures and any "
        "image metadata from this session. No report is generated yet.",
    )


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🌊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    if "active_page" not in st.session_state:
        st.session_state.active_page = NAV_ITEMS[0]

    page = render_sidebar()
    pages = {
        "Dashboard": render_dashboard,
        "Image Analysis": render_image_analysis,
        "Damage Assessment": render_damage_assessment,
        "Disaster Map": render_disaster_map,
        "AI Agents": render_ai_agents,
        "Rescue Planning": render_rescue_planning,
        "Reports": render_reports,
    }
    try:
        pages[page]()
    except Exception:
        st.error(
            "This page could not be displayed. Return to the Dashboard and try again."
        )


if __name__ == "__main__":
    main()
