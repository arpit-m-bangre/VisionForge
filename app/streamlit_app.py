from pathlib import Path
import sys
import tempfile

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from infer_track import track_video

st.set_page_config(page_title="VisionForge CCTV Tracker", layout="wide")
st.title("VisionForge — CCTV Data QA & YOLO11n Tracking")
st.caption(
    "Scoped 55-frame prototype: OpenCV Ingestion -> CVAT Labels -> Pandas QA -> YOLO11n Tracking -> CSV Export"
)

WEIGHTS_PATH = ROOT / "runs" / "traffic_v1" / "weights" / "best.pt"
DEMO_VIDEO = ROOT / "data" / "unseen_test.mp4"

tab1, tab2, tab3 = st.tabs(["Live Video Tracking", "Data QA & Split", "Model Metrics & v2 Plan"])

with tab1:
    col_a, col_b = st.columns([2, 1])
    with col_a:
        uploaded = st.file_uploader(
            "Upload an unseen CCTV clip (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
        )
    with col_b:
        conf = st.slider("Confidence Threshold", 0.15, 0.75, 0.35, 0.05)
        demo_available = DEMO_VIDEO.exists()
        use_demo = st.checkbox(
            "Use built-in unseen_test.mp4",
            value=(uploaded is None and demo_available),
            disabled=not demo_available,
        )
        if not demo_available and uploaded is None:
            st.info("Sample clip `data/unseen_test.mp4` is gitignored; upload a `.mp4/.avi/.mov` clip to run.")

    run_btn = st.button("Run Detection & Tracking", type="primary")

    if run_btn:
        if not WEIGHTS_PATH.exists():
            st.error(
                f"Missing model weights at `{WEIGHTS_PATH.relative_to(ROOT)}`. "
                "Place trained `best.pt` there or train with `configs/training.yaml`."
            )
        else:
            if uploaded is not None:
                tmp_in = Path(tempfile.mkdtemp()) / uploaded.name
                tmp_in.write_bytes(uploaded.read())
                source_path = tmp_in
            elif use_demo and demo_available:
                source_path = DEMO_VIDEO
            else:
                st.warning("Please upload a video or enable `unseen_test.mp4`.")
                st.stop()

            with st.spinner("Running YOLO11n tracking..."):
                out_path = ROOT / "runs" / "streamlit_tracked.mp4"
                final_vid, summary_df, tracks_df, samples = track_video(
                    source_path, WEIGHTS_PATH, out_path, conf=conf
                )

            st.success("Tracking complete!")
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Unique Tracked Vehicles",
                int(summary_df["unique_tracked_objects"].sum()) if not summary_df.empty else 0,
            )
            m2.metric(
                "Total Frame Detections",
                int(summary_df["total_frame_detections"].sum()) if not summary_df.empty else 0,
            )
            m3.metric("Classes Detected", len(summary_df))

            st.video(str(final_vid))

            if samples:
                st.subheader("Sample Annotated Frames")
                st.image(samples, width=350)

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Unique Vehicles vs Frame Detections")
                st.dataframe(summary_df, width="stretch")
                if not summary_df.empty:
                    st.bar_chart(summary_df.set_index("class")["unique_tracked_objects"])
                    st.download_button(
                        "Download Summary CSV",
                        summary_df.to_csv(index=False).encode("utf-8"),
                        "visionforge_summary.csv",
                        "text/csv",
                    )

            with c2:
                st.subheader("Track ID Log")
                st.dataframe(tracks_df, width="stretch")
                if not tracks_df.empty:
                    st.download_button(
                        "Download Detailed Tracks CSV",
                        tracks_df.to_csv(index=False).encode("utf-8"),
                        "visionforge_tracks.csv",
                        "text/csv",
                    )

with tab2:
    inv_csv = ROOT / "reports" / "video_inventory.csv"
    split_csv = ROOT / "reports" / "split_distribution.csv"
    qa_csv = ROOT / "reports" / "qa_report.csv"

    inv_df = pd.read_csv(inv_csv) if inv_csv.exists() and inv_csv.stat().st_size > 0 else pd.DataFrame()
    split_df = pd.read_csv(split_csv) if split_csv.exists() and split_csv.stat().st_size > 0 else pd.DataFrame()
    qa_df = pd.read_csv(qa_csv) if qa_csv.exists() and qa_csv.stat().st_size > 0 else pd.DataFrame()

    k1, k2, k3 = st.columns(3)
    k1.metric("Ingested Clips", len(inv_df))
    k2.metric("QA-Verified Frames", int(split_df["frames"].sum()) if not split_df.empty and "frames" in split_df else 0)
    k3.metric("Logged QA Errors", len(qa_df))

    st.subheader("Video Ingestion Inventory")
    if not inv_df.empty:
        st.dataframe(inv_df, width="stretch")

    st.subheader("Leak-Free Dataset Split Distribution")
    if not split_df.empty:
        st.dataframe(split_df, width="stretch")

    st.subheader("Automated QA Report (0 Errors = Clean)")
    if qa_df.empty:
        st.success("0 QA errors logged — all schema, class ID, and coordinate bounds checks passed.")
    else:
        st.dataframe(qa_df, width="stretch")

with tab3:
    res_img = ROOT / "assets" / "results.png"
    cm_img = ROOT / "assets" / "confusion_matrix.png"
    eval_md = ROOT / "reports" / "model_eval_summary.md"

    c1, c2 = st.columns(2)
    with c1:
        if res_img.exists():
            st.image(str(res_img), caption="Training & Validation Curves (results.png)", width="stretch")
    with c2:
        if cm_img.exists():
            st.image(str(cm_img), caption="Held-Out Test Confusion Matrix (confusion_matrix.png)", width="stretch")

    if eval_md.exists():
        st.markdown(eval_md.read_text(encoding="utf-8"))
