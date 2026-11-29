"""Interactive gallery of the saved CSC 8830 Assignment 6 results."""

import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg
import pandas as pd
import streamlit as st
from PIL import Image

from optical_flow import process_video

ROOT = Path(__file__).resolve().parent
VIDEOS = {"Video 1": "video1", "Video 2": "video2"}
SECTIONS = ("Dense optical flow", "Feature tracking", "Planar reconstruction")
MIME = {".mp4": "video/mp4", ".png": "image/png", ".csv": "text/csv"}

st.set_page_config(page_title="CSC 8830 | Assignment 6", page_icon="🎥", layout="wide")


def asset(relative_path):
    path = ROOT / relative_path
    if not path.is_file() or path.stat().st_size == 0:
        st.warning(f"Assignment asset unavailable: `{relative_path}`")
        return None
    return path


def download(path, label):
    st.download_button(
        label, path.read_bytes, file_name=path.name, mime=MIME[path.suffix],
        key=str(path.relative_to(ROOT)), on_click="ignore",
    )


@st.cache_data(max_entries=12, show_spinner=False)
def preview(path, modified):
    """Cache compact previews while keeping the full-resolution download."""
    with Image.open(path) as image:
        image.thumbnail((1600, 1400))
        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=90)
        return buffer.getvalue()


def show_image(relative_path, caption, download_label=None, *, compact=False):
    path = asset(relative_path)
    if path is None:
        return
    try:
        data = preview(path, path.stat().st_mtime_ns) if compact else str(path)
        st.image(data, caption=caption, width="stretch")
    except (OSError, ValueError):
        st.error(f"Could not display `{relative_path}`.")
    if download_label:
        download(path, download_label)


def read_table(relative_path, label, required=()):
    path = asset(relative_path)
    if path is None:
        return None
    try:
        table = pd.read_csv(path)
        if table.empty or not set(required).issubset(table.columns):
            st.error(f"`{relative_path}` has no data or is missing required columns.")
            return None
    except (OSError, ValueError):
        st.error(f"Could not read `{relative_path}` as a CSV.")
        return None
    download(path, label)
    return table


def ffmpeg(source, target, *options):
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
         "-threads", "2", "-i", str(source), "-map", "0:v:0", "-an", *options,
         "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)],
        check=True, timeout=40, capture_output=True,
    )


def uploaded_flow(upload):
    with TemporaryDirectory(prefix="assignment6-flow-") as directory:
        workspace = Path(directory)
        source, clip = workspace / "upload.mp4", workspace / "clip.mp4"
        source.write_bytes(upload.getbuffer())
        ffmpeg(
            source, clip, "-t", "8", "-vf",
            "fps=15,scale=640:480:force_original_aspect_ratio=decrease:force_divisible_by=2",
        )
        process_video(clip, display=False, output_dir=workspace)
        result = workspace / "optical_flow.mp4"
        ffmpeg(workspace / "clip_optical_flow.mp4", result)
        return result.read_bytes()


def upload_demo():
    with st.expander("Try Farneback on your own clip"):
        st.caption("MP4 up to 12 MB. The app processes the first 8 seconds at 15 FPS, "
                   "fitted within 640 × 480 pixels, and produces a video without audio.")
        upload = st.file_uploader(
            "Choose a short MP4", type=["mp4"], max_upload_size=12,
            on_change=lambda: st.session_state.pop("uploaded_flow", None),
        )
        if st.button("Run optical flow", disabled=upload is None, type="primary"):
            st.session_state.pop("uploaded_flow", None)
            with st.spinner("Estimating motion and encoding the comparison…"):
                try:
                    st.session_state.uploaded_flow = uploaded_flow(upload)
                except subprocess.TimeoutExpired:
                    st.error("Video preparation timed out. Try a smaller or lower-resolution clip.")
                except (OSError, subprocess.CalledProcessError, ValueError, cv2.error):
                    st.error("Could not process this MP4. Try a clip with at least two readable frames.")
        if upload is not None and (video := st.session_state.get("uploaded_flow")):
            st.video(video)
            st.download_button("Download your comparison MP4", video, "optical_flow.mp4",
                               "video/mp4", on_click="ignore")


def dense_flow():
    st.header("Dense optical flow")
    st.write("Farneback estimates a motion vector at every pixel between consecutive frames. "
             "Hue represents direction in image coordinates. Red corresponds to rightward motion "
             "and cyan to leftward motion. Brightness shows relative magnitude within each frame, "
             "and black indicates negligible motion.")
    name = VIDEOS[st.radio("Select input video", VIDEOS, horizontal=True, key="flow_video")]
    source, comparison = st.columns(2)
    with source:
        st.subheader("Original input")
        if path := asset(f"videos/{name}.mp4"):
            st.video(str(path))
    with comparison:
        st.subheader("Saved Farneback comparison")
        if path := asset(f"web_media/{name}_optical_flow.mp4"):
            st.video(str(path))
            download(path, "Download comparison MP4")
        st.caption("Original image on the left and HSV flow on the right. Playback uses an "
                   "H.264 copy of the full-length saved assignment result.")
    st.subheader("Saved flow frames")
    for number, (column, seconds) in enumerate(zip(st.columns(3), (10, 20, 30)), 1):
        with column:
            show_image(f"results/{name}_flow_frame_{number:02}.png", f"Approximately {seconds} s",
                       f"Download {seconds} s PNG")
    upload_demo()


def show_motion_vectors(name, tracks):
    path = ROOT / "frames" / f"{name}_frame_a.png"
    if not path.is_file():
        return
    frame = cv2.imread(str(path))
    if frame is None:
        return
    scale = 10
    for track in tracks.itertuples(index=False):
        start = (round(track.x_frame1), round(track.y_frame1))
        end = (round(track.x_frame1 + scale * track.dx),
               round(track.y_frame1 + scale * track.dy))
        cv2.arrowedLine(frame, start, end, (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(frame, start, 3, (0, 255, 0), -1, cv2.LINE_AA)
        label = (start[0] + 5, max(13, start[1] - 5))
        for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(frame, str(track.point_id), label, cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, thickness, cv2.LINE_AA)
    st.image(frame, channels="BGR", width="stretch",
             caption=f"Frame A with the first 10 motion vectors. Arrow lengths are magnified {scale}×.")


def feature_tracking():
    st.header("Feature tracking")
    st.write("Pyramidal Lucas–Kanade follows detected corners across consecutive frames. "
             "Green markers show the starting locations, red markers show the tracked locations, "
             "and lines connect corresponding points.")
    name = VIDEOS[st.radio("Select input video", VIDEOS, horizontal=True, key="tracking_video")]
    st.subheader("Original frames")
    for column, suffix in zip(st.columns(2), ("a", "b")):
        with column:
            show_image(f"frames/{name}_frame_{suffix}.png", f"Frame {suffix.upper()}")
    st.subheader("Saved tracking overlay")
    show_image(f"results/{name}_tracking_validation.png", "Frame A → Frame B",
               "Download tracking overlay PNG")
    st.subheader("Measured displacement")
    motion = ["dx", "dy", "motion_magnitude"]
    table = read_table(f"results/{name}_tracking_points.csv", "Download tracking CSV",
                       ["point_id", "x_frame1", "y_frame1", *motion])
    if table is not None:
        magnitude = table["motion_magnitude"]
        for column, (label, value) in zip(st.columns(4), [
            ("Successfully tracked", str(len(table))),
            ("Mean displacement", f"{magnitude.mean():.3f} px"),
            ("Median displacement", f"{magnitude.median():.3f} px"),
            ("Maximum displacement", f"{magnitude.max():.3f} px"),
        ]):
            column.metric(label, value)
        st.caption("Displacements are in pixels per frame pair. Positive dx points right and "
                   "positive dy points down. Magnitude is the length of the displacement vector.")
        st.dataframe(table[motion].agg(["min", "mean", "median", "max"]), width="stretch")
        st.subheader("First 10 tracked points")
        first_tracks = table.head(10)
        st.dataframe(first_tracks, hide_index=True, width="stretch")
        if st.toggle("Show first 10 motion vectors on frame A"):
            show_motion_vectors(name, first_tracks)
        with st.expander("All tracked points"):
            st.dataframe(table, hide_index=True, width="stretch")

    with st.expander("Independent tracking cross-check"):
        st.caption("Normalized patch correlation provides a separate estimate at integer-pixel "
                   "locations. The CSV flags ambiguous matches.")
        checks = read_table(f"results/{name}_independent_tracking_validation.csv",
                            "Download independent tracking CSV")
        if checks is not None:
            st.dataframe(checks, hide_index=True, width="stretch")


def planar_results():
    st.header("Planar reconstruction")
    st.write("A planar homography maps image coordinates on the flat book cover from views 2–4 "
             "into the coordinate system of view 1. Each 3 × 3 transformation uses four matching "
             "cover corners. The result is a 2D boundary projected into the reference photograph.")
    st.subheader("Original book photographs")
    for number, column in enumerate(st.columns(4), 1):
        with column:
            show_image(f"sfm_images/view{number}.png",
                       "View 1 · reference" if number == 1 else f"View {number}", compact=True)
    st.subheader("Saved boundary and reference overlay")
    boundary, corners = st.columns(2)
    with boundary:
        show_image("results/sfm_reconstructed_boundary.png", "Projected boundaries in view 1",
                   "Download reconstructed boundary PNG", compact=True)
    with corners:
        show_image("results/sfm_reference_points.png", "Four fitting corners in view 1",
                   "Download reference corners PNG", compact=True)

    st.subheader("Homography comparison")
    st.write("Reprojection error is the Euclidean distance to the matching point in view 1. "
             "The four fitting corners measure mapping consistency. Three separately selected "
             "interior points per source view measure independent validation error.")
    view = st.selectbox("Source view for comparison", ["All source views", "View 2", "View 3", "View 4"])
    for filename, label in (
        ("sfm_reprojection_results.csv", "Fitting corner reprojection"),
        ("sfm_validation_results.csv", "Independent validation"),
    ):
        st.markdown(f"**{label}**")
        table = read_table(f"results/{filename}", f"Download {label.lower()} CSV",
                           ["view", "reprojection_error"])
        if table is None:
            continue
        if view != "All source views":
            table = table[table["view"] == view.lower().replace(" ", "")]
        if table.empty:
            st.info("No saved measurements for the selected view.")
            continue
        errors = table["reprojection_error"]
        mean, maximum = st.columns(2)
        mean.metric("Mean error", f"{errors.mean():.6g} px")
        maximum.metric("Maximum error", f"{errors.max():.6g} px")
        if view == "All source views":
            summary = table.groupby("view")["reprojection_error"].agg(["count", "mean", "max"])
            st.dataframe(summary.rename(columns={"mean": "Mean error (px)", "max": "Max error (px)"}),
                         width="stretch")
        st.dataframe(table, hide_index=True, width="stretch")

    with st.expander("Original four-point selections"):
        st.caption("The saved click order follows the same physical corners in every view: "
                   "top-left, top-right, bottom-right, bottom-left.")
        table = read_table("results/sfm_clicked_points.csv", "Download clicked corners CSV")
        if table is not None:
            st.dataframe(table, hide_index=True, width="stretch")


st.title("CSC 8830 | Assignment 6")
st.markdown("### Optical Flow, Feature Tracking & Planar Reconstruction")
st.caption("Harshit Jain · Computer Vision")
section = st.segmented_control("Assignment section", SECTIONS, default=SECTIONS[0],
                               required=True, label_visibility="collapsed")
st.divider()
with st.spinner("Loading saved assignment outputs…"):
    if section == SECTIONS[0]:
        dense_flow()
    elif section == SECTIONS[1]:
        feature_tracking()
    elif section == SECTIONS[2]:
        planar_results()
