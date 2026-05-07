import argparse
import numpy as np
from pathlib import Path
import torch

from emg2pose.data import Emg2PoseSessionData
from emg2pose.utils import downsample, generate_hydra_config_from_overrides
import emg2pose.visualization as visualization
from emg2pose.lightning import Emg2PoseModule


def parse_args():
    parser = argparse.ArgumentParser(description="Render one emg2pose session")
    parser.add_argument(
        "--num-frames",
        type=int,
        default=250,
        help="Number of 30 Hz frames to render for gt/pred",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=8,
        help="Parallel workers for frame rendering",
    )
    parser.add_argument(
        "--camera-preset",
        choices=["ego", "side"],
        default="ego",
        help="Base camera preset to use",
    )
    parser.add_argument("--camera-eye-x", type=float, default=None)
    parser.add_argument("--camera-eye-y", type=float, default=None)
    parser.add_argument("--camera-eye-z", type=float, default=None)
    parser.add_argument("--camera-center-x", type=float, default=None)
    parser.add_argument("--camera-center-y", type=float, default=None)
    parser.add_argument("--camera-center-z", type=float, default=None)
    parser.add_argument("--camera-up-x", type=float, default=None)
    parser.add_argument("--camera-up-y", type=float, default=None)
    parser.add_argument("--camera-up-z", type=float, default=None)
    return parser.parse_args()


def build_camera(args):
    if args.camera_preset == "side":
        camera = dict(visualization.CAMERA_SIDE)
    else:
        camera = dict(visualization.CAMERA_EGO)
    # merge per-axis overrides with preset values so unspecified axes keep their preset
    eye = camera.get("eye", {})
    eye_x = args.camera_eye_x if args.camera_eye_x is not None else eye.get("x")
    eye_y = args.camera_eye_y if args.camera_eye_y is not None else eye.get("y")
    eye_z = args.camera_eye_z if args.camera_eye_z is not None else eye.get("z")
    camera["eye"] = dict(x=eye_x, y=eye_y, z=eye_z)

    center = camera.get("center", {})
    center_x = (
        args.camera_center_x if args.camera_center_x is not None else center.get("x")
    )
    center_y = (
        args.camera_center_y if args.camera_center_y is not None else center.get("y")
    )
    center_z = (
        args.camera_center_z if args.camera_center_z is not None else center.get("z")
    )
    camera["center"] = dict(x=center_x, y=center_y, z=center_z)

    up = camera.get("up", {})
    up_x = args.camera_up_x if args.camera_up_x is not None else up.get("x")
    up_y = args.camera_up_y if args.camera_up_y is not None else up.get("y")
    up_z = args.camera_up_z if args.camera_up_z is not None else up.get("z")
    camera["up"] = dict(x=up_x, y=up_y, z=up_z)

    return camera

# ---- EDIT THESE 3 LINES ----
DATA_DIR = Path("/work/users/a/n/aneall/projects/emg2poserepo/emg2pose_data")
CKPT = "/work/users/a/n/aneall/projects/emg2poserepo/checkpoints/tracking_vemg2pose.ckpt"
FILENAME = "2022-04-12-1649750400-19a77-cv-emg-pose-demonstration@2-recording-18_left"
# ----------------------------

h5_path = DATA_DIR / (FILENAME + ".hdf5" if not str(FILENAME).endswith(".hdf5") else FILENAME)
assert h5_path.exists(), f"Missing file: {h5_path}"
args = parse_args()
camera = build_camera(args)

# Build config the same way as the repo does
config = generate_hydra_config_from_overrides(
    overrides=[
        "experiment=tracking_vemg2pose",
        f"checkpoint={CKPT}",
        f"data_location={DATA_DIR}",
    ]
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
print("Camera:", camera)

module = Emg2PoseModule.load_from_checkpoint(
    config.checkpoint,
    network=config.network,
    optimizer=config.optimizer,
    lr_scheduler=config.lr_scheduler,
).to(device)
module.eval()

data = Emg2PoseSessionData(hdf5_path=str(h5_path))

# Window: 10k samples @ 2kHz = 5 seconds
start_idx = 0
stop_idx = 10_000

session_window = data[start_idx:stop_idx]
no_ik_failure_window = data.no_ik_failure[start_idx:stop_idx]

batch = {
    "emg": torch.tensor([session_window["emg"].T], dtype=torch.float32, device=device),            # BCT
    "joint_angles": torch.tensor([session_window["joint_angles"].T], dtype=torch.float32, device=device),  # BCT
    "no_ik_failure": torch.tensor([no_ik_failure_window], dtype=torch.float32, device=device),     # BT
}

with torch.no_grad():
    preds, joint_angles, no_ik_failure = module.forward(batch)

preds = preds[0].T.detach().cpu().numpy()         # (T, C)
joint_angles = joint_angles[0].T.detach().cpu().numpy()

# Downsample to 30 Hz for visualization
preds_30 = downsample(preds, native_fs=2000, target_fs=30)
gt_30 = downsample(joint_angles, native_fs=2000, target_fs=30)
num_frames = min(args.num_frames, len(preds_30), len(gt_30))

# Unique output directory for this session
out_dir = Path("results/render_one_session") / FILENAME.replace("/", "__")
out_dir.mkdir(parents=True, exist_ok=True)

np.save(out_dir / "preds_30hz.npy", preds_30)
np.save(out_dir / "gt_30hz.npy", gt_30)
print("Wrote:", out_dir / "preds_30hz.npy")
print("Wrote:", out_dir / "gt_30hz.npy")

# Render frames (plotly/kaleido under the hood)
frames_pred = visualization.joint_angles_to_frames_parallel(
    preds_30[:num_frames], color="lightpink", n_jobs=args.n_jobs, camera=camera
)
frames_gt = visualization.joint_angles_to_frames_parallel(
    gt_30[:num_frames], color="gray", n_jobs=args.n_jobs, camera=camera
)
frames_pred = visualization.remove_alpha_channel(frames_pred)
frames_gt = visualization.remove_alpha_channel(frames_gt)

# Try mp4
try:
    import mediapy
    mediapy.write_video(out_dir / "pred.mp4", frames_pred, fps=30)
    mediapy.write_video(out_dir / "gt.mp4", frames_gt, fps=30)
    print("Wrote:", out_dir / "pred.mp4")
    print("Wrote:", out_dir / "gt.mp4")
except Exception as e:
    print("Could not write mp4. (Often ffmpeg/kaleido/mediapy on clusters.)")
    print("Error:", e)

print("Done. Outputs in", out_dir)