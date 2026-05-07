import argparse
import numpy as np
from pathlib import Path
import torch

from emg2pose.data import Emg2PoseSessionData
from emg2pose.utils import downsample, generate_hydra_config_from_overrides
import emg2pose.visualization as vis
from emg2pose.lightning import Emg2PoseModule

import subprocess
from PIL import Image

DATA_DIR = Path("/work/users/a/n/aneall/projects/emg2poserepo/emg2pose_data")
CKPT = "/work/users/a/n/aneall/projects/emg2poserepo/checkpoints/tracking_vemg2pose.ckpt"

LEFT_FILENAME  = "2022-04-12-1649750400-19a77-cv-emg-pose-demonstration@2-recording-18_left"
RIGHT_FILENAME = "2022-04-12-1649750400-19a77-cv-emg-pose-demonstration@2-recording-18_right"

start_idx = 0
stop_idx = 10_000      # 5 seconds at 2kHz
max_frames = 30       # 250 @30fps ~8.3s


def parse_args():
    parser = argparse.ArgumentParser(description="Render both hands with configurable world-frame transforms")
    parser.add_argument("--max-frames", type=int, default=max_frames)
    parser.add_argument("--output-subdir", type=str, default=None, help="Custom output subdirectory name (default: sessionname__sessionname)")
    parser.add_argument("--camera-preset", choices=["ego", "side", "overhead"], default="overhead")
    parser.add_argument("--camera-eye-x", type=float, default=None)
    parser.add_argument("--camera-eye-y", type=float, default=None)
    parser.add_argument("--camera-eye-z", type=float, default=None)
    parser.add_argument("--camera-center-x", type=float, default=None)
    parser.add_argument("--camera-center-y", type=float, default=None)
    parser.add_argument("--camera-center-z", type=float, default=None)
    parser.add_argument("--camera-up-x", type=float, default=None)
    parser.add_argument("--camera-up-y", type=float, default=None)
    parser.add_argument("--camera-up-z", type=float, default=None)

    parser.add_argument("--left-tx", type=float, default=-60.0)
    parser.add_argument("--left-ty", type=float, default=0.0)
    parser.add_argument("--left-tz", type=float, default=0.0)
    parser.add_argument("--right-tx", type=float, default=60.0)
    parser.add_argument("--right-ty", type=float, default=0.0)
    parser.add_argument("--right-tz", type=float, default=0.0)

    parser.add_argument("--left-rx", type=float, default=0.0, help="Left hand world rotation degrees around x")
    parser.add_argument("--left-ry", type=float, default=0.0, help="Left hand world rotation degrees around y")
    parser.add_argument("--left-rz", type=float, default=0.0, help="Left hand world rotation degrees around z")
    parser.add_argument("--right-rx", type=float, default=0.0, help="Right hand world rotation degrees around x")
    parser.add_argument("--right-ry", type=float, default=0.0, help="Right hand world rotation degrees around y")
    parser.add_argument("--right-rz", type=float, default=0.0, help="Right hand world rotation degrees around z")

    parser.add_argument("--no-world-frame", action="store_true", help="Disable rigid world-frame transforms and use legacy offsets")
    return parser.parse_args()


def choose_camera(preset: str):
    if preset == "side":
        return vis.CAMERA_SIDE
    if preset == "overhead":
        return vis.CAMERA_OVERHEAD_EGO
    return vis.CAMERA_EGO


def apply_camera_overrides(camera, args):
    camera = dict(camera)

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


def make_world_transform(rx_deg, ry_deg, rz_deg, tx, ty, tz):
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    rot = rot_z @ rot_y @ rot_x

    tf = np.eye(4, dtype=np.float32)
    tf[:3, :3] = rot
    tf[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
    return tf

def apply_ranges(fig, xrange0, yrange0, zrange0):
    fig.update_layout(
        scene=dict(
            xaxis=dict(range=list(xrange0)),
            yaxis=dict(range=list(yrange0)),
            zaxis=dict(range=list(zrange0)),
        )
    )
    return fig

def dump_pngs(frames_rgba: np.ndarray, out_dir: Path, subdir: str) -> Path:
    """
    frames_rgba: (T,H,W,4) uint8 or (T,H,W,3)
    """
    png_dir = out_dir / subdir
    png_dir.mkdir(parents=True, exist_ok=True)

    for i, fr in enumerate(frames_rgba):
        fr = fr[..., :3].astype("uint8")  # drop alpha
        Image.fromarray(fr).save(png_dir / f"frame_{i:04d}.png")
    return png_dir

def encode_mp4_from_pngs(png_dir: Path, out_mp4: Path, fps: int = 30):
    """
    Produces a VS Code / browser friendly mp4.
    """
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(png_dir / "frame_%04d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        # optional: make sure dimensions are even (some players require it)
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)

def load_session(filename: str) -> Emg2PoseSessionData:
    h5_path = DATA_DIR / (filename + ".hdf5")
    assert h5_path.exists(), f"Missing file: {h5_path}"
    return Emg2PoseSessionData(hdf5_path=str(h5_path))

def predict_30hz(data: Emg2PoseSessionData, module, device):
    win = data[start_idx:stop_idx]
    no_ik = data.no_ik_failure[start_idx:stop_idx]

    batch = {
        "emg": torch.from_numpy(win["emg"].T[None, ...]).float().to(device),
        "joint_angles": torch.from_numpy(win["joint_angles"].T[None, ...]).float().to(device),
        "no_ik_failure": torch.tensor([no_ik], dtype=torch.float32, device=device),
    }

    with torch.no_grad():
        preds, joint_angles, _ = module.forward(batch)

    preds = preds[0].T.detach().cpu().numpy()
    gt = joint_angles[0].T.detach().cpu().numpy()

    preds_30 = downsample(preds, native_fs=2000, target_fs=30)
    gt_30 = downsample(gt, native_fs=2000, target_fs=30)
    return preds_30, gt_30

def main():
    args = parse_args()

    config = generate_hydra_config_from_overrides(
        overrides=[
            "experiment=tracking_vemg2pose",
            f"checkpoint={CKPT}",
            f"data_location={DATA_DIR}",
        ]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    module = Emg2PoseModule.load_from_checkpoint(
        config.checkpoint,
        network=config.network,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
    ).to(device)
    module.eval()

    dataL = load_session(LEFT_FILENAME)
    dataR = load_session(RIGHT_FILENAME)

    predL, gtL = predict_30hz(dataL, module, device)
    predR, gtR = predict_30hz(dataR, module, device)

    T = min(len(gtL), len(gtR), args.max_frames)

    camera = choose_camera(args.camera_preset)
    camera = apply_camera_overrides(camera, args)
    print("Camera:", camera)

    left_tf = make_world_transform(
        args.left_rx, args.left_ry, args.left_rz, args.left_tx, args.left_ty, args.left_tz
    )
    right_tf = make_world_transform(
        args.right_rx, args.right_ry, args.right_rz, args.right_tx, args.right_ty, args.right_tz
    )

    if args.output_subdir:
        out_dir = Path("results/render_both_hands_ego") / args.output_subdir
    else:
        out_dir = Path("results/render_both_hands_ego") / f"{LEFT_FILENAME}__{RIGHT_FILENAME}"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_gt = []
    frames_pred = []

    # Build ONE figure just to get stable ranges
    fig0 = vis.plot_both_hands_mesh(
        gtL[0], gtR[0],
        left_color="gray", right_color="gray",
        flip_left=True, flip_right=False,
        left_offset=(args.left_tx, args.left_ty, args.left_tz),
        right_offset=(args.right_tx, args.right_ty, args.right_tz),
        left_rotation_deg=(args.left_rx, args.left_ry, args.left_rz),
        right_rotation_deg=(args.right_rx, args.right_ry, args.right_rz),
        left_world_transform=None if args.no_world_frame else left_tf,
        right_world_transform=None if args.no_world_frame else right_tf,
        auto_range=True,
        camera=camera,
    )

    xrange0 = fig0.layout.scene.xaxis.range
    yrange0 = fig0.layout.scene.yaxis.range
    zrange0 = fig0.layout.scene.zaxis.range
    assert xrange0 and yrange0 and zrange0, "Could not read initial axis ranges from fig0"

    for t in range(T):
        if t % 5 == 0:
            print(f"Rendering frame {t}/{T}", flush=True)

        fig_gt = vis.plot_both_hands_mesh(
            gtL[t], gtR[t],
            left_color="gray", right_color="gray",
            flip_left=True, flip_right=False,
            left_offset=(args.left_tx, args.left_ty, args.left_tz),
            right_offset=(args.right_tx, args.right_ty, args.right_tz),
            left_rotation_deg=(args.left_rx, args.left_ry, args.left_rz),
            right_rotation_deg=(args.right_rx, args.right_ry, args.right_rz),
            left_world_transform=None if args.no_world_frame else left_tf,
            right_world_transform=None if args.no_world_frame else right_tf,
            auto_range=False,
            camera=camera,
        )
        fig_gt = apply_ranges(fig_gt, xrange0, yrange0, zrange0)

        fig_pred = vis.plot_both_hands_mesh(
            predL[t], predR[t],
            left_color="lightpink", right_color="lightblue",
            flip_left=True, flip_right=False,
            left_offset=(args.left_tx, args.left_ty, args.left_tz),
            right_offset=(args.right_tx, args.right_ty, args.right_tz),
            left_rotation_deg=(args.left_rx, args.left_ry, args.left_rz),
            right_rotation_deg=(args.right_rx, args.right_ry, args.right_rz),
            left_world_transform=None if args.no_world_frame else left_tf,
            right_world_transform=None if args.no_world_frame else right_tf,
            auto_range=False,
            camera=camera,
        )
        fig_pred = apply_ranges(fig_pred, xrange0, yrange0, zrange0)

        frames_gt.append(vis.fig_to_array(fig_gt))
        frames_pred.append(vis.fig_to_array(fig_pred))

    frames_gt = np.stack(frames_gt, axis=0)
    frames_pred = np.stack(frames_pred, axis=0)

    '''
    try:
        import mediapy
        mediapy.write_video(out_dir / "gt_both.mp4", frames_gt, fps=30)
        mediapy.write_video(out_dir / "pred_both.mp4", frames_pred, fps=30)
        print("Wrote:", out_dir / "gt_both.mp4")
        print("Wrote:", out_dir / "pred_both.mp4")
    except Exception as e:
        print("Could not write mp4:", e)
        np.save(out_dir / "gt_frames.npy", frames_gt)
        np.save(out_dir / "pred_frames.npy", frames_pred)
        print("Saved .npy frames instead.")
    '''

    # Save npys (nice for debugging / later)
    np.save(out_dir / "gt_frames.npy", frames_gt)
    np.save(out_dir / "pred_frames.npy", frames_pred)

    # Always write pngs + mp4 using ffmpeg
    gt_png = dump_pngs(frames_gt, out_dir, "gt_png")
    pred_png = dump_pngs(frames_pred, out_dir, "pred_png")

    encode_mp4_from_pngs(gt_png, out_dir / "gt_both_ego.mp4", fps=30)
    encode_mp4_from_pngs(pred_png, out_dir / "pred_both_ego.mp4", fps=30)

    print("Wrote:", out_dir / "gt_both_ego.mp4")
    print("Wrote:", out_dir / "pred_both_ego.mp4")


    print("Done:", out_dir)

if __name__ == "__main__":
    main()