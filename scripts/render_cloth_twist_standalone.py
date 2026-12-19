"""Standalone two-view (front + oblique) renderer for record_cloth_twist_model.py recordings."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("WP_VBD_NEWTON_ROOT", str(ROOT / ".local/newton_pinned_25298"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=2, help="Render every Nth recorded frame for crisp playback")
    args = parser.parse_args()

    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        PYGLET_HEADLESS="1",
        EGL_PLATFORM="surfaceless",
        LIBGL_ALWAYS_SOFTWARE="1",
        MESA_LOADER_DRIVER_OVERRIDE="llvmpipe",
        __GLX_VENDOR_LIBRARY_NAME="mesa",
        LP_NUM_THREADS="2",
    )
    import imageio_ffmpeg
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    import warp as wp
    from wp_vbd.newton_source import activate_newton_source
    from wp_vbd.cloth_appearance import fabric_texture, vertex_normals

    activate_newton_source()
    import newton
    import newton.viewer
    from wp_vbd.official import make_example

    torch.set_num_threads(1)
    wp.init()
    wp.set_device("cpu")

    record = json.loads((args.recording / "recording.json").read_text())
    with np.load(args.recording / "static.npz") as st:
        rest = st["rest"]
        faces = st["faces"]
    model = np.load(args.recording / "particle_position.npy", mmap_mode="r")[: record["frames"] + 1]
    times = np.arange(len(model)) * float(record.get("frame_dt", 1.0 / 60.0))

    example, _, _ = make_example(
        "cloth.example_cloth_twist",
        reference=False,
        preserve_defaults=True,
        viewer=newton.viewer.ViewerNull(num_frames=1),
    )
    viewer = newton.viewer.ViewerGL(
        width=944, height=748, vsync=False, headless=True,
        enable_cuda_interop=newton.viewer.ViewerGL.CudaInterop.NONE,
    )
    viewer.set_model(example.model)
    viewer.show_ui = False
    viewer.show_triangles = False
    viewer.show_particles = False
    viewer.renderer.draw_sky = False
    viewer.renderer.draw_fps = False
    viewer.renderer.draw_edges = False
    viewer.renderer.background_color = (0.90, 0.93, 0.97)
    viewer.renderer.sky_upper = viewer.renderer.background_color
    if hasattr(viewer.renderer, "draw_grid"):
        viewer.renderer.draw_grid = False
    viewer.renderer.spotlight_enabled = False

    count = len(rest)
    mesh = wp.empty(count, dtype=wp.vec3, device="cpu")
    normal = wp.empty_like(mesh)
    triangles = wp.array(faces.ravel(), dtype=wp.int32, device="cpu")
    coord = np.linspace(0.0, 1.0, round(count ** 0.5), dtype=np.float32)
    uv = wp.array(np.stack(np.meshgrid(coord, coord, indexing="ij"), axis=-1).reshape(-1, 2), dtype=wp.vec2, device="cpu")
    texture = fabric_texture()
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 25)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)

    def render_frame(idx: int) -> np.ndarray:
        pts = np.asarray(model[idx], dtype=np.float32)
        mesh.assign(pts)
        normal.assign(vertex_normals(pts, faces))
        canvas = Image.new("RGB", (1920, 900), (18, 28, 45))
        draw = ImageDraw.Draw(canvas)
        draw.text((18, 14), "07 Official Cloth Twist | Frozen v56 + Zero-Tuning Schur (s=1)", font=font, fill="white")
        for col, (cam, lbl) in enumerate((((2.25, 0.0, 0.0), "Front View"), ((2.0, 1.7, 0.9), "Oblique View"))):
            viewer.set_camera(wp.vec3(*cam))
            viewer.camera.look_at(np.zeros(3))
            viewer.begin_frame(float(times[idx]))
            viewer._log_mesh(
                "/official_cloth", mesh, triangles, normals=normal, uvs=uv,
                texture=texture, color=(1.0, 1.0, 1.0), roughness=0.95, metallic=0.0,
                reuse_texture=True, backface_culling=False,
            )
            viewer.end_frame()
            canvas.paste(Image.fromarray(viewer.get_frame(render_ui=False).numpy()[..., :3]), (8 + 960 * col, 95))
            draw.text((18 + 960 * col, 60), lbl, font=small, fill=(185, 215, 240))
        draw.text((18, 855), f"Physical time {times[idx]:.3f}s | {record['frames']} frames | status={record.get('status')}", font=small, fill=(230, 220, 200))
        return np.asarray(canvas)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    indices = list(range(0, len(model), max(1, args.stride)))
    if indices[-1] != len(model) - 1:
        indices.append(len(model) - 1)
    writer = None
    try:
        first = render_frame(indices[0])
        Image.fromarray(first).save(args.output.with_suffix(".poster.png"))
        writer = imageio_ffmpeg.write_frames(
            str(args.output), (1920, 900), fps=30, codec="libx264", quality=8,
            macro_block_size=2, output_params=["-movflags", "+faststart", "-preset", "fast", "-threads", "2"],
        )
        writer.send(None)
        for _ in range(15):
            writer.send(first)
        last = first
        for idx in indices:
            last = render_frame(idx)
            writer.send(last)
        for _ in range(30):
            writer.send(last)
        Image.fromarray(last).save(args.output.with_suffix(".final.png"))
    finally:
        if writer:
            writer.close()
        viewer.close()
    print(f"Rendered {args.output} ({len(indices) + 45} video frames)", flush=True)


if __name__ == "__main__":
    main()
