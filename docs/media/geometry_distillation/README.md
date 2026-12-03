# Geometry-augmented knowledge distillation | Pix2Point

A silent, 30-second Team 48 slide insert. Read [the storyboard](STORYBOARD.md) for timing and sources. The four scenes separate image-only teacher target construction, feature-distillation pretraining, supervised fine-tuning with normal targets, and student-only inference. This clip illustrates the method, not a measured performance gain.

## Render

Use Manim Community Edition (tested: 0.19.0, Python 3.11, Pillow 11.2.1, Cairo) and the Latin Modern Sans typeface. All room views and clouds are generated deterministically in the Python file; no data download or GPU is necessary. The initial view is a synthetic orthographic RGB rendering; the real method uses registered camera images. Colors in the final drawing illustrate four of the thirteen available semantic classes.

```bash
conda create -n pix2point-animation -c conda-forge python=3.11 manim=0.19.0 ffmpeg
conda activate pix2point-animation
python -m pip install Pillow==11.2.1
# If Latin Modern Sans is not installed, point to the original GUST font file:
export LMSANS_FONT=/absolute/path/to/lmsans10-regular.otf
python -m manim -ql --renderer=cairo geometry_distillation.py GeometryDistillation
python -m manim -r 1920,1080 --fps 30 --renderer=cairo geometry_distillation.py GeometryDistillation
```

[Latin Modern on CTAN](https://ctan.org/pkg/lm). Rendering stops if the font is unavailable rather than substituting another font. Omit the export when Latin Modern Sans is already installed. Only the optional font file is external to the animation. The original project's training dependencies are unchanged.

## Files

- `geometry_distillation.py`: reusable camera projection, synthetic room, descriptor, module, arrow and normal-axis components plus the timed scene.
- `geometry_distillation.mp4`: 1920 × 1080, H.264, 30 fps, no audio.
- `stills/`: four full-resolution PNGs sampled directly from the final MP4.
- `storyboard_contact.png`: readable contact sheet from the same four stills.

The per-point geometric target is estimated from local training-room XYZ; poor planar fits are masked. Opposite directions along an unoriented normal are equivalent. At test time neither this geometric supervision nor the 2D teacher is required. The repository's fine-tuning recipe and the Team48 deck, not architecture from other projects, determine these connections.
