# StereoPilot GUI
![preview](./preview.png)
A Windows desktop GUI for [StereoPilot](https://github.com/KlingTeam/StereoPilot) that converts ordinary 2D videos into stereoscopic 3D.

Pick a video, choose an output format (full/half side-by-side, top-bottom, or anaglyph), and convert. The program handles scene-cut detection, chunked processing for long videos, low-VRAM operation, and re-encoding with your original audio.
> **Note:** StereoPilot GUI is an unofficial, personal project. It is not affiliated with, endorsed by, or an official part of the StereoPilot project or its authors.

## StereoPilot_GUI Installation

1. Download `StereoPilot_Gui_installer.zip` from the [release page](https://github.com/wake-82/StereoPilot-GUI/releases/tag/v1.0).
2. Put the installer `.bat` and `run.bat` in an empty folder (e.g. `C:\StereoPilot`).
3. Run `StereoPilot-Install-Full.bat`. If it fails or the GPU isn't detected, use `StereoPilot-Install-Full_cuda12_8.bat` instead (for RTX 5000-series).
4. Start the program with `run.bat`.

## Options

### Input / Output

| Option | Description |
|---|---|
| **Input** | A single video file or a folder. If a folder is selected, every video file in it is converted one by one (sorted by name). Drag & drop is also supported. |
| **Output Folder** | Where the converted videos are saved. If left empty, `StereoPilot_out` is created next to the input. |

### Conversion Options

| Option | Default | Description |
|---|---|---|
| **Preset** | Default | **Default** restores the program defaults. **Original** restores StereoPilot's own defaults (Fps 16, Pad 16:9 off, Gamma off, Low-Res Composite off, Low-VRAM off, VRAM limit = No limit). **Custom** is only a status indicator that is selected automatically when your settings match neither preset. Input/output paths, start/end time and GPU are kept when a preset is applied. |
| **Prompt** | `A high quality video.` | Short English text prompt given to the model. It is used for every chunk. An empty field falls back to the default. |
| **Output Format** | Full SBS | Stereo layout of the result: Full SBS (side by side, 2x width), Half SBS (side by side, half width), Full TB (top/bottom, 2x height), Half TB (top/bottom, half height), Anaglyph (red-cyan, full color) or Anaglyph (red-cyan, half color). |
| **3D Strength** | 1.0 | Scales the left/right disparity (1.0–1.5). 1.0 is the model's original depth. Higher values strengthen the 3D effect, but occlusion edges may look unnatural above ~1.5x. |
| **Convergence** | 0.5 | Moves the zero-parallax plane (0.0–1.0). 0.5 keeps the model default. Toward 0.0 the scene moves toward the viewer; toward 1.0 it moves away. The shift is scaled automatically from the measured disparity range. |
| **GPU** | GPU with the most VRAM | The NVIDIA (CUDA) graphics card used for conversion. Only GPUs detected on your PC are listed. |
| **VRAM limit** | 14 | Maximum VRAM (GB) the AI process may use. Type your own value, or choose `No limit` (or 0) to use the full VRAM of the card. It also determines the maximum chunk length used by Auto chunking. |
| **Chunk (frames)** | Auto | Number of frames fed to the model at once. **Auto** chooses the chunk size for each clip from its frame count (minimum 81, rounded up to 4n+1) and splits clips that exceed the VRAM-based safe limit into equal chunks. A number (21–4093) is rounded down to 4n+1 and used for every clip. Larger values mean fewer chunk boundaries but much more VRAM and time. Scene cut On always uses Auto; typing a number turns Scene cut Off, and selecting Auto turns it back On. |
| **Scene cut threshold** | 50 | Sensitivity of TransNetV2 scene-cut detection (1–99). Lower = more cuts detected, higher = fewer. `Off` disables detection and processes the whole video as a single clip. Each scene is converted separately, which prevents depth from drifting across cuts. The TransNetV2 weights are downloaded automatically on first use. |
| **Scene merge target** (field next to Scene cut threshold) | 81 | Target clip length in frames (at the output FPS). Neighboring scenes are joined by length only, so each clip is as close to this value as possible. Used only when Scene cut is On. |
| **Gamma**  | On | Dark input can degrade the conversion (broken shapes, vertical streaks). When enabled, the dark tones of the model input are brightened before conversion, and the lift is undone on the converted right eye. The left eye is always the original video, so the final brightness is unchanged. It may improve the result only in some videos. |
| **Low-Res Composite** | On | On: the 480p model output is used only to estimate disparity, and the original/high-resolution left eye is warped into the right eye (occluded areas fall back to the model output). This gives a high-quality result and enables Output resolution, 3D Strength and Convergence. Off: plain 832x480 conversion without warping/compositing; Output is fixed to 832x480 and 3D Strength / Convergence are not applied. |
| **Low-VRAM** | On | On: the VAE runs in bf16, using about half the VAE memory (recommended for ~16 GB GPUs). Off: the VAE runs in fp32 as in the original StereoPilot (more VRAM, possibly slightly more accurate). |

### Encoding Options

| Option | Default | Description |
|---|---|---|
| **Output** | 832x480 | Output resolution (height) of each eye: 832x480, 720p, 1080p, or Original (source resolution). Available only when Low-Res Composite is on. |
| **Codec** | libx265 | Video encoder: `libx264`, `libx265`, `h264_nvenc` or `hevc_nvenc`. |
| **Preset** | ultrafast | Encoder speed/efficiency preset. Slower presets give smaller files at the same quality. NVENC codecs use `p1`–`p7`. |
| **Quality** | 16 | CRF (software encoders) or CQ (NVENC), 0–51. Lower = higher quality and larger files. |
| **Fps** | Original | Frame rate of the output. **Original** keeps the source frame rate (up to 60 fps). **16** uses the model's native 16 fps: fewer frames are converted so it is faster, but motion is less smooth. Selecting 16 turns Scene cut Off and locks it, because per-clip frame rounding would cause audio/video sync drift. |
| **Pad 16:9** | On | Adds black bars so that each eye is 16:9. Both eyes get the bars at the same position, so their disparity is 0. |
| **Sharpen** | Off | Applies a light unsharp mask (amount 0.5) to the final left/right images. Useful when the result looks slightly soft, especially at 480p. |

### Time Range

| Option | Description |
|---|---|
| **Start Time / End Time** | Convert only a part of the video (`HH:mm:ss`). Start time must be earlier than end time. |

> The original audio is kept in the output. Models run at 832x480; videos are converted in chunks (81 frames = about 5 s at 16 fps), so depth may shift slightly at chunk boundaries.

## Credits (Acknowledgements)

This project uses source code from [StereoPilot](https://github.com/KlingTeam/StereoPilot) (MIT License, Copyright (c) 2025 StereoPilot Team).<br>
This project uses source code from [Wan2.1](https://github.com/Wan-Video/Wan2.1) (Apache 2.0 License). It is bundled with StereoPilot and is also the base model (Wan2.1-T2V-1.3B: VAE and UMT5 text encoder).<br>
This project uses the structure of [TransNetV2](https://github.com/soCzech/TransNetV2) (MIT License, Copyright (c) 2020 Tomáš Souček) through a PyTorch port, and downloads the converted weights from [Sn4kehead/TransNetV2](https://huggingface.co/Sn4kehead/TransNetV2) on Hugging Face (Apache 2.0 as listed on the model card; upstream under MIT).<br>

See `THIRD_PARTY_LICENSES/` for the full license texts of the above.

Built with the help of:
- [PyTorch](https://pytorch.org/) — BSD-style license
- [PySide6](https://doc.qt.io/qtforpython/) — LGPLv3
- [OpenCV (opencv-python)](https://opencv.org/) — Apache 2.0 License
- [NumPy](https://numpy.org/) — BSD License
- [FFmpeg](https://ffmpeg.org/) — invoked as an external executable;<br>
  builds fetched from https://github.com/BtbN/FFmpeg-Builds are licensed GPL v3
- NVIDIA `nvidia-smi` — invoked as an external tool for GPU detection (not redistributed)

Full license texts for each third-party library are included in the `THIRD_PARTY_LICENSES/` folder.

## References
This project's 2D-to-3D conversion is based on the StereoPilot model:
> Shen, G., Du, Y., Ge, W., He, J., Chang, C., Zhou, D., Yang, Z., Wang, L., Tao, X., & Chen, Y.-C. (2025).
> StereoPilot: Learning Unified and Efficient Stereo Conversion via Generative Priors.
> arXiv:2512.16915. https://arxiv.org/abs/2512.16915

Scene-cut detection is based on TransNetV2:
> Souček, T., & Lokoč, J. (2020).
> TransNet V2: An effective deep network architecture for fast shot transition detection.
> arXiv:2008.04838. https://arxiv.org/abs/2008.04838
