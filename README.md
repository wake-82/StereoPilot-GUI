# StereoPilot GUI
![preview](./preview.png)
A Windows desktop GUI for [StereoPilot](https://github.com/KlingTeam/StereoPilot) that converts ordinary 2D videos into stereoscopic 3D.

Pick a video, choose an output format (full/half side-by-side, top-bottom, or anaglyph), and convert. The program handles scene-cut detection, chunked processing for long videos, low-VRAM operation, and re-encoding with your original audio.
> **Note:** StereoPilot GUI is an unofficial, personal project. It is not affiliated with, endorsed by, or an official part of the StereoPilot project or its authors.

## 3D Conversion Sample Video

[Street dance](https://youtu.be/uHgixAJVjHI?si=z_SDgoCTgJTSQF8S)
- Selected 1080p as the output resolution in the program's default settings.

## StereoPilot_GUI Installation

1. Download `StereoPilot_Gui_installer.zip` from the [release page](https://github.com/wake-82/StereoPilot-GUI/releases/tag/v1.0).
2. Put the installer `.bat` and `run.bat` in an empty folder (e.g. `C:\StereoPilot`).
3. Run `StereoPilot-Install-Full.bat`. If it fails or the GPU isn't detected, use `StereoPilot-Install-Full_cuda12_8.bat` instead (for RTX 5000-series).
4. Start the program with `run.bat`.

Troubleshooting: 
If the installer or run.bat fails with errors such as "WinError 126",
"DLL load failed", or "fbgemm.dll", the Microsoft Visual C++ Redistributable
may be missing. Install the Microsoft Visual C++ Redistributable (x64) first
(vc_redist.x64.exe), restart your PC, and then run the installer again:
https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170

## Enabling torch.compile (Optional)

This step is optional. StereoPilot works without torch.compile, so follow these instructions only if you want to use it to accelerate conversion.

1. Download `StereoPilot-install_torch_compile.zip` from the [release page](https://github.com/wake-82/StereoPilot-GUI/releases/tag/v1.0).
2. Extract the zip file and copy its contents into your StereoPilot installation folder (the folder that contains `run.bat`, e.g. `C:\StereoPilot`).
3. Apply the `enable_long_path.reg` registry file, then restart your computer. Long path support in Windows is required for torch.compile to work reliably. (If you have already applied it, you can skip this step.) https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation?tabs=registry
4. Run `StereoPilot-install_torch_compile.bat` to install the components required for torch.compile.
5. Start StereoPilot GUI with `run.bat` and check the torch.compile option. A short test runs when you check it. If the option stays checked, torch.compile is ready to use. If a warning appears and the option unchecks itself, the installation did not complete correctly.

> **Note:** When converting with torch.compile, expect a preparation delay before the conversion starts. This is normal, as torch.compile needs this time to optimize the model for acceleration.

## Update History

| Version | Changes |
|---|---|
| v1.0 | First release. |
| v1.1 | Changed the Gamma value and the order in which Sharpen is applied, and reduced the blotchy (stain-like) patches that appeared when compositing with Low-Res Composite. Turning on the Gamma and Sharpen options slightly reduces artifacts. |
| v1.2 | Added the Tiling option and the Torch.compile option. |
| v1.3 | Replaced the **Low-VRAM** option with the **VRAM Mode** option (Auto / Off / Offload / Offload + Tiled decode). **Auto** works like the former Low-VRAM On and **Off** like the former Low-VRAM Off; **Offload** and **Offload + Tiled decode** are new and make conversion possible on GPUs with less VRAM. Added an experimental 1280x720 conversion size for Offload + Tiled decode (VRAM limit 16 GB or more).  |
| v1.4 | Simplified the complex UI to make it easier for beginners to use. Toggle Enable Advanced Options on to reveal all hidden options. |

## How to Update

1. Open [stereopilot_gui.py](https://github.com/wake-82/StereoPilot-GUI/blob/main/stereopilot_gui.py) on GitHub and click the **Download raw file** button to download `stereopilot_gui.py`.
2. Copy the downloaded `stereopilot_gui.py` into the `stereopilot-gui` folder inside the folder where StereoPilot is installed, and overwrite the existing file.
   - Example path: `C:\<your install folder>\stereopilot-gui`
3. Start the program with `run.bat`.

Alternatively, you can simply run the installer script (`.bat`) from the [release page](https://github.com/wake-82/StereoPilot-GUI/releases/tag/v1.0) again to reinstall.

## Rolling Back to a Previous Version

If you'd like to go back to an earlier version, you can do so by replacing `stereopilot_gui.py` with a copy from the Backup folder.

1. Open the [Backup folder](https://github.com/wake-82/StereoPilot-GUI/tree/main/Backup) on GitHub and go into the folder of the version you want (for example, [v1.2](https://github.com/wake-82/StereoPilot-GUI/tree/main/Backup/v1.2)).
2. Open [`stereopilot_gui.py`](https://github.com/wake-82/StereoPilot-GUI/blob/main/Backup/v1.2/stereopilot_gui.py) in that folder and click the **Download raw file** button to download it.
3. Copy the downloaded `stereopilot_gui.py` into the `stereopilot-gui` folder inside the folder where StereoPilot is installed, and **overwrite** the existing file.
   * Example path: `C:\<your install folder>\stereopilot-gui`
4. Start the program with `run.bat`.

## Options

The window is divided into four groups: **Input / Output**, **Conversion Options**, **Processor Options** and **Encoding Options**. Below them are the start/end time boxes, the run buttons and the log window. To keep the window simple, some options (Prompt, Gamma, Sharpen, Low-Res Composite, Save log and the Scene cut settings) are hidden until you turn on **Enable Advanced Options**. Hidden options keep their values and are still used for the conversion; they are marked **(Advanced)** below.

### Input / Output

| Option | Description |
|---|---|
| **Input** | A single video file or a folder. Use **Select File...** or **Select Folder...**, or drag & drop. If a folder is selected, every video file in it is converted one by one (sorted by name). |
| **Output Folder** | Where the converted videos are saved (required). When you choose an input and this field is empty, it is filled with a `StereoPilot_out` folder next to the input. Files are named `<video name>_<format>.mp4` (for example `_LRF_Full_SBS`); a number such as `_(1)` is added if the name already exists. |

### Conversion Options

| Option | Default | Description |
|---|---|---|
| **Preset** | Default | Default restores the program defaults. Custom is only a status indicator: it is selected automatically when your settings differ from the defaults and cannot be chosen by hand. Input/output paths, start/end time, GPU, VRAM limit and Torch.compile are kept when Default is applied. |
| **Enable Advanced Options** | Off | Shows the hidden options (Prompt, Gamma, Sharpen, Low-Res Composite, Save log and Scene cut). Hidden options keep their values and are still used; pick the Default preset to restore their defaults. |
| **Prompt** (Advanced) | `A high quality video.` | Short English text prompt given to the model. It is used for every chunk. An empty field falls back to the default. |
| **Output Format** | Full SBS | Stereo layout of the result: Full SBS (side by side, 2x width), Half SBS (side by side, half width), Full TB (top/bottom, 2x height), Half TB (top/bottom, half height), Anaglyph (red-cyan color) or Anaglyph (red-cyan half color). |
| **3D Strength** | 1.0 | Scales the left/right disparity (1.0–1.5). 1.0 is the model's original depth. Higher values strengthen the 3D effect, but occlusion edges may look unnatural above ~1.5x. Applied only while Low-Res Composite is on. |
| **Convergence** | 0.5 | Moves the zero-parallax plane (0.0–1.0). 0.5 keeps the model default. Toward 0.0 the scene moves toward the viewer; toward 1.0 it moves away. The shift is scaled automatically from the measured disparity range. Applied only while Low-Res Composite is on. |
| **Chunk (frames)** | Auto (Scene cut) | Number of frames fed to the model at once. **Auto (Scene cut)** chooses the chunk size for each clip from its frame count (minimum 81, rounded up to 4n+1) and splits clips that exceed the VRAM-based safe limit into equal chunks. A number (21–4093) is rounded down to 4n+1 and used for every clip. Larger values mean fewer chunk boundaries but much more VRAM and time. Scene cut On always uses Auto; typing a number turns Scene cut Off, and selecting Auto (Scene cut) turns it back On. |
| **Scene cut threshold** (Advanced) | 50 | Sensitivity of TransNetV2 scene-cut detection (1–99). Lower = more cuts detected, higher = fewer. `Off` disables detection and processes the whole video as a single clip. Each scene is converted separately, which prevents depth from drifting across cuts. The TransNetV2 weights are downloaded automatically on first use. |
| **Scene merge target** (Advanced; field next to Scene cut threshold) | 81 | Target clip length in frames (at the output FPS). Neighboring scenes are joined by length only, so each clip is as close to this value as possible. Used only when Scene cut is On. This feature is used to prevent very short clips from being created. If you don't want it, change the setting value from 81 to 1. |
| **Model Resolution** | 480P (Native) - Fast | The resolution the AI model converts at. The list depends on VRAM Mode and VRAM limit. It does not change the saved video size (see *Output* in Encoding Options).<br>• **480P (Native) - Fast** – 832x480, the model's training size. Always available.<br>• **720P (Tiled) - VRAM 16GB or more** (experimental) – The model converts at 1280x720 with the VAE decoding in tiles: the result is sharper, but the 3D effect is weaker, conversion is slower, and each frame needs more VRAM, so the chunk length is limited (see *VRAM limit*). Shown only when VRAM Mode is **Offload + Tiled decode** and the usable VRAM (the VRAM limit, or the card's VRAM with No limit) is **16 GB or more**. The result is not guaranteed.<br>• **946P (Tiling) - Very slow** – Converts the video in four parts for more detail. The source is fitted to a 1640x946 canvas (center-cropped or padded) and cut into a 2x2 grid of slightly overlapping 832x480 (480p) tiles. Each tile is converted separately, and the results are stitched back into one video. The whole frame is also converted once at 832x480 as a depth reference to keep the tiles consistent. Fine detail may improve, but the 3D depth may look unnatural, and conversion is about **5x slower**. Recommended only for parts that look wrong or lack detail (use *Start Time* / *End Time*). Not shown while Offload + Tiled decode is active (including when Auto VRAM Mode resolves to it); the choice falls back to 480P automatically in that case. |
| **Gamma** (Advanced) | On | Dark input can degrade the conversion (broken shapes, vertical streaks). When enabled, the dark tones of the model input are brightened before conversion, and this is applied to the whole video (every scene/chunk; only pure black frames are skipped). Only the dark tones are lifted, while midtones and highlights are barely changed. The lift is undone on the converted right eye, and the left eye is always the original video, so the final brightness is unchanged. It may improve the result only in some videos. |
| **Sharpen** (Advanced) | On | Applies a light unsharp mask (amount 0.5) to the intermediate video that is fed to the model (after Gamma, before it is encoded and converted). The model works on this sharpened clip, which slightly reduces artifacts in the conversion. With Low-Res Composite on, the original-resolution left eye and the final output are not sharpened directly. |
| **Low-Res Composite** (Advanced) | On | On: the 480p model output is used only to estimate disparity, and the original/high-resolution left eye is warped into the right eye (occluded areas fall back to the model output). This gives a high-quality result and enables Output resolution, 3D Strength and Convergence. Off: plain model conversion without warping/compositing; Output is fixed to the native conversion size of the chosen Model Resolution (832x480; 1640x946 with 946P (Tiling); 1280x720 with 720P (Tiled)), and 3D Strength / Convergence are not applied. |
| **Save log** (Advanced) | Off | When checked, the log window content is also written to `stereopilot_gui.log` in the `stereopilot-gui` program folder. When unchecked, nothing is written to a log file. |

### Processor Options

| Option | Default | Description |
|---|---|---|
| **GPU** | GPU with the most VRAM | The NVIDIA (CUDA) graphics card used for conversion. Only GPUs detected on your PC are listed. Your last choice is remembered. |
| **VRAM Mode** | Auto | Memory-saving method. The VRAM Mode row has two boxes: the left one is the mode, the right one is the VRAM limit (next row). This option replaces the former **Low-VRAM** option. In every mode except **Off** the VAE runs in bf16, which uses about half the VAE memory (the result may be slightly less accurate than with the fp32 VAE).<br>• **Auto** – Works like the former Low-VRAM **On**. Recommended for GPUs with **16 GB** of VRAM. When the usable VRAM (the VRAM limit, or the card's VRAM with No limit) is small, it also switches to a lighter method by itself: Offload at 12.5 GB or less, Offload + Tiled decode at 8.5 GB or less.<br>• **Off** – Works like the former Low-VRAM **Off**: the VAE runs in fp32 as in the original StereoPilot (more VRAM, possibly slightly more accurate). Recommended for GPUs with **23 GB or more** of VRAM.<br>• **Offload** – The VAE runs in bf16 and the transformer waits in system RAM while the VAE encodes and decodes, so the two never occupy VRAM at the same time. For GPUs with about **10–12 GB** of VRAM. It needs enough system RAM, and conversion is somewhat slower because the model is moved between RAM and VRAM for every chunk.<br>• **Offload + Tiled decode** – Offload, plus the VAE decodes the result in four overlapping tiles (2x2) instead of the whole frame. Recommended for GPUs with **8 GB** of VRAM. The 3D effect may be reduced, conversion becomes slower, and the tile boundaries may be inaccurate. The **Tiling** option is not available in this mode.<br>**1280x720 conversion (experimental):** with Offload + Tiled decode selected and a usable VRAM of **16 GB or more**, **720P (Tiled)** becomes available in the *Model Resolution* option (see Conversion Options). |
| **VRAM limit** | Set from your GPU on first launch (otherwise 14) | Maximum VRAM (GB) the AI process may use. Choose a value from the list (22, 14, 10, 7, No limit) or type your own (4–128), or choose `No limit` (or 0) to use the full VRAM of the card. It also determines the maximum chunk length used by Auto chunking. With the 720P (Tiled) Model Resolution, the chunk length is additionally capped at **121 frames** (also with No limit; a fixed chunk length above the cap is cut down to it). On the first launch the program sets this value from your graphics card (about 24 GB → 22, 16 GB → 14, 12 GB → 10, 10 GB → 7; otherwise 14). After that your own value is kept, so adjust it manually if you change graphics cards. |
| **Torch.compile** | Off | Speeds up conversion by compiling the model's transformer blocks. Requires the [optional installation](#enabling-torchcompile-optional). When you check it, a test compile runs on your PC; if it is not supported, the option turns itself off. There is a preparation delay the first time each chunk size is compiled (cached afterwards). While it is on, the transformer runs in bf16. |

### Encoding Options

| Option | Default | Description |
|---|---|---|
| **Output** | 832x480 | Output resolution (height) of each eye: 832x480, 720p, 1080p, or Original (source resolution). Available only when Low-Res Composite is on; when it is off, the size is fixed to the native size of the chosen Model Resolution. It does not change the Model Resolution. |
| **Codec** | libx265 | Video encoder: `libx264`, `libx265`, `h264_nvenc` or `hevc_nvenc`. |
| **Preset** | ultrafast | Encoder speed/efficiency preset. Slower presets give smaller files at the same quality. NVENC codecs use `p1`–`p7` (default `p4`). |
| **Quality** | 16 | CRF (software encoders) or CQ (NVENC), 0–51. Lower = higher quality and larger files. |
| **Fps** | Original | Frame rate of the output. **Original** keeps the source frame rate (up to 60 fps). **16** uses the model's native 16 fps: fewer frames are converted so it is faster, but motion is less smooth. Selecting 16 turns Scene cut Off and locks it, because per-clip frame rounding would cause audio/video sync drift. |
| **Pad 16:9** | On | Adds black bars so that each eye is 16:9. Both eyes get the bars at the same position, so their disparity is 0. |

### Time Range

| Option | Description |
|---|---|
| **Start Time / End Time** | Tick the box to enable each one. Converts only a part of the video (`HH:mm:ss`). Start time must be earlier than end time. |

### Run Controls

| Control | Description |
|---|---|
| **Start / Stop** | Starts or stops the conversion. While converting, the option groups are locked. A progress bar, a status line (with the estimated remaining time) and the log window show the progress. |
| **Open Temp Folder** | Opens the temporary work folder while a conversion is running (it is deleted when the conversion ends). |

When you press Start, the program checks the environment and downloads what is missing: ffmpeg (after asking for confirmation) and the TransNetV2 weights (only when Scene cut is on). Your settings are saved to `stereopilot_gui_config.json` in the program folder.

> The original audio is kept in the output. By default the model runs at 832x480 (1280x720 with the experimental 720P (Tiled) Model Resolution); videos are converted in chunks (81 frames = about 5 s at 16 fps), so depth may shift slightly at chunk boundaries.

## Differences from the Official StereoPilot

The official StereoPilot is a feed-forward model that converts one fixed-size clip in a single pass. It requires about 23 GB of VRAM (a 24 GB-class GPU) and only accepts a monocular clip of **81 frames at 832×480 and 16 fps (about 5 seconds)**. The result has a fixed, baked-in parallax, so stereo strength and convergence cannot be adjusted afterwards.

StereoPilot-GUI uses the same model, but changes how it is run:

- **Lower VRAM usage** – Runs on 16 GB GPUs. The text encoder is loaded layer by layer with memory mapping, the VAE can run in bf16 (VRAM Mode), the model can be offloaded to RAM while the VAE runs, and a memory-efficient attention fallback is used when flash-attn is unavailable. A VRAM limit can also be set.
- **Long videos** – The video is split into chunks (Auto, or a fixed length of up to 4093 frames) and converted chunk by chunk. Optionally, scene cuts are detected with TransNetV2 so that each scene is converted separately. The converted clips are then merged and the original audio is added back.
- **High-resolution output** – The model's 832×480 output is used only to estimate disparity (optical flow between its left/right pair). The original-resolution left eye is then warped by this disparity to build the right eye. Where the warp is unreliable (occlusions, flow errors), the upscaled model output is blended in.
- **Frame rates above 16 fps** – The output can keep the source frame rate (up to 60 fps).
- **3D Strength and Convergence** – These controls do not exist in the official model. They are applied during the warp/composite stage (disparity scaling and a horizontal shift of both eyes).

## Limitations

The GUI's additional features are workarounds built around the official model, so they come with trade-offs:

- **Chunk boundaries** – Each chunk is processed independently, so depth and parallax can be inconsistent between chunks. Scene cut detection reduces this at cuts, but merged clips may still contain cuts, and long clips are still split into several chunks.
- **Lower conversion quality with VRAM Mode other than Off** – Running the VAE in bf16 (together with the other memory-saving measures) reduces VRAM usage but can lower conversion quality compared with the official fp32 VAE. Offload + Tiled decode can additionally reduce the 3D effect and cause inaccurate tile boundaries, and the experimental 720P (Tiled) Model Resolution gives a weaker 3D effect.
- **Warp composite artifacts** – The right eye is built from an *estimated* disparity map, not true depth. Estimation errors can cause stretched or smeared depth edges, ghosting, and visible seams where the warped image and the model output are blended. Fine detail in the model output may also look soft in areas where the model output is used.
- **3D Strength and Convergence** – Because the model was not trained for these controls, values near the maximum 3D Strength (1.5) make occlusion edges look unnatural, and Convergence shifts can squeeze or stretch the screen edges (screen border protection is used to hide empty edges).
- **Frame rates above 16 fps** – The model works on a 16 fps time basis, so an 81-frame chunk at a higher frame rate covers a shorter time span (about 2.7 s at 30 fps) than the model was trained on. Motion handling can be less accurate, and conversion time grows in proportion to the output fps.
- **Fps 16 and scene cut** – Scene cut is turned off and locked when Fps is 16, because per-clip frame rounding would cause audio/video sync drift.
- **Gamma** – The brightening is applied to the whole video (only pure black frames are skipped), not just to detected dark scenes. It may only improve the result for some videos.
- **Sharpen** – The sharpening is applied to the model input, not to the final image, so it only reduces artifacts slightly and does not make the final output sharper. With Low-Res Composite off, the sharpened model input is also used as the left eye.
- **Non-16:9 videos** – The model input is 16:9 (832×480); other aspect ratios are center-cropped or padded before conversion, which can reduce quality at the cropped or padded areas.
- **Processing time** – Chunk-by-chunk conversion, optical flow and compositing make long videos slow to convert.

## Resolution, Frames and Processing Cost

StereoPilot always feeds the model an **832×480** frame, regardless of the resolution of the source video. The source is center-cropped or padded to this size before conversion. This means the AI inference cost and VRAM usage do **not** depend on the source resolution: a 480p video and a 1080p video use the same amount of VRAM per chunk. (The only exceptions are the experimental 720P (Tiled) Model Resolution, which feeds the model 1280×720 frames and needs more VRAM per frame, and 946P (Tiling), which converts the same chunk five times.)

What changes the AI workload is the **chunk length**, i.e. the number of frames the model processes at once. Longer chunks use much more VRAM and take more time per chunk, in exchange for fewer chunk boundaries. A fixed 81-frame chunk is what the model was trained on.

Source and output resolution still affect the stages outside the model. With **Low-Res Composite** on, the original-resolution video is decoded, warped, composited and encoded on the CPU, so higher source or output resolutions (Output: 720p / 1080p / Original) increase processing time and RAM usage, but not VRAM usage.

The total conversion time is roughly proportional to the number of frames to convert (video length × output fps).

## Troubleshooting

**Q: The program is too difficult to use.**<br>
A: The recommended way to convert is as follows. Keep the preset at its default, set your desired 3D strength and convergence values, and check the VRAM limit in Processor Options. It is set automatically from your graphics card on the first launch (16 GB of VRAM → 14, 12 GB → 10, 24 GB → 22), but you can change it manually. Next, in Encoding Options, set Output to your desired resolution. Finally, choose your preferred encoding options and click Start.

**Q: I want to output at 1080p resolution.**<br>
A: Turn on Enable Advanced Options and make sure Low-Res Composite is checked, then choose 1080p in the **Output** dropdown of Encoding Options. The model itself converts at the resolution chosen in **Model Resolution** (Conversion Options); the Output resolution is the size generated from the model's output.

**Q: The converted scene looks blurry or the conversion quality is poor.**<br>
A: StereoPilot can only convert at a low resolution of 480p, and conversion quality drops significantly in dark scenes. First, try turning on the Gamma and Sharpen options, which can give you better results. If the result is still poor, also choose 946P (Tiling) in Model Resolution on the problematic part only (use Start Time / End Time). It may improve detail further, but conversion becomes about 5x slower, and the 3D depth may look somewhat unnatural.

If a bright scene precedes the problematic one, converting from that bright scene through to the problematic scene in a single pass can also help. Results may vary depending on the chunk length.

**Q: The conversion speed is too slow.**<br>
A: The 946P (Tiling) Model Resolution can make conversion up to 5x slower than the default setting, because it converts the same scene five times. Use it only briefly on scenes where the result is really poor. Also, the longer a scene is, the more the conversion time increases. The program's minimum chunk length is 81 frames, so if conversion is too slow, try setting the chunk length to 81.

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
- [triton-windows](https://github.com/woct0rdho/triton-windows) — MIT License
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
