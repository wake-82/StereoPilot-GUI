# StereoPilot GUI
![preview](./preview.png)
A Windows desktop GUI for [StereoPilot](https://github.com/KlingTeam/StereoPilot) that converts ordinary 2D videos into stereoscopic 3D.

Pick a video, choose an output format (full/half side-by-side, top-bottom, or anaglyph), and convert. The program handles scene-cut detection, chunked processing for long videos, low-VRAM operation, and re-encoding with your original audio.

**Highlights**
- Output formats: Full SBS, Half SBS, Full TB, TB, Anaglyph, Half-Anaglyph
- Original-resolution output via low-res composite (up to the source resolution)
- Scene-cut detection (TransNetV2) with automatic chunk length
- Low-VRAM mode and adjustable VRAM limit
- Encoding options (codec, preset, quality, FPS) and Default / Original / Custom presets

> **Note:** StereoPilot GUI is an unofficial, personal project. It is not affiliated with, endorsed by, or an official part of the StereoPilot project or its authors.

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
