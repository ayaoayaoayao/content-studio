# 可复用声源档案（模板）

本目录用于放置本人授权的参考原声与配音脚本。所有 `.wav`、`raw/`、`clips/` 和 `.txt` 音频转写默认由根目录 `.gitignore` 忽略，**不要提交个人声纹数据到公开仓库**。

## 准备参考原声

1. 在安静环境录制一段单人清晰发声的参考音频，裁取 **10–15 秒**，保存为 24 kHz 单声道 16-bit PCM 的 `voice-profile/ref.wav`。
2. 在同目录创建 `voice-profile/ref.txt`，逐字写下参考音频里实际念出的内容。
3. 若音频放在其他位置，运行 `studio.py dub` 前设置环境变量 `STUDIO_VOICE_REF=/path/to/ref.wav`（同名 `.txt` 需放在同一目录）。

## 脚本说明

- **`dub_colab.py`**：在云端 GPU（如 Colab L4）上运行 `Qwen3-TTS 1.7B`，读取上传包内的 `job.json`（对象格式：`{"ref_text", "seeds", "lines": [{"id", "tts"}]}`）逐句生成多版候选配音，躲开偶发的句尾截断。
- **`dub_pick.py`**：在本机读取数组格式 `job.json`（`[{"id", "tts"}]`），剔除句尾静音不足 `0.04` 秒（低于峰值 `-40 dB`）的截断版本，再用 `mlx-whisper` 转写比对错字率，挑出最佳版本。单独运行方式：
  ```bash
  uv run -q --python 3.11 --with mlx-whisper --with zhconv --with cn2an --with jiwer --with soundfile \
    --with numpy python voice-profile/dub_pick.py job.json raw_dir pick.json
  ```
- **`tests/test_dub_pick.py`**：针对句尾截断判据与挑版策略的单元测试：
  ```bash
  uv run -q --with numpy python -m unittest discover -s voice-profile/tests -p 'test_dub*.py'
  ```

## 隐私与合规边界

- 上传本人声音样本到任何云端环境前，务必确认已获得本人明确授权；云端任务完成后立即释放 GPU 会话。
- 对外发布包含 AI 合成声音的作品时，按目标平台规则明确勾选或标注 AI 生成标识。
