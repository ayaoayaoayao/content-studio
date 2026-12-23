"""挑配音版本（本机）：每句的几版里，先去掉句尾被截断的，再挑本机识别错字最少的。
由 studio.py dub 调用，也可单独运行：
  uv run -q --python 3.11 --with mlx-whisper --with zhconv --with cn2an --with jiwer --with soundfile \
    --with numpy python dub_pick.py job.json raw_dir pick.json
job.json 是 [{"id", "tts"}]，录音目录里是 {id}_{k}.wav。

句尾截断参考判据：说完后低于峰值 40 dB 的连续静音不足 0.04 秒视为可能截断。
建议结合自己作品的实际配音样本继续校准阈值。
"""
import json
import re
import sys
from pathlib import Path

MIN_TAIL = 0.04   # 秒
QUIET_DB = -40    # 相对峰值
FRAME = 0.02      # 秒


def tail_silence(x, sr):
    """句尾连续静音有多长（秒）。"""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    peak = np.abs(x).max()
    if peak == 0:
        return 0.0
    hop = int(sr * FRAME)
    t = 0.0
    for i in range(len(x) // hop - 1, -1, -1):
        rms = np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2))
        if 20 * np.log10(rms / peak + 1e-9) >= QUIET_DB:
            break
        t += FRAME
    return round(t, 2)


def choose(rows):
    """rows: [{"file", "tail", "cer"}]。句尾完整的版本里挑错字最少的，一样多时挑句尾静音更长的；全被截断返回 None。"""
    ok = [r for r in rows if r["tail"] >= MIN_TAIL]
    return min(ok, key=lambda r: (r["cer"], -r["tail"])) if ok else None


def norm(s):
    import cn2an
    import zhconv
    s = zhconv.convert(s, "zh-cn")
    try:
        s = cn2an.transform(s, "an2cn")
    except Exception:
        pass
    return re.sub(r"[^\w]", "", s.lower()).replace("_", "")


def main(lines_path, raw_dir, out_path):
    import jiwer
    import mlx_whisper
    import soundfile as sf
    lines = json.loads(Path(lines_path).read_text(encoding="utf-8"))
    out = {}
    for line in lines:
        i = line["id"]
        rows = []
        for f in sorted(Path(raw_dir).glob(f"{i}_*.wav")):
            x, sr = sf.read(f)
            asr = mlx_whisper.transcribe(str(f), path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
                                         language="zh", initial_prompt="以下是普通话的句子。")["text"]
            rows.append({"file": str(f), "tail": tail_silence(x, sr),
                         "cer": round(jiwer.cer(norm(line["tts"]), norm(asr)), 3), "asr": asr})
        best = choose(rows)
        out[i] = {"tts": line["tts"], "best": best and best["file"], "rows": rows}
        print(i, [(Path(r["file"]).name, r["tail"], r["cer"]) for r in rows], "→",
              Path(best["file"]).name if best else "全部截断", flush=True)
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
