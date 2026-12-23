# Colab 上逐句生成配音（studio.py dub 自动上传运行）：Qwen3-TTS 1.7B 照参考原声直接模仿，不训练、不降噪。
# /content/rd 下放 ref.wav 和 job.json（{"ref_text", "seeds", "lines": [{id, tts}]}）；
# 结果是 raw/{id}_{k}.wav（k 为第几版，24 kHz 单声道）。每句生成多版用于躲开偶发的句尾截断。
import json, os, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

D = "/content/rd"
with open(f"{D}/job.json", encoding="utf-8") as f:
    job = json.load(f)
os.makedirs(f"{D}/raw", exist_ok=True)
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0",
                                  dtype=torch.bfloat16, attn_implementation="sdpa")
p = m.create_voice_clone_prompt(ref_audio=f"{D}/ref.wav", ref_text=job["ref_text"], x_vector_only_mode=False)
for l in job["lines"]:
    for k, seed in enumerate(job["seeds"]):
        o = f"{D}/raw/{l['id']}_{k}.wav"
        if os.path.exists(o):
            continue
        torch.manual_seed(seed)
        w, sr = m.generate_voice_clone(text=l["tts"], language="Chinese", voice_clone_prompt=p, max_new_tokens=900)
        sf.write(o, w[0], sr)
    print("gen", l["id"], flush=True)
