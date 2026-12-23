#!/usr/bin/env python3
"""Content Studio 项目内自动化总控。只有 dub 会开 Colab（耗计算单元），其余都在本机运行。
数据结构与字段定义见 guides/data-dictionary.md。
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
VOICE = ROOT / 'voice-profile'
# 默认读取本人授权的参考原声与同名 .txt 转写；可通过环境变量 STUDIO_VOICE_REF 覆盖。
REF = Path(os.environ.get('STUDIO_VOICE_REF', str(VOICE / 'ref.wav')))
RUN_SH = '''cd /content/rd; unset UV_SYSTEM_PYTHON
(uv venv -q -p 3.12 /content/q && uv pip install -q --python /content/q/bin/python qwen-tts soundfile accelerate librosa) > inst.log 2>&1
echo INSTALLED >> status
/content/q/bin/python dub_colab.py > gen.log 2>&1; echo "GEN $?" >> status
tar -czf /content/rd_out.tgz raw gen.log status; echo PACKED >> status
'''
START_PY = '''import os, subprocess
if os.path.exists("/content/rd/run.out"):   # 断线重试时不重复启动
    print("already started")
else:
    subprocess.run("mkdir -p /content/rd && tar -xzf /content/up.tgz -C /content/rd", shell=True, check=True)
    subprocess.Popen("cd /content/rd && nohup bash run.sh > run.out 2>&1 &", shell=True)
    print("started")
'''
STATUS_PY = '''import subprocess
print(subprocess.run("cat /content/rd/status; tail -2 /content/rd/gen.log", shell=True, capture_output=True, text=True).stdout)
'''


def colab(*args, tries=3):
    """调 colab 命令行；断线（Connection was lost）或出错时重试。"""
    for n in range(tries):
        r = subprocess.run(['colab', *args], text=True, capture_output=True)
        raw = r.stdout + r.stderr
        out = '\n'.join(l for l in raw.splitlines() if l.strip() and not l.startswith('[colab]')
                        and not any(c in l for c in '│╭╰'))
        if r.returncode == 0 and 'Connection was lost' not in raw:
            return out
        time.sleep(10)
    raise OSError(f'colab {args[0]} 连续 {tries} 次失败：{out[-300:]}')


def balance():
    lines = colab('usage').splitlines()
    return next((l.strip() for l in lines if 'balance' in l.lower()), lines[-1] if lines else '?')


def dub(work, ids, seeds):
    """只重配改过的句子：Colab 生成每句几版 → 关机 → 本机挑版 → 登记为现用配音。"""
    import checks
    lines = json.loads((work / 'dub/lines.json').read_text(encoding='utf-8'))
    takes = json.loads(Path(checks.TAKES).read_text(encoding='utf-8'))['takes']
    by_id = {l['id']: l for l in lines}
    if not ids:
        ids = [l['id'] for l in lines if takes.get(l['id'], {}).get('tts') != l['tts']]
    if not ids:
        print('没有改过的句子，不用重配。')
        return 0
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f'稿子里没有这些句子：{missing}')
    if not REF.is_file() or not REF.with_suffix('.txt').is_file():
        raise SystemExit(f'未找到参考原声或其同名 .txt 转写：{REF}')
    stamp = time.strftime('%Y%m%d-%H%M%S')
    out = work / 'dub' / 'runs' / stamp   # 每次新目录，不覆盖已登记的录音
    out.mkdir(parents=True)
    job = [{'id': i, 'tts': by_id[i]['tts']} for i in ids]
    (out / 'job.json').write_text(json.dumps(job, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'重配 {len(ids)} 句，每句 {len(seeds)} 版：{" ".join(ids)}', flush=True)

    with tempfile.TemporaryDirectory(prefix='studio-dub-') as tmp:
        tmp = Path(tmp)
        up = tmp / 'up'
        up.mkdir()
        (up / 'job.json').write_text(json.dumps({'ref_text': REF.with_suffix('.txt').read_text(encoding='utf-8').strip(),
                                                 'seeds': seeds, 'lines': job}, ensure_ascii=False), encoding='utf-8')
        (up / 'ref.wav').write_bytes(REF.read_bytes())
        (up / 'dub_colab.py').write_bytes((VOICE / 'dub_colab.py').read_bytes())
        (up / 'run.sh').write_text(RUN_SH)
        for name, code in (('start.py', START_PY), ('status.py', STATUS_PY)):
            (tmp / name).write_text(code)
        subprocess.run(['tar', '-czf', str(tmp / 'up.tgz'), '-C', str(up), '.'], check=True)
        print('开机前', balance(), flush=True)
        name = f'dub-{stamp}'
        started = False
        try:
            colab('new', '-s', name, '--gpu', 'L4')
            started = True
            colab('upload', '-s', name, str(tmp / 'up.tgz'), '/content/up.tgz')
            colab('exec', '-s', name, '-f', str(tmp / 'start.py'))
            for _ in range(180):   # 最多等 90 分钟
                time.sleep(30)
                status = colab('exec', '-s', name, '-f', str(tmp / 'status.py'))
                print(status.splitlines()[-1] if status else '…', flush=True)
                if 'PACKED' in status:
                    break
            else:
                raise OSError('90 分钟内没有生成完')
            colab('download', '-s', name, '/content/rd_out.tgz', str(out / 'rd_out.tgz'))
        finally:
            if started:
                try:
                    colab('stop', '-s', name)
                    print('已关机；关机后', balance(), flush=True)
                except OSError as e:
                    print(f'关机没成功，马上用 colab sessions 查 {name} 并手动关：{e}', flush=True)
    subprocess.run(['tar', '-xzf', str(out / 'rd_out.tgz'), '-C', str(out)], check=True)
    if 'GEN 0' not in (out / 'status').read_text():
        raise OSError(f'Colab 生成出错，见 {out / "gen.log"}')

    subprocess.run(['uv', 'run', '-q', '--python', '3.11', '--with', 'mlx-whisper', '--with', 'zhconv',
                    '--with', 'cn2an', '--with', 'jiwer', '--with', 'soundfile', '--with', 'numpy', 'python',
                    str(VOICE / 'dub_pick.py'), str(out / 'job.json'), str(out / 'raw'), str(out / 'pick.json')],
                   check=True)
    picks = json.loads((out / 'pick.json').read_text(encoding='utf-8'))
    failed = []
    for i in ids:
        p = picks[i]
        if not p['best']:
            failed.append(i)
            continue
        try:   # 机器听检：句尾完整，且已对照本机识别结果挑出错字最少的一版
            checks.record_take(i, p['best'], listened=True)
        except SystemExit as e:
            print(f'  第 {i} 句没登记上：{e}')
            failed.append(i)
            continue
        best = next(r for r in p['rows'] if r['file'] == p['best'])
        if best['cer'] > 0:
            print(f'  第 {i} 句识别与稿子有出入，出片前核对：稿「{p["tts"]}」｜识别「{best["asr"]}」')
    if failed:
        print(f'这些句子没登记（每版都被截断或登记出错，原因见上）。截断的换种子重配：python3 studio.py dub {work.parent.name} {" ".join(failed)} '
              f'--seeds 4000,5000,6000')
    print(f'记录在 {out}')
    return int(bool(failed))


def files_changed(work):
    files = [work.parent / 'RECORD.md', ROOT / 'studio.py']
    for pattern in ('render/*.py', 'pilot/test_*.py', 'pilot/selftest.py',
                    'dub/*.json', 'dub/takes/*.wav'):
        files.extend(work.glob(pattern))
    return tuple((p, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(files) if p.is_file())


def run(args):
    if not (args.project.isascii() and args.project.isdigit()):
        raise SystemExit('作品编号必须为数字')
    work = ROOT / 'projects' / args.project / 'work'
    render = work / 'render'
    if not (render / 'build.py').is_file():
        raise SystemExit('未找到该作品的制作入口')
    sys.path.insert(0, str(render))
    py = [sys.executable, '-B']

    def execute(*params, quiet=False, temp=None):
        result = subprocess.run(py + list(params), cwd=render, text=True,
                                env={**os.environ, **({'TMPDIR': str(temp)} if temp else {})},
                                stdout=subprocess.PIPE if quiet else None)
        if quiet and result.returncode:
            print(result.stdout, end='')
        result.check_returncode()
        return result.stdout

    def tests(full=False):
        with tempfile.TemporaryDirectory(prefix='studio-test-') as tmp:
            execute('-m', 'unittest', 'discover', '-s', str(work / 'pilot'), temp=tmp)
            if full:
                output = execute('../pilot/selftest.py', quiet=True, temp=tmp)
                print(output.splitlines()[-1].split('临时文件')[0])

    def preview(template_path=None):
        with tempfile.TemporaryDirectory(prefix='studio-check-') as tmp:
            side = Path(tmp) / 'side'
            out = execute('build.py', str(Path(tmp) / 'preview.mp4'), '--side', str(side),
                          '--mode', 'internal', '--check-only', quiet=True, temp=tmp)
            print(out.splitlines()[-1].split('（报告')[0])
            if template_path:
                from bilingual import template
                from checks import load_cues
                cues = load_cues(str(side / 'subs.srt'))
                with open(template_path, 'x', encoding='utf-8') as f:
                    json.dump(template(cues), f, ensure_ascii=False, indent=2)
                    f.write('\n')

    if args.action == 'dub':
        return dub(work, args.paths, [int(s) for s in args.seeds.split(',')])
    if args.action == 'pending':
        import checks
        lines = json.loads((work / 'dub/lines.json').read_text())
        result = checks.check_claims(lines, 'internal')
        print(result.text())
        print('待定', sum(i[0] == '待定' for i in result.items), '错误', len(result.errors))
        return int(bool(result.errors))
    if args.action == 'test':
        tests(full=True)
    elif args.action == 'verify':
        if len(args.paths) != 2:
            raise SystemExit('需要提供成片和本版过程目录')
        execute('media_check.py', *map(os.path.abspath, args.paths))
        print('已完成技术检查。翻译、实际视听与作者认可另验。')
    elif args.action == 'template':
        if len(args.paths) != 1:
            raise SystemExit('需要一个新的 JSON 输出文件名')
        preview(args.paths[0])
    elif args.action == 'watch':
        last = None
        while True:
            current = files_changed(work)
            if current != last:
                time.sleep(0.5)
                if current != files_changed(work):
                    continue
                last = current
                try:
                    tests()
                    preview()
                except subprocess.CalledProcessError:
                    if args.once:
                        raise
                    print('检查未通过，修改后自动复测。', flush=True)
                if args.once:
                    return 0
            time.sleep(2)
    else:
        preview()
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['pending','test','check','verify','watch','template','dub'])
    parser.add_argument('project')
    parser.add_argument('paths', nargs='*', help='dub：要重配的句子编号，不写就重配稿子改过的句子')
    parser.add_argument('--once', action='store_true', help='只执行一轮文件变更检查')
    parser.add_argument('--seeds', default='1000,2000,3000', help='dub：每句生成几版，用哪些随机种子')
    try:
        sys.exit(run(parser.parse_args()))
    except (subprocess.CalledProcessError, ValueError, OSError) as exc:
        sys.exit(f'未通过：{exc}')
    except KeyboardInterrupt:
        sys.exit(0)
