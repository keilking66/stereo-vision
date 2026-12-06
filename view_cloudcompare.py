"""用 CloudCompare 打开 PLY，将 Z 坐标作为米制深度标量场。"""

import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess


def cloudcompare_command():
    for name in ('CloudCompare', 'cloudcompare'):
        executable = shutil.which(name)
        if executable:
            return [executable]
    flatpak = shutil.which('flatpak')
    app = 'org.cloudcompare.CloudCompare'
    if flatpak and subprocess.run([flatpak, 'info', app], capture_output=True).returncode == 0:
        return [flatpak, 'run', app]
    raise RuntimeError('未找到 CloudCompare。请安装本机版或 Flatpak 的 org.cloudcompare.CloudCompare。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, nargs='?', default=Path('depth_output/sample'),
                        help='depth.py 的输出目录或 point_cloud.ply 文件')
    parser.add_argument('--max-depth', type=float, default=5, help='查看的最大 Z 深度，默认 5 米')
    parser.add_argument('--all', action='store_true', help='显示 PLY 中全部有效点，不限制最大 Z')
    parser.add_argument('--prepare-only', action='store_true', help='只生成深度着色 BIN 文件，不打开窗口')
    args = parser.parse_args()
    if not math.isfinite(args.max_depth) or args.max_depth <= 0:
        parser.error('--max-depth 必须是有限正数。')
    source = args.source.expanduser().resolve()
    if source.is_dir():
        source /= 'point_cloud.ply'
    if not source.is_file() or source.suffix.lower() != '.ply':
        raise ValueError(f'找不到 PLY 点云：{source}。样例先运行 ./run.sh sample；实时预览中按 S 保存。')
    command = cloudcompare_command()
    suffix = 'all' if args.all else f'{args.max_depth:g}m'
    target = source.with_name(f'{source.stem}_cloudcompare_Z_{suffix}.bin')
    prepare_log = source.with_name(f'{source.stem}_cloudcompare_prepare.log')
    gui_log = source.with_name(f'{source.stem}_cloudcompare_gui.log')
    options = ['-SILENT', '-AUTO_SAVE', 'OFF', '-O', str(source), '-COORD_TO_SF', 'Z']
    if not args.all:
        options += ['-FILTER_SF', '0', str(args.max_depth)]
    # COORD_TO_SF 会将 Coord. Z 设为当前标量场；BIN 保留显示状态和原 RGB。
    options += ['-C_EXPORT_FMT', 'BIN', '-NO_TIMESTAMP', '-SAVE_CLOUDS', 'FILE', str(target)]
    environment = os.environ.copy()
    environment.pop('QT_QPA_PLATFORM_PLUGIN_PATH', None)
    environment.pop('QT_QPA_FONTDIR', None)
    prepare_environment = {**environment, 'QT_QPA_PLATFORM': 'offscreen'}
    print('正在准备 CloudCompare 深度视图：Coord. Z，单位米。', flush=True)
    with prepare_log.open('w', encoding='utf-8') as stream:
        result = subprocess.run(command + options, env=prepare_environment,
                                stdout=stream, stderr=subprocess.STDOUT, timeout=120)
    if result.returncode != 0 or not target.is_file():
        raise RuntimeError(f'CloudCompare 导入或转换失败，查看日志：{prepare_log}')
    print(f'深度视图：{target}', flush=True)
    print('显示范围：全部有效点。' if args.all else f'显示范围：0 < Z ≤ {args.max_depth:g} m。', flush=True)
    if args.prepare_only:
        return
    with gui_log.open('w', encoding='utf-8') as stream:
        process = subprocess.Popen(command + [str(target)], env=environment,
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    try:
        code = process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        code = None
    if code not in (None, 0):
        raise RuntimeError(f'CloudCompare 窗口启动失败，查看日志：{gui_log}')
    print('已启动 CloudCompare。选中点云后，Scalar fields 中的 Coord. Z 即前向深度。')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        raise SystemExit(str(error))
