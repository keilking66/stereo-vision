#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export MPLCONFIGDIR="$PWD/deployment/matplotlib"
action="${1:-help}"
if (($#)); then shift; fi
if [[ "$action" == setup ]]; then
  [[ -x .venv/bin/python ]] || python3 -m venv --system-site-packages .venv
  .venv/bin/python -c 'import cv2,numpy,scipy,yaml,PIL,matplotlib; print("环境可用：OpenCV",cv2.__version__,"NumPy",numpy.__version__,"SciPy",scipy.__version__)'
  exit
fi
if [[ ! -x .venv/bin/python ]]; then
  echo '请先运行 bash run.sh setup。' >&2
  exit 1
fi
python_cmd="$PWD/.venv/bin/python"
case "$action" in
  devices) exec "$python_cmd" check_cameras.py --list "$@" ;;
  configure) exec "$python_cmd" check_cameras.py --configure "$@" ;;
  check) exec "$python_cmd" check_cameras.py --capture-pairs 30 "$@" ;;
  calibrate)
    exec "$python_cmd" calib.py calibration_settings.local.yaml --activate "$@"
    ;;
  sample)
    exec "$python_cmd" depth.py --config calibration_settings.yaml --rectification erp --dense-preview \
      --min-disparity -80 --num-disparities 80 --point-cloud --output depth_output/sample "$@"
    ;;
  live)
    if [[ ! -s active_calibration.txt ]]; then
      echo '尚无本机新标定。接好双摄后运行 ./run.sh calibrate；历史样例用 ./run.sh sample。' >&2
      exit 1
    fi
    IFS= read -r parameters < active_calibration.txt
    [[ -f "$parameters/stereo_calibration.yaml" ]] || { echo '本机标定参数不存在。' >&2; exit 1; }
    live_matcher=raft
    # 带 SGBM 专用参数的旧命令沿用 SGBM，末尾显式的 --matcher 始终优先。
    for option in "$@"; do
      case "${option%%=*}" in
        --num-disparities|--min-disparity|--match-width|--save-width) live_matcher=sgbm; break ;;
      esac
    done
    # 本机 640 宽双向推理实测 6 线程比 16 线程快，仍允许从环境覆盖。
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
    exec "$python_cmd" depth.py --live --matcher "$live_matcher" --config calibration_settings.local.yaml \
      --parameters "$parameters" --rectification erp --dense-preview --point-cloud --output depth_output/live "$@"
    ;;
  cloud|cloudcompare)
    exec "$python_cmd" view_cloudcompare.py "$@"
    ;;
  cloud-mpl)
    if (($# == 0)); then set -- depth_output/sample; fi
    exec "$python_cmd" view_cloud.py "$@"
    ;;
  help|--help|-h)
    cat <<'HELP'
./run.sh setup                         检查本机 Python 环境
./run.sh devices                       列出相机、USB 路径、格式与控制项
./run.sh configure /dev/videoN /dev/videoM 绑定 camera0 / camera1 的稳定路径
./run.sh check                         验证双路 30 对图像和时间差
./run.sh calibrate                     新一轮标定，通过基本质量检查后激活
./run.sh live                          RAFT-Stereo 默认 640 宽，左键测距，S 保存当前分辨率点云
./run.sh live --matcher sgbm           SGBM 默认 480 宽预览，S 按最高 1280 宽重算并保存
./run.sh sample                        历史样例生成深度和点云
./run.sh cloud [输出目录或PLY] [--max-depth 5] 用 CloudCompare 查看 Z 深度
./run.sh cloud [输出目录或PLY] --all     用 CloudCompare 查看全部有效点
./run.sh cloud-mpl [输出目录]           原 Matplotlib 彩色点云查看器
HELP
    ;;
  *) echo "未知命令：$action；运行 ./run.sh help。" >&2; exit 2 ;;
esac
