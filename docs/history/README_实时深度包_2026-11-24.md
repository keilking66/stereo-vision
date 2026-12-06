# USB 双目视觉

适用于 Linux 和两台 V4L2 USB 相机。程序使用 OpenCV remap 做 ERP 校正，默认用 RAFT-Stereo 实时权重进行 640×360 匹配，可点选测距并保存真实颜色点云。包内含 RAFT-Stereo 推理源码、实时权重和 Middlebury 权重。

## 安装

在解压后的 `双目视觉` 目录运行。原开发环境使用 Python 3.10。Linux 需要 Python 的 venv 模块和图形桌面。下列命令安装 CPU 版 PyTorch。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
bash run.sh setup
```

## 随包标定参数
     
当前轮次为 `run_88bqka7t`，参数位于 `calibration_runs/run_88bqka7t/camera_parameters/`。四个 DAT 文件包含两台相机各自的内参、畸变和姿态；`stereo_calibration.yaml` 包含双目相对旋转、平移、校正投影和误差报告。标定基线为 4.2941 cm，原始采集分辨率为 1280×720。活动参数指针使用包内相对路径。

如果沿用原装支架、同一对镜头、左右顺序、焦点和原 USB 绑定，可先运行 `bash run.sh check`，再运行 `bash run.sh live`。换电脑时先用 `bash run.sh devices` 核对 USB 路径。实时入口会核对绑定与标定报告。若使用自己的相机或重新安装了支架，按下节采集和标定。

## 绑定相机和标定

先固定支架并接好两台相机。运行 `bash run.sh devices` 找出两个镜头各自的采集节点。下面的设备号是示例，执行时替换为本机结果。

```bash
bash run.sh configure /dev/video0 /dev/video2
bash run.sh check
bash run.sh calibrate
```

配置文件是 `calibration_settings.local.yaml`。默认采集 1280×720，标定板为 7 列 × 6 行的对称圆点板，相邻圆心距 1 cm。请核对自己的板型和点距，并按相机支持的曝光、对焦等控制项调整 `capture_controls`。标定中按 S 采集，按 Q 结束当前阶段。通过质量检查后会生成自己的活动参数。

## 预览和保存

```bash
bash run.sh live
```

左键点击左图或深度图，窗口显示前向深度 Z 和相对左相机的直线距离 r，单位为米。S 将原图、深度和 RGB 点云保存到 `depth_output/live/`，Q 或 Esc 退出。实时入口默认 6 个 OpenMP 线程，可通过 `OMP_NUM_THREADS` 调整。

在 CloudCompare 中直接打开采集目录的 `point_cloud.ply` 可看原图颜色。按深度着色时运行 `bash run.sh cloud depth_output/live/实际采集目录 --all`。CloudCompare 需单独安装。

## 测试与样例

```bash
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q tests
```

几何、点选和 PLY 测试可直接运行。依赖历史照片、圆心或标定报告的回归用例会提示跳过。`run.sh sample` 和演示网页构建脚本的默认输入来自历史采集，发送版已移除这些输入。

项目及上游模型源码的许可证分别见 `LICENSE` 和 `deployment/RAFT-Stereo/LICENSE`。
