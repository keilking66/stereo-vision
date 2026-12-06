# USB 双目视觉

适用于 Linux 和两台 V4L2 USB 相机。程序使用 OpenCV remap 做 ERP 校正，默认用 RAFT-Stereo 实时权重进行 640×360 匹配，可点选测距并保存真实颜色点云。包内含 RAFT-Stereo 推理源码、实时权重和 Middlebury 权重。

## 开发阶段与资料入口

这是 2026-12-06 从桌面现存文件整理的统一仓库，沿用原作者的 Git 历史。根目录采用后来版本的源码，旧版源码可按阶段标签查回；导入提交使用本次真实提交时间，标签中的日期表示材料阶段。

| 顺序 | 阶段标签 | 对应材料 |
| --- | --- | --- |
| 1 | `stage-2026-11-23-baseline` | 11 月 23 日协作包快照：标定、采集、SGBM/RAFT、旧支架样例与诊断 |
| 2 | `stage-2026-11-24-erp-demo` | 清理后的旧目录、离线 ERP 网页和历史打包材料 |
| 3 | `stage-2026-11-24-realtime` | 后来的实时深度、点选测距、彩色点云、新标定参数和两套模型权重 |

- [开发进度与导入说明](docs/ai/DESKTOP_IMPORT_2026-12-06.md)：阶段依据、已知缺项和后续维护入口。
- [逐文件来源及 SHA-256](docs/ai/import_manifest_2026-12-06.json)：桌面文件与 Git 中保存位置的对应关系。
- [原目录核对与清理记录](docs/ai/DESKTOP_CLEANUP_2026-12-06.md)：三个桌面原目录已核对后删除，本地继续使用这份统一仓库。
- [早期本地快照归档](https://github.com/keilking66/stereo-vision/tree/archive/local-snapshots-2026-12-06)：删除前额外恢复的 32 份源码与标定资料快照；独立保存，不作为当前活动标定。
- [历史 ERP 交互网页](demo/stereo_erp_demo.html)：使用 `run_qv_duiw4` 旧照片，下载后可离线打开。
- [原始分享资料](sharing/)：保留原来的网页、绘图文字、SGBM 点云和协作包。
- [历史交付 ZIP](deliverables/)：保留各份原包和历史参数，便于按原样转发。

`active_calibration.txt` 只指向 `run_88bqka7t`；旧样例仍是 `run_qv_duiw4`。相机支架、镜头、左右顺序或焦点变更后应重新核实标定。旧照片重放、标定拟合及网页展示均不能替代独立实距或真实相机同步验收。

## 安装

在本仓库根目录运行。原开发环境使用 Python 3.10。Linux 需要 Python 的 venv 模块和图形桌面。下列命令安装 CPU 版 PyTorch。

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

几何、点选和 PLY 测试可直接运行。本仓库已合并旧目录保留的 `run_qv_duiw4` 原始照片，可运行对应离线重放测试和 `run.sh sample`。缺少原始圆心数据或特定历史失败标定报告的用例仍会提示跳过。`run_88bqka7t` 仅保留发送版已有的参数和报告，未找到这轮原始标定照片。

项目及上游模型源码的许可证分别见 `LICENSE` 和 `deployment/RAFT-Stereo/LICENSE`。
