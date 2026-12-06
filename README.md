# 用 Python 和 OpenCV 做双目相机标定

## 当前入口

- **交互演示**：浏览器打开 [demo/stereo_erp_demo.html](demo/stereo_erp_demo.html)，可看ERP校正、距离换算和点云。
- **实时深度**：在原机运行 `bash live_depth.sh`；换支架后须重新标定并独立验收。
- **保留的基准数据**：`calibration_runs/run_qv_duiw4/`，包含当前参数、32张单目照片、20对双目照片和RAFT离线结果。这是旧支架数据。
- **现场诊断**：`diagnostics/basic_check_20261123_213019/`，保留原图、报告和复现脚本。
- **转发协作包**：[deliverables/双目项目_协作资料_2026-11-23.zip](deliverables/双目项目_协作资料_2026-11-23.zip)，不含后来完成的HTML；演示页可另行单独转发。
- **历史参数**：[deliverables/历史标定参数_2026-11-24.zip](deliverables/历史标定参数_2026-11-24.zip)，仅用于回溯，不是当前运行参数。

2026-11-24已清理重复解压目录、旧预览、截图、缓存和空目录。原图、当前参数、未提交代码及Git历史均保留；清理记录见 [清理记录_2026-11-24.md](清理记录_2026-11-24.md)。

这个项目用 Python 和 OpenCV 标定两台相机。标定后，可以根据同一个物点在两张图中的位置，用三角测量求出它的三维坐标。

本项目用黑点板做标定，支持横竖对齐和错行排列。想了解原理，可以读作者的教程。[双目标定与三角测量](https://temugeb.github.io/opencv/python/2021/02/02/stereo-camera-calibration-and-triangulation.html)

采集沿用云效 IMCA 仓库 `bd5f27c` 的 `calibration/capture.cpp` 按键方式。内参使用 Temuge 开源版的 OpenCV 默认求解设置，由程序拟合 `k3`。双目沿用 Temuge 开源版固定内参后求外参的设置。

## 准备工作

在终端进入仓库目录。准备一块平整的黑点标定板，让两台相机能同时看清整个点阵。

### 安装依赖

原作者使用 Python 3.8，只在 Linux 上测试过。其他 Python 版本的兼容性需要自行验证。

依赖包括 OpenCV、PyYAML 和 SciPy。SciPy 用于三角测量。

```bash
pip3 install -r requiements.txt
```

### 填写相机设置

运行前先编辑 [calibration_settings.yaml](calibration_settings.yaml)。

| 配置项 | 怎么填 |
| --- | --- |
| `camera0`、`camera1` | 可填设备编号，或填 `/dev/v4l/by-path/` 下固定 USB 端口的路径。当前两台相机报告相同序列号，使用 USB 端口固定编号。互换插口时也要更新相机对应关系。 |
| `frame_width`、`frame_height` | 填两台相机都支持的宽度和高度。标定结果对应这组分辨率。 |
| `capture_fourcc`、`capture_fps` | 指定相机端的传输格式和帧率。这里用 `MJPG`、`30`，双路 1280×720 实测可达每路约 30 帧/秒。程序会检查驱动协商的结果。 |
| `view_resize` | 两路预览在一个屏幕上放不下时，可以填 `2`，让预览的长宽缩到一半。保存的照片仍是采集分辨率。 |

### 填写黑点板规格

当前配置是 7 列 6 行的整齐点阵，横向和纵向点距均为 1 厘米。按实物测量结果核对以下五项。

| 配置项 | 怎么填 |
| --- | --- |
| `circle_grid_layout` | 黑点横竖对齐填 `symmetric`，相邻两行沿横向交替错开半个同排点距填 `asymmetric`。 |
| `circle_grid_columns`、`circle_grid_rows` | 分别填每行黑点数和总行数。 |
| `circle_grid_column_spacing_cm` | 同一行内相邻两点的中心距，单位为厘米。可以跨多个点测量，再除以间隔数。 |
| `circle_grid_row_spacing_cm` | 相邻两行的**垂直**距离，单位为厘米。对于错行点阵，量两行之间的高度差。 |

例如，实测 8 毫米就填 `0.8`。点距决定了算出的平移和三维坐标的尺度。拍照片时保留点阵四周的白边。检查左右图对时，两张图上标记 `O` 的位置应对应板上的同一个点，否则按 `s` 跳过该组。

## 操作步骤

先把两台相机固定在最终使用的位置。标定后要保持两台相机的相对位置和角度。如果只调整了相机之间的安装位置和角度，且镜头和采集设置保持一致，可以从第 3 步重新做双目标定。

在仓库目录运行：

```bash
python3 calib.py calibration_settings.yaml
```

每次运行都会创建一个独立的 `calibration_runs/run_*` 目录，照片和结果保存在该目录下。

### 第 1 步：分别给两台相机拍标定图

预览会用绿色圆圈标出识别到的圆心。每摆稳一个姿势就按一次 **S**，当前照片会保存到本轮的 `frames`。照片张数由你决定，拍够后按 **Q** 结束当前相机。第一台结束后切到第二台，第二台结束后开始逐图检查。按 **Esc** 中止整轮。

每存完一张，就把板换到画面里的另一个位置。板离相机的距离要让图案清楚可见，保存照片时把板停稳。

### 第 2 步：计算每台相机的内参

程序按编号逐张读取照片并显示检测结果。按回车继续，按 **S** 跳过当前照片。识别到完整点阵且通过审核的照片参与计算。

检测不到时，检查光照、标定板是否完整入镜，以及配置里的排列和点数是否正确。

终端显示参与拟合的照片数、重投影 RMS 和平均误差。仅改变相机摆放位置时，可以沿用镜头和采集设置相同的内参。

### 第 3 步：同时给两台相机拍标定图

让两台相机都看见完整的标定图案。每次把板停稳后按一次 **S** 保存一对，再换一个位置或角度。拍够后按 **Q** 结束采集，开始逐对检查和标定。

左右图片会成对存到 `frames_pair`，每对共用一个编号。

### 第 4 步：计算两台相机之间的旋转和平移

程序读取左右图对，计算旋转矩阵 `R` 和平移向量 `T`。这两个参数描述怎么把相机 0 坐标系里的点转换到相机 1 坐标系。

两张图均识别到完整点阵的图对才参与计算。检查两张图上的 `O` 是否对应板上的同一个点，顺序不一致时按 **S** 跳过整对。

计算完会得到 `R` 和 `T`。终端同时显示校正后对应圆心的对齐误差和计算出的基线。建议用尺量两个镜头中心的距离，与计算出的基线对照，再用新拍的照片独立检查校正。

### 第 5 步：保存双目外参

为了表达三角测量得到的三维坐标，需要选定一个统一的参考坐标系。程序默认使用相机 0 的坐标系作为世界坐标系。

![相机 0 的坐标系](https://docs.opencv.org/4.x/pinhole_camera_model.png)

这样，世界坐标系到相机 0 的旋转是单位矩阵，平移是零向量。上一步得到的 `R` 和 `T` 则是从世界坐标系到相机 1 的旋转和平移。三角测量得到的坐标也就以相机 0 为参考。

本轮的 `camera_parameters` 目录保存两台相机的内参和外参 `.dat` 文件，以及 `stereo_calibration.yaml`。YAML 包含内参、畸变、旋转、以厘米为单位的平移、双目校正矩阵和每张或每对照片的误差。想看如何用内外参做三角测量，可以参考作者的另一个项目。[bodypose3d](https://github.com/TemugeB/bodypose3d)

最后，程序在左右画面上显示一组向前移动了 60 厘米的坐标轴。原作者用卷尺在 60 厘米处做了目视检查。这个画面可供粗看对齐情况，标定精度仍要结合 RMSE 判断，原作者建议小于 0.5 像素。

如果没有看到预期的坐标轴，先检查前面的步骤。如果只在相机 0 里看得到，可以调整代码里的 `_zshift`，把坐标轴移到两台相机都能看到的位置。

## 用已拍照片重算

使用保留轮次里的 `frames` 和 `frames_pair` 离线重算。程序会按文件编号配对，输出到一个新的标定目录。离线模式自动采用检测成功的图像，不恢复原先人工跳过的选择。

```bash
python3 calib.py calibration_settings.yaml --offline calibration_runs/run_qv_duiw4
```

要重算某一轮采集，在 `--offline` 后追加对应的 `calibration_runs/run_*` 目录路径。

## 只重做双目图对

两台相机、各自的焦距设置和采集分辨率都与上一轮一致时，可以沿用内参，直接从双路预览开始。

```bash
python3 calib.py calibration_settings.yaml \
  --reuse-intrinsics calibration_runs/run_qv_duiw4/camera_parameters/stereo_calibration.yaml
```

每个姿势把板停稳后按 **S** 保存一对，拍够后按 **Q**。检查两张图的 `O` 是否在板上的同一个点，错误图对可按 **S** 跳过。终端会报告基线、圆心的对齐误差和校正后仍同时在两张图里的圆心数量。

如果图对已经拍好，可在同一条命令末尾加上 `--offline` 和保存 `frames_pair` 的目录来重算。

## 用已保存的参数生成深度图

当前保留了 `run_qv_duiw4` 的参数和对应照片，基线约 3.80 厘米。`depth.py` 默认读取该轮次；运行下面命令可用 SGBM 密集模式处理第 0 对照片。新支架需要另外生成、显式指定新的标定参数。

```bash
python3 depth.py --pair 0 --dense-preview --min-disparity -80 --num-disparities 80
```

输出保存在 `depth_output`。脚本只保留通过左右一致性检查的匹配，黑色区域表示没有有效深度，`depth_m.npy` 中对应的值为 `NaN`。可以用 `--min-disparity` 和 `--num-disparities` 指定已知的视差范围。距离需要用实物验证。

### 实时预览

当前双摄可用 [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) 的官方实时权重生成深度。用本机已配置的 CUDA 环境，读取 `run_qv_duiw4` 的标定参数。

```bash
bash live_depth.sh
```

两台相机都用 1280×720、MJPG、30 fps，做完校正后送入模型的图像为 480×270。窗口中的 `dt` 是一对图像的 V4L2 时间戳差，`valid` 是通过左右匹配一致性检查的像素比例。按 **Q** 或 **Esc** 退出。

在线深度和双目拍标定图共用 `calibration_settings.yaml` 的采集设置。两路手动曝光均为 10 毫秒，白平衡均为 4600 K，并固定增益、亮度和对焦。程序按驱动时间戳配对，超过 15 毫秒的帧不送进模型。相机驱动将时间戳标记为曝光开始，实际同刻曝光需相机支持共享硬件触发。相同亮度设置下，镜头与传感器的差异仍可能使画面明暗不同。

#### SGBM 预览

接好两台相机后，以下命令用 `run_qv_duiw4` 持续取帧，输出480×270深度。左侧是相机0校正画面，右侧是深度；按Q或Esc退出。视差参数是旧支架的试跑值，换架后需重新核对。

```bash
python3 depth.py --live --dense-preview \
  --parameters calibration_runs/run_qv_duiw4/camera_parameters \
  --min-disparity -80 --num-disparities 80
```

## 彩蛋

作者的编程搭档是仓鼠 Milky。它会来找吃的、爬到作者腿上，也会在桌上跑来跑去。

![作者的仓鼠 Milky](https://user-images.githubusercontent.com/36071915/175040471-e5636e11-a796-4844-a20d-8d7387332b52.png)
