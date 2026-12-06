"""把原版 RAFT-Stereo 的水平视差转换为本项目使用的有符号视差。"""

import sys
from types import SimpleNamespace

import cv2 as cv
import numpy as np


class RaftMatcher:
    def __init__(self, directory, iterations=None, variant='realtime'):
        if variant not in ('realtime', 'middlebury'):
            raise ValueError(f'未知的 RAFT-Stereo 权重：{variant}')
        realtime = variant == 'realtime'
        source = directory / 'RAFT-Stereo'
        weights = directory / 'models' / f'raftstereo-{variant}.pth'
        if not (source / 'core' / 'raft_stereo.py').is_file() or not weights.is_file():
            raise RuntimeError(f'找不到 RAFT-Stereo 源码 {source} 或权重 {weights}。')
        try:
            import torch
        except ImportError as error:
            raise RuntimeError('请在项目 Python 环境中安装 CPU 或 CUDA 版 PyTorch。') from error
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if iterations is None:
            iterations = 7 if realtime else 32
        self.iterations = iterations
        self.checkpoint = weights.name
        sys.path.insert(0, str(source))
        try:
            from core.raft_stereo import RAFTStereo
            from core.utils.utils import InputPadder
        finally:
            sys.path.pop(0)
        settings = SimpleNamespace(
            hidden_dims=[128] * 3, corr_implementation='reg',
            corr_levels=4, corr_radius=4, n_downsample=3 if realtime else 2,
            n_gru_layers=2 if realtime else 3, shared_backbone=realtime,
            slow_fast_gru=realtime, context_norm='batch',
            mixed_precision=self.device.type == 'cuda',
        )
        self.torch = torch
        self.padder = InputPadder
        self.model = RAFTStereo(settings)
        state = torch.load(weights, map_location='cpu', weights_only=True)
        self.model.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()})
        self.model.to(self.device).eval()

    def __call__(self, images, masks, axis, sign):
        if not sign:
            raise ValueError('标定参数的基线为零。')
        # 转成模型所需的横向正视差，同时保留相机 0 作为深度的参考视角。
        if axis == 1:
            images = [cv.transpose(image) for image in images]
            masks = [mask.T for mask in masks]
        if sign < 0:
            images = [cv.flip(image, 1) for image in images]
            masks = [mask[:, ::-1] for mask in masks]

        first, second = [cv.cvtColor(image, cv.COLOR_BGR2RGB) for image in images]
        # 翻转后交换输入跑反向匹配，正反向共用一次批推理。
        batch = [np.stack([first, second[:, ::-1]]), np.stack([second, first[:, ::-1]])]
        tensors = [self.torch.from_numpy(item).permute(0, 3, 1, 2).to(self.device, dtype=self.torch.float32)
                   for item in batch]
        pad = self.padder(tensors[0].shape, divis_by=32)
        with self.torch.inference_mode():
            _, flow = self.model(*pad.pad(*tensors), iters=self.iterations, test_mode=True)
        direct, reverse = -pad.unpad(flow)[:, 0].float().cpu().numpy()
        reverse = reverse[:, ::-1]
        row, col = np.indices(direct.shape)
        match_x = col - direct
        width = direct.shape[1]
        in_bounds = (match_x >= 0) & (match_x <= width - 1)
        match_col = np.rint(np.where(in_bounds, match_x, 0)).astype(np.int32)
        reverse_at_match = reverse[row, match_col]
        valid = masks[0] & in_bounds & masks[1][row, match_col]
        valid &= (direct > 0) & (reverse_at_match > 0)
        valid &= np.abs(direct - reverse_at_match) <= 1.5
        if sign < 0:
            direct = -direct[:, ::-1]
            valid = valid[:, ::-1]
        if axis == 1:
            return direct.T.copy(), valid.T.copy()
        return np.ascontiguousarray(direct), np.ascontiguousarray(valid)
