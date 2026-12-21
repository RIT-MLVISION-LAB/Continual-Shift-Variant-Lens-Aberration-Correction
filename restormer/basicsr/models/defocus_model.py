import os
import sys

import torch

from basicsr.models.image_restoration_model import ImageCleanModel
from basicsr.utils import get_root_logger

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from physics.degrade import DefocusDegrader, load_noise  # noqa: E402
from physics.psf_bank import load_bank  # noqa: E402


class DefocusCleanModel(ImageCleanModel):
    """ImageCleanModel whose training pairs are synthesised on the GPU (D-pipe).

    The train loader yields clean `patch + psf_size` crops; every sample gets a
    level drawn uniformly from `degradation.levels` (one level = expert, several
    = AiO on an anchor subset), is blurred with that measured PSF, noised and
    quantised, and centre-cropped to the patch. Validation uses the fixed sets
    written by tools/make_eval_sets.py through the normal paired path.

    Config block:
        degradation:
          psf_dir: ../psf-processing/multifocus_psfs/psf_128
          psf_size: 128
          psf_channel_order: bgr
          levels: [f4]
          noise: ../configs/defocus/noise.json     # null = noise-free ablation
    """

    def __init__(self, opt):
        super().__init__(opt)
        d = opt['degradation']
        bank = load_bank(d['psf_dir'], d['levels'], d['psf_size'], d.get('psf_channel_order', 'bgr'))
        self.degrader = DefocusDegrader(bank, noise=load_noise(d.get('noise'))).to(self.device)
        self.levels = list(d['levels'])
        if self.is_train:
            crop = opt['datasets']['train']['crop_size']
            patch = opt['datasets']['train']['gt_size']
            assert crop == patch + d['psf_size'], f'crop_size {crop} must equal gt_size + psf_size'
        get_root_logger().info(
            f'D-pipe: levels {self.levels}, psf {d["psf_size"]}px from {d["psf_dir"]}, '
            f'noise (a, b) = {self.degrader.noise}, kernel sums '
            f'{bank.sum(axis=(2, 3)).min():.6f}..{bank.sum(axis=(2, 3)).max():.6f}')

    def feed_train_data(self, data):
        gt = data['gt'].to(self.device, non_blocking=True)
        ids = torch.randint(self.degrader.num_psfs, (gt.shape[0],), device=self.device)
        self.lq, self.gt = self.degrader(gt, ids)
        if self.mixing_flag:
            self.gt, self.lq = self.mixing_augmentation(self.gt, self.lq)
