import os
import random

from torch.utils import data as data

from basicsr.data.transforms import random_augmentation
from basicsr.utils import FileClient, imfrombytes, img2tensor


class Dataset_DefocusGT(data.Dataset):
    """GT-only training set for on-the-fly defocus degradation (D-pipe).

    Returns a random `crop_size` crop (= patch + psf_size, e.g. 352) of a clean
    512 tile, with dihedral augmentation applied to the GT only (D-aug): the
    PSF keeps its measured orientation, which DefocusCleanModel then applies on
    the GPU. Tiles are the existing <stem>-<i>.png grid; any stem listed in
    `exclude_list` (the 50 validation images) is dropped.

    Keys: dataroot_gt, crop_size, geometric_augs, exclude_list (optional), io_backend.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.crop = opt['crop_size']
        self.geometric_augs = opt.get('geometric_augs', True)

        excl = set()
        if opt.get('exclude_list'):
            with open(opt['exclude_list']) as f:
                excl = {ln.strip() for ln in f if ln.strip()}
        root = opt['dataroot_gt']
        names = sorted(n for n in os.listdir(root) if n.endswith('.png'))
        self.paths = [os.path.join(root, n) for n in names
                      if os.path.splitext(n)[0].rsplit('-', 1)[0] not in excl]
        self.num_excluded_tiles = len(names) - len(self.paths)
        self.num_source_images = len({os.path.basename(p).rsplit('-', 1)[0] for p in self.paths})

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
        path = self.paths[index % len(self.paths)]
        img = imfrombytes(self.file_client.get(path, 'gt'), float32=True)
        h, w = img.shape[:2]
        c = self.crop
        y0, x0 = random.randint(0, h - c), random.randint(0, w - c)
        img = img[y0:y0 + c, x0:x0 + c]
        if self.geometric_augs:
            img = random_augmentation(img)[0]
        return {'gt': img2tensor(img, bgr2rgb=True, float32=True), 'gt_path': path}

    def __len__(self):
        return len(self.paths)
