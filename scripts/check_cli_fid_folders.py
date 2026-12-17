"""Exercise folder loading, feature aggregation and distance computation on CPU."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from pyiqa import pyiqa_cmd
from pyiqa.archs import fid_arch


class ColorFeatures(torch.nn.Module):
    def forward(self, batch):
        return batch.mean(dim=(2, 3))


def main():
    first = np.array([[0, 0, 0], [12, 0, 0], [0, 12, 0], [0, 0, 12]], dtype=np.uint8)
    second = np.vstack((first, [3, 3, 3])).astype(np.uint8)
    with TemporaryDirectory() as tmp:
        paths = []
        for name, pixels in [('target', first), ('ref', second)]:
            root = Path(tmp) / name
            root.mkdir()
            paths.append(str(root))
            for i, color in enumerate(pixels):
                Image.new('RGB', (32, 32), tuple(map(int, color))).save(root / f'{i}.png')
        sys.argv = ['pyiqa', 'fid_dinov2', '-t', paths[0], '-r', paths[1], '--device', 'cpu']
        with patch.object(fid_arch, 'DINOv2', ColorFeatures), patch.object(pyiqa_cmd, 'pprint') as output:
            pyiqa_cmd.main()
        score = output.call_args.args[0]['fid_dinov2']
        # The added point equals the mean, so the sample covariance scales by 3/4.
        expected = np.trace(np.cov(first.T)) * (1 - np.sqrt(3 / 4)) ** 2
        np.testing.assert_allclose(score, expected, atol=1e-6, rtol=0)
        print(f'4 vs 5 PNG files, mean RGB features: {score:.9f} (expected {expected:.9f})')


if __name__ == '__main__':
    main()
