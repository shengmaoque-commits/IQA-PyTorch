"""Check the SSIM documentation against the installed public CPU metric."""
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyiqa
import torch
from skimage.metrics import structural_similarity


def tensor(image):
    return torch.from_numpy(image.copy()).float()[None, None] / 255


def main():
    rng = np.random.default_rng(327)
    target = rng.integers(0, 256, size=(48, 64), dtype=np.uint8)
    noise = rng.integers(-12, 13, size=target.shape)
    noisy = np.clip(target.astype(int) + noise, 0, 255).astype(np.uint8)
    edge = target.copy()
    edge[:4] = 0
    pairs = {'identical': target, 'noise': noisy, 'top_border': edge, 'inverted': 255 - target}
    metric = pyiqa.create_metric('ssim', device='cpu', crop_border=0, downsample=False)
    rows = []
    for case, image in pairs.items():
        actual = metric(tensor(image), tensor(target)).item()
        reference = structural_similarity(image, target, data_range=255, gaussian_weights=True,
                                          sigma=1.5, win_size=11, use_sample_covariance=False,
                                          K1=0.01, K2=0.03)
        if case == 'inverted':
            assert actual == 0 and reference < 0, (case, actual, reference)
        else:
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-6)
        rows.append({'case': case, 'pyiqa': actual, 'scikit_image': float(reference)})
    report = {'seed': 327, 'images': rows,
              'mean_over_four_synthetic_cases': {k: sum(row[k] for row in rows) / len(rows)
                                                 for k in ('pyiqa', 'scikit_image')},
              'versions': {k: version(k) for k in ('pyiqa', 'torch', 'scikit-image', 'numpy', 'scipy')}}
    text = json.dumps(report, indent=2, allow_nan=False)
    Path('ssim-reference.json').write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
