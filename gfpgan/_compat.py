"""Keep basicsr 1.4.2 and facexlib 0.3.0 working with current PyTorch releases.

basicsr imports ``torchvision.transforms.functional_tensor``, which torchvision
removed in 0.17. This recreates the one function basicsr needs from it, so the
installed package does not have to be edited by hand. Import it before basicsr.
"""
import hashlib
import importlib
import sys
import types
from contextlib import contextmanager

import torch

try:
    import distutils  # noqa: F401
except ModuleNotFoundError:
    # Python 3.12 removed distutils, which basicsr needs; setuptools has a copy
    import setuptools  # noqa: F401

_NAME = 'torchvision.transforms.functional_tensor'

try:
    importlib.import_module(_NAME)
except ModuleNotFoundError:
    from torchvision.transforms.functional import rgb_to_grayscale

    _module = types.ModuleType(_NAME)
    _module.rgb_to_grayscale = rgb_to_grayscale
    sys.modules[_NAME] = _module

# The model files facexlib uses. They are in an old format that torch.load only
# reads with weights_only=False, which can run code stored in the file, so it is
# allowed for exactly these files and nothing else.
_TRUSTED_SHA256 = {
    '6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d',  # detection_Resnet50_Final.pth
    '3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2',  # parsing_parsenet.pth
}


@contextmanager
def load_facexlib_models():
    """Let facexlib load its known model files; refuse any other content."""
    original = torch.load

    def load(path, *args, **kwargs):
        with open(path, 'rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        if digest not in _TRUSTED_SHA256:
            raise RuntimeError(f'{path} is damaged or not the expected model. Delete it and start again.')
        kwargs['weights_only'] = False
        return original(path, *args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original
