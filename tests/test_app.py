"""End-to-end checks of the API with the real model. Run: python -m pytest"""
import base64
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app import app  # noqa: E402
from backend.restoration import MAX_SIDE, restorer  # noqa: E402

PHOTOS = ROOT / 'inputs' / 'whole_imgs'
TWO_FACES = (PHOTOS / 'Blake_Lively.jpg').read_bytes()
FAMILY = (PHOTOS / '10045.png').read_bytes()


def post(data, name='photo.jpg', **form):
    return app.test_client().post('/restore', data={'image': (io.BytesIO(data), name), **form})


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def result(response):
    assert response.status_code == 200, response.json
    return decode(base64.b64decode(response.json['image'].split(',')[1]))


def png(image):
    return cv2.imencode('.png', image)[1].tobytes()


def difference(a, b):
    assert a.shape == b.shape
    return np.abs(a.astype(int) - b).mean()


@pytest.fixture(scope='module')
def solo():
    return result(post(TWO_FACES))


def test_restores_every_face_and_doubles_size(solo):
    height, width = decode(TWO_FACES).shape[:2]
    assert solo.shape == (height * 2, width * 2, 3)
    assert post(FAMILY).json['faces'] == 3


def test_simultaneous_photos_do_not_mix(solo):
    family = result(post(FAMILY))
    with ThreadPoolExecutor(4) as pool:
        got = [result(r) for r in pool.map(post, [TWO_FACES, FAMILY, TWO_FACES, FAMILY])]
    for image, expected in zip(got, [solo, family, solo, family]):
        assert difference(image, expected) < 1


def test_strength_zero_keeps_the_original_face(solo):
    original = cv2.resize(decode(TWO_FACES), None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    untouched = result(post(TWO_FACES, strength='0'))
    assert difference(untouched, original) == 0

    half = result(post(TWO_FACES, strength='0.5'))
    assert 0 < difference(half, original) < difference(solo, original)


def test_black_and_white_stays_black_and_white():
    gray = cv2.cvtColor(decode(TWO_FACES), cv2.COLOR_BGR2GRAY)
    image = result(post(png(gray)))
    assert np.ptp(image.astype(int), axis=2).max() == 0


def test_phone_photo_rotation_is_respected(solo):
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, to be shown rotated 90 degrees clockwise
    stored = Image.open(io.BytesIO(TWO_FACES)).convert('RGB').transpose(Image.Transpose.ROTATE_90)
    buffer = io.BytesIO()
    stored.save(buffer, 'JPEG', quality=95, exif=exif)
    assert result(post(buffer.getvalue())).shape == solo.shape


def test_large_photo_is_limited():
    large = cv2.resize(decode(TWO_FACES), (4900, 3248))
    response = post(cv2.imencode('.jpg', large)[1].tobytes())
    assert max(result(response).shape) == MAX_SIDE
    assert response.json['faces'] == 2


def test_no_face_is_reported():
    assert post(png(np.full((300, 400, 3), 120, np.uint8))).status_code == 422


@pytest.mark.parametrize('data', [b'', b'not an image', TWO_FACES[:200]])
def test_bad_files_are_rejected(data):
    assert post(data).status_code == 400


def test_bad_requests_are_rejected():
    assert app.test_client().post('/restore').status_code == 400
    assert post(TWO_FACES, strength='nan').status_code == 400
    assert post(TWO_FACES, strength='2').status_code == 400
    too_large = post(b'0' * (11 << 20))
    assert too_large.status_code == 413 and '10 MB' in too_large.json['error']


def test_model_failure_is_not_reported_as_success(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('out of memory')

    monkeypatch.setattr(restorer, 'gfpgan', fail)
    response = post(TWO_FACES)
    assert response.status_code == 500 and 'memory' not in response.json['error']


def test_health():
    assert app.test_client().get('/health').json == {'status': 'ready'}
