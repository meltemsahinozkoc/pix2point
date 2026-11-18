"""Prespecified RGB-only appearance shifts in raw room point order."""
import hashlib
import json

import numpy as np

from baseline.data import rgb_noise_for_room

APPEARANCE_POLICY = {
    'version': 'appearance-v1',
    'input': 'Original uint8 point RGB /255, rounded to float32; XYZ and point order unchanged.',
    'gaussian': 'Historical rgb_noise_for_room(room_id,N,seed); clip(RGB+sigma*noise,0,1).',
    'brightness': 'One fixed scalar gain per condition: clip(RGB*gain,0,1).',
    'channelgain': 'Per-room channel gains 1+a*u, u iid Uniform[-1,1] (three draws); clip(RGB*g,0,1).',
    'spatialshade': 'Choose center uniformly from raw XYZ rows; std=maximum(std(XYZ,axis=0),1e-6). Draw width Uniform[0.75,1.5] and sign uniformly {-1,+1}. gain=1+sign*a*exp(-0.5*sum(((XYZ-center)/std)^2)/width^2). Multiply RGB and clip[0,1].',
    'rng': 'Gaussian retains historical RNG. Others: PCG64(default_rng) with little-endian integer from first8 SHA256 bytes of appearance-v1|family|seed|room_id. Severity omitted so levels share base draws. Spatial draw order: center row, width, sign.',
    'precision': 'Gaussian noise and RGB/gains float32; spatial geometry/std/exponential float64 then gain cast to float32.',
    'interpretation': 'Synthetic point-color appearance shifts; not a calibrated camera or illumination model.',
}


def conditions():
    result = [dict(id='clean', family='clean')]
    for sigma, code in ((.05, '005'), (.1, '010')):
        result += [dict(id=f'gaussian_s{code}_n{seed}', family='gaussian', sigma=sigma, seed=seed)
                   for seed in range(3)]
    result += [dict(id='brightness_g070', family='brightness', gain=.7),
               dict(id='brightness_g130', family='brightness', gain=1.3)]
    for family in ('channelgain', 'spatialshade'):
        for amplitude, code in ((.2, '020'), (.4, '040')):
            result += [dict(id=f'{family}_a{code}_n{seed}', family=family, amplitude=amplitude, seed=seed)
                       for seed in range(3)]
    return result


GRAPH_CONDITIONS = ('gaussian_s010_n0', 'channelgain_a040_n0', 'spatialshade_a040_n0')


def room_rng(room_id, family, seed):
    key = f'appearance-v1|{family}|{seed}|{room_id}'.encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))


def raw_rgb(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim != 2 or rgb.shape[1] != 3 or rgb.dtype != np.uint8:
        raise ValueError('Expected original uint8 RGB with shape (N,3)')
    return (rgb / 255.).astype(np.float32)


def apply_condition(room_id, xyz, rgb, condition):
    """Return full-room float32 RGB and the parameters used to generate it."""
    xyz = np.asarray(xyz)
    clean = raw_rgb(rgb)
    if xyz.shape != clean.shape or not np.isfinite(xyz).all() or len(xyz) == 0:
        raise ValueError('Expected finite nonempty XYZ matching original RGB rows')
    family = condition['family']
    params = dict(condition)
    if family == 'clean':
        return clean, params
    if family == 'gaussian':
        sigma, seed = condition['sigma'], condition['seed']
        if not np.isfinite(sigma) or sigma < 0 or type(seed) is not int or seed < 0:
            raise ValueError('Gaussian sigma/seed must be nonnegative')
        return np.clip(clean + sigma * rgb_noise_for_room(room_id, len(clean), seed), 0., 1.), params
    if family == 'brightness':
        gain = condition['gain']
        if not np.isfinite(gain) or gain < 0:
            raise ValueError('Brightness gain must be nonnegative and finite')
    elif family in ('channelgain', 'spatialshade'):
        amplitude, seed = condition['amplitude'], condition['seed']
        if not np.isfinite(amplitude) or not 0 <= amplitude <= 1 or type(seed) is not int or seed < 0:
            raise ValueError('Amplitude must be in [0,1] and seed nonnegative')
        rng = room_rng(room_id, family, seed)
        if family == 'channelgain':
            gain = (1 + amplitude * rng.uniform(-1., 1., 3)).astype(np.float32)
            params['channel_gains'] = gain.tolist()
        else:
            center_id = int(rng.integers(len(xyz)))
            width = float(rng.uniform(.75, 1.5))
            sign = int(rng.choice([-1, 1]))
            coordinates = np.asarray(xyz, dtype=np.float64)
            std = np.maximum(coordinates.std(axis=0), 1e-6)
            radius2 = np.square((coordinates - coordinates[center_id]) / std).sum(axis=1)
            gain = (1 + sign * amplitude * np.exp(-.5 * radius2 / width ** 2)).astype(np.float32)[:, None]
            params.update(center_raw_id=center_id, center_xyz=coordinates[center_id].tolist(),
                          xyz_std=std.tolist(), width=width, sign=sign)
    else:
        raise ValueError('Unknown appearance family: ' + str(family))
    result = np.clip(clean * gain, 0., 1.).astype(np.float32, copy=False)
    if result.shape != clean.shape or not np.isfinite(result).all():
        raise ValueError('Appearance transformation changed shape or produced nonfinite RGB')
    return result, params


def policy_digest():
    return hashlib.sha256(json.dumps(APPEARANCE_POLICY, sort_keys=True).encode()).hexdigest()
