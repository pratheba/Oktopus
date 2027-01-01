"""Optional standalone radial material-coordinate deformation for shape_transform."""
import numpy as np


def prepare_radial_profiles(handle, specs):
    if not isinstance(specs, dict):
        raise TypeError('radial_scaling must be a mapping by exact curve name')
    curves = {str(c.name): c for c in handle.curves}
    profiles = {}
    for name, spec in specs.items():
        if name not in curves:
            raise ValueError(f'Unknown radial_scaling curve {name!r}; available: {list(curves)}')
        s, k = (np.asarray(spec[x], dtype=np.float64) for x in ('coords', 'scales'))
        if (s.ndim != 1 or k.shape != s.shape or len(s) < 2 or
                not np.all(np.isfinite(s)) or not np.all(np.isfinite(k)) or
                s[0] != 0 or s[-1] != 1 or np.any(np.diff(s) <= 0) or np.any(k <= 0)):
            raise ValueError('radial_scaling requires sorted coords from 0 to 1 and positive finite scales')
        if np.all(k == 1):
            continue
        curve = curves[name]
        # Enlarge only the search support, never the trained radius or frames.
        # A constant maximum factor makes interpolation of the old support exact.
        cover = max(1., float(k.max()))
        curve.core.key_cylinder_radius = np.asarray(curve.core.key_cylinder_radius) * cover
        curve.update()
        profiles[name] = (s, k, cover)
    return profiles


def radial_queries(data, indices, profile):
    """Pull world query radii back to the learned field and gate in old support."""
    s, k, cover = profile
    factor = np.interp(data['coords'], s, k)
    local = np.asarray(data['samples_local']).copy()
    local[:, 1:] /= factor[:, None]
    rho = np.asarray(data['rho']) / factor
    train = np.asarray(data['radius'])
    cyl = np.asarray(data['radius_cylinder']) / cover
    # calc_x_radius returns 1 for the archived localizer. The stored axial
    # coordinate includes +2*s-1; remove that before evaluating cylinder gate.
    axial = local[:, 0] - (2 * np.asarray(data['coords']) - 1)
    uv = local[:, 1:] * (train + 1e-12) / (cyl + 1e-12)
    keep = axial**2 + np.sum(uv**2, axis=1) <= 1.
    out = {key: value[keep] for key, value in data.items()}
    out['samples_local'] = local[keep]
    out['rho'] = rho[keep]
    out['rho_n'] = np.linalg.norm(local[keep, 1:], axis=1)
    out['radius_cylinder'] = cyl[keep]
    # Positive isotropic radial scaling preserves normalized angular coordinate.
    return out, indices[keep]
