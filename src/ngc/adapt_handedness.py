"""Orientation policy for direct curve-to-curve accessory queries.

PWLA frames are right-handed (T, U, V), with V the transported reference
axis.  For a nondegenerate monotone arc map, opposite interval directions
reverse the axial orientation.  Reflecting U compensates for that reversal
while retaining V at zero rotation.  This is a material-coordinate policy,
not a change to the stored curve frames or to the axial interpolation.
"""
import math


def effective_transverse_flips(item):
    """Return (flip_u, flip_v) after the optional orientation correction.

    Manual flags are additional reflections (XOR), not overrides.  The
    legacy default leaves every previously fitted adaptation unchanged.
    No mutations: the same arguments may be used for many batches/replays.
    """
    flip_u = bool(item.get('flip_u', False))
    flip_v = bool(item.get('flip_v', False))
    if item.get('preserve_handedness', False):
        a, b, c, d = (float(item[key]) for key in
                      ('src_0', 'src_1', 'tgt_0', 'tgt_1'))
        if not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in (a, b, c, d)):
            raise ValueError('preserve_handedness requires finite interval endpoints in [0, 1]')
        if abs(b-a) <= 1e-12 or abs(d-c) <= 1e-12:
            raise ValueError('preserve_handedness requires nonzero source and target interval spans')
        reversed_axis = (b < a) != (d < c)
        flip_u = flip_u != reversed_axis
    return flip_u, flip_v
