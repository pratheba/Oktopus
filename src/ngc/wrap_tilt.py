"""Configuration for accessory tilt relative to radial wrapping."""


def wrap_tilt_after_wrap(item):
    """Default to tilting the fitted accessory; preserve explicit legacy opt-outs."""
    if not item.get('wrap_radius', False):
        return False
    order = item.get('wrap_tilt_order')
    old = item.get('wrap_tilt_space')
    if old is not None:
        aliases = {'avatar': 'after_wrap', 'accessory': 'before_wrap'}
        old = aliases.get(str(old).lower())
        if old is None:
            raise ValueError("Invalid legacy wrap_tilt_space; use wrap_tilt_order")
    if order is None:
        order = old or 'after_wrap'
    else:
        order = str(order).lower()
        if old is not None and order != old:
            raise ValueError("Conflicting wrap_tilt_order and legacy wrap_tilt_space")
    if order not in ('after_wrap', 'before_wrap'):
        raise ValueError("wrap_tilt_order must be 'after_wrap' or 'before_wrap'")
    return order == 'after_wrap'
