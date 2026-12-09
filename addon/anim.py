"""Keyframing helpers for modifier inputs (legacy and Blender 5 slotted/layered actions)."""
from __future__ import annotations

from . import gn


def _fcurve_collection(obj):
    """The fcurve collection of the object's action (or None)."""
    ad = obj.animation_data
    if ad is None or ad.action is None:
        return None
    act = ad.action
    coll = getattr(act, "fcurves", None)
    if coll is not None:
        return coll
    from bpy_extras import anim_utils  # Blender 5: layered actions
    cb = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
    return cb.fcurves if cb else None


def _find(obj, path):
    coll = _fcurve_collection(obj)
    if coll is None:
        return None, None
    for fc in coll:
        if fc.data_path == path:
            return coll, fc
    return coll, None


def input_path(obj, mod_name, identifier):
    return gn.input_path(mod_name, identifier, gn.uses_new_api(obj.modifiers[mod_name]))


def clear_animation(obj, mod_name, identifier):
    coll, fc = _find(obj, input_path(obj, mod_name, identifier))
    if fc is not None:
        coll.remove(fc)


def key_series(obj, mod_name, identifier, keys, interpolation):
    """Replace the animation of one modifier input by `keys` = [(frame, value), ...]."""
    path = input_path(obj, mod_name, identifier)
    clear_animation(obj, mod_name, identifier)
    mod = obj.modifiers[mod_name]
    for frame, value in keys:
        gn.set_input(mod, identifier, value)
        obj.keyframe_insert(data_path=path, frame=frame)
    _, fc = _find(obj, path)
    if fc is not None:
        for kp in fc.keyframe_points:
            kp.interpolation = interpolation
    return path
