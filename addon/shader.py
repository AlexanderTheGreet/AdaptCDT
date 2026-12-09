"""Shader side: normal-map images and the `AdaptCDT_Normal_Blend` node group.

`disp_fade` (stored by the Geometry Nodes group) is the single source of truth:
  disp_fade = 1  -> Residual normal map only (geometry carries the macro shape)
  disp_fade = 0  -> Full normal map (the shader carries macro + micro detail)
"""
from __future__ import annotations

import numpy as np

SHADER_GROUP = "AdaptCDT_Normal_Blend"


def full_normal_map(height: np.ndarray, strength: float) -> np.ndarray:
    """uint8 [H, W, 3] tangent-space normal map from a [H, W] height map (wrap-around Sobel)."""
    h = height.astype(np.float32)
    p = lambda dx, dy: np.roll(np.roll(h, -dy, axis=0), -dx, axis=1)
    gx = (p(1, -1) + 2 * p(1, 0) + p(1, 1)) - (p(-1, -1) + 2 * p(-1, 0) + p(-1, 1))
    gy = (p(-1, 1) + 2 * p(0, 1) + p(1, 1)) - (p(-1, -1) + 2 * p(0, -1) + p(1, -1))
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.clip(np.round((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def make_image(bpy, name: str, rgb_u8: np.ndarray):
    """Create (or refresh) a packed, Non-Color RGBA image from uint8 [H, W, 3] data."""
    h, w, _ = rgb_u8.shape
    img = bpy.data.images.get(name)
    if img is not None and tuple(img.size) != (w, h):
        bpy.data.images.remove(img)
        img = None
    if img is None:
        img = bpy.data.images.new(name, w, h, alpha=False, float_buffer=False, is_data=True)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = rgb_u8.astype(np.float32) / 255.0
    img.colorspace_settings.name = "Non-Color"   # must precede pixel writes (it reloads the buffer)
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    img.update()
    return img


def ensure_blend_group(bpy):
    ng = bpy.data.node_groups.get(SHADER_GROUP)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(SHADER_GROUP, "ShaderNodeTree")
    ng.use_fake_user = True
    iface = ng.interface
    iface.new_socket("Full Normal Map", in_out="INPUT", socket_type="NodeSocketColor")
    iface.new_socket("Residual Normal Map", in_out="INPUT", socket_type="NodeSocketColor")
    s = iface.new_socket("Strength", in_out="INPUT", socket_type="NodeSocketFloat")
    s.default_value = 1.0
    iface.new_socket("Normal", in_out="OUTPUT", socket_type="NodeSocketVector")
    n, l = ng.nodes, ng.links
    gin = n.new("NodeGroupInput")
    gin.location = (-700, 0)
    gout = n.new("NodeGroupOutput")
    gout.location = (700, 0)
    attr = n.new("ShaderNodeAttribute")
    attr.attribute_type = "GEOMETRY"
    attr.attribute_name = "disp_fade"
    attr.location = (-700, 250)
    nm_full = n.new("ShaderNodeNormalMap")
    nm_res = n.new("ShaderNodeNormalMap")
    nm_full.location, nm_res.location = (-400, 100), (-400, -150)
    l.new(gin.outputs["Full Normal Map"], nm_full.inputs["Color"])
    l.new(gin.outputs["Residual Normal Map"], nm_res.inputs["Color"])
    l.new(gin.outputs["Strength"], nm_full.inputs["Strength"])
    l.new(gin.outputs["Strength"], nm_res.inputs["Strength"])
    mix = n.new("ShaderNodeMix")
    mix.data_type = "VECTOR"
    mix.location = (0, 0)
    l.new(attr.outputs["Fac"], mix.inputs["Factor"])
    vec_in = [s for s in mix.inputs if s.type == "VECTOR" and s.name in ("A", "B")]
    l.new(nm_full.outputs["Normal"], vec_in[0])   # fade 0 -> full
    l.new(nm_res.outputs["Normal"], vec_in[1])    # fade 1 -> residual
    norm = n.new("ShaderNodeVectorMath")
    norm.operation = "NORMALIZE"
    norm.location = (300, 0)
    vec_out = [s for s in mix.outputs if s.type == "VECTOR"][0]
    l.new(vec_out, norm.inputs[0])
    l.new(norm.outputs["Vector"], gout.inputs["Normal"])
    return ng
