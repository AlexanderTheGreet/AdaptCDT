"""Standalone Python/NumPy tests (no Blender). Run after `maturin develop --release` in core/."""
import numpy as np
import adaptcdt_core as ac


def quad(eps=0.002):
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
    return dict(
        positions=pos,
        normals=np.tile(np.array([0, 0, 1], np.float32), (4, 1)),
        loop_verts=np.arange(4, dtype=np.uint32),
        loop_uvs=pos[:, :2].copy(),
        poly_starts=np.array([0], np.uint32),
        poly_totals=np.array([4], np.uint32),
        poly_mat_ids=np.array([2], np.uint16),
        vert_epsilon=np.full(4, eps, np.float32),
    )


def groove(n=64):
    x = (np.arange(n) / n)[None, :].repeat(n, 0)
    return np.where(np.abs(x - 0.5) < 0.04, 0.0, 1.0).astype(np.float32)


def test_refines_groove():
    out = ac.process_mesh(**quad(), disp_map=groove(), disp_height_m=0.05, midlevel=0.5,
                          params=ac.Params(mask_falloff_m=0.1))
    pos, lv = out["out_positions"], out["out_loop_verts"]
    assert pos.dtype == np.float32 and pos.shape[1] == 3
    assert lv.dtype == np.uint32 and len(lv) % 3 == 0
    assert out["out_loop_uvs"].shape == (len(lv), 2)
    assert out["out_poly_mat_ids"].dtype == np.uint16 and (out["out_poly_mat_ids"] == 2).all()
    assert out["out_disp_mask"].shape == (len(pos),)
    assert len(lv) // 3 > 20
    assert np.all(pos[:, 2] == 0)                       # planar output
    assert out["out_disp_mask"].min() == 0 and out["out_disp_mask"].max() == 1


def test_flat_map_untouched():
    out = ac.process_mesh(**quad(), disp_map=np.full((16, 16), .5, np.float32), disp_height_m=0.05)
    assert len(out["out_loop_verts"]) == 6 and len(out["out_positions"]) == 4


def test_residual_normal_map():
    out = ac.process_mesh(**quad(), disp_map=groove(), disp_height_m=0.05,
                          params=ac.Params(compute_residual_normal=True))
    r = out["residual_normal_map"]
    assert r.dtype == np.uint8 and r.shape == (64, 64, 3)


def test_bad_input_raises():
    d = quad()
    d["normals"] = d["normals"][:3]
    for exc, kw in ((ValueError, d),):
        try:
            ac.process_mesh(**kw, disp_map=groove(), disp_height_m=0.05)
        except exc:
            continue
        raise AssertionError("expected ValueError")
    d = quad()
    d["positions"] = d["positions"].astype(np.float64)
    try:
        ac.process_mesh(**d, disp_map=groove(), disp_height_m=0.05)
    except TypeError:
        return
    raise AssertionError("expected TypeError")
