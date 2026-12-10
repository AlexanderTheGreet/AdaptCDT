"""Pure NumPy checks for the physical detail target (no Blender import)."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

_path=Path(__file__).resolve().parents[1]/"addon"/"sse.py"
_spec=importlib.util.spec_from_file_location("adaptcdt_detail_sse",_path)
sse=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sse)


def test_default_five_mm_target_and_scene_units():
    assert sse.detail_target_local(0.5,1.0,1.0)==0.005
    assert sse.detail_target_local(0.5,0.25,2.0)==0.01
    assert sse.detail_target_local(0.25,0.25,2.0)==0.005
    assert np.isclose(sse.detail_target_local(0.5,0.01,1.0),0.5)


def test_conservative_largest_instance_stretch():
    matrices=[np.diag([2.,1.,0.5]),np.diag([4.,2.,1.])]
    stretch=max(np.linalg.norm(m,ord=2) for m in matrices)
    assert sse.detail_target_local(0.5,1.,stretch)==0.00125


@pytest.mark.parametrize("values",[(0,1,1),(0.5,0,1),(0.5,1,0),(-1,1,1),(np.nan,1,1)])
def test_invalid_detail_target_rejected(values):
    with pytest.raises(ValueError):
        sse.detail_target_local(*values)
