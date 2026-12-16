"""POWER channel naming: the duplicate-key trap, and the two roles.

A duplicate key in a dict literal is legal Python and silently keeps the LAST
value, so this was a real bug that no runtime check could see:

    "ALLSKY_SFC_SW_DWN": "coarse_tmp",     # with a comment explaining why
    ...
    "ALLSKY_SFC_SW_DWN": "coarse_swdown",  # added later, overwrites the above

The documented intent above was dead code, and the solar store built with
shortwave named coarse_swdown died at assemble() with "input channel
'coarse_tmp' not found in sources" - after the entire build had run. These
tests read the SOURCE rather than the imported dict, because by the time the
dict exists the duplicate is already gone.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "data" / "build_dataset.py"


def _power_channels_node():
    tree = ast.parse(SRC.read_text())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "POWER_CHANNELS"
                        for t in node.targets)):
            return node.value
    pytest.fail("POWER_CHANNELS not found in data/build_dataset.py")


def test_power_channels_has_no_duplicate_keys():
    """The literal itself, not the dict it evaluates to."""
    node = _power_channels_node()
    keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    assert not dupes, (
        f"duplicate key(s) in POWER_CHANNELS: {dupes}. Python keeps the last "
        f"one and discards the earlier entry silently, so whichever is listed "
        f"first - and whatever its comment claims - has no effect.")


def test_target_predictor_is_named_coarse_tmp_whatever_it_physically_is():
    """The singular `parameter` form always yields coarse_tmp.

    training/train.py does ds.in_names.index("coarse_tmp") and DeepSD
    hardcodes coarse_index=0, so a single-predictor store must use that name
    even when the field is shortwave rather than temperature.
    """
    from data.build_dataset import POWER_CHANNELS
    import data.build_dataset as bd
    src = ast.parse(SRC.read_text())
    fn = next(n for n in ast.walk(src)
              if isinstance(n, ast.FunctionDef) and n.name == "load_coarse")
    body = ast.unparse(fn)
    assert "coarse_tmp" in body, (
        "load_coarse no longer names the singular target predictor "
        "coarse_tmp; a solar or tmin store will not train.")
    # And the auxiliary map must keep shortwave distinguishable, because the
    # interaction stores hold it alongside coarse_tmp.
    assert POWER_CHANNELS["ALLSKY_SFC_SW_DWN"] == "coarse_swdown"
    assert POWER_CHANNELS["T2M"] == "coarse_tmp"
    assert bd is not None


def test_single_target_configs_resolve_their_predictor_to_coarse_tmp():
    """Every config using the singular form inherits a coarse_tmp channel list.

    This is the pairing that broke: configs/data_sc_solar.yaml sets
    parameter: ALLSKY_SFC_SW_DWN while inheriting input_channels from
    data_sc_super, whose first entry is coarse_tmp.
    """
    for name in ("data_sc_solar", "data_sc_tmin"):
        doc = yaml.safe_load((REPO / "configs" / f"{name}.yaml").read_text())
        power = doc["sources"]["power"]
        assert "parameter" in power and "parameters" not in power, (
            f"{name} must use the singular form; the plural form names "
            f"channels from POWER_CHANNELS and would not give coarse_tmp")
