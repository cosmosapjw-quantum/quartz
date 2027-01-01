from copy import deepcopy
import pytest
from tools.v13 import a5_plan as a


def test_development_only():
    plan = a.load()
    assert len(plan["nodes"]) == 153 and len(plan["followup"]) == 5
    assert not plan["chess"]["unattended"]
    assert "A6REVIEW" in a.p.parent.prior.impact(plan, ["A5VALUE"])
    for key in ["unattended", "threshold_crossed"]:
        fake = deepcopy(plan)
        fake["chess"][key] = True
        with pytest.raises(ValueError):
            a.validate(fake)
