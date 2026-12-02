"""A completed experiment must not silently satisfy a different study request."""
import pytest
from drive_gaussian_world.common import write_json
from scripts.run_phase2_study import verify_stage_config


def test_completed_stage_rejects_changed_conditions(tmp_path):
    recorded=dict(seed=42,model_options={'decoder':'projective','projection_samples':3})
    write_json(tmp_path/'config.json',recorded)
    write_json(tmp_path/'training_summary.json',{'status':'COMPLETED'})
    verify_stage_config(tmp_path,recorded)
    for replacement in [dict(seed=17),dict(model_options={'decoder':'projective'})]:
        with pytest.raises(ValueError,match='existing study config mismatch'):
            verify_stage_config(tmp_path,{**recorded,**replacement})
