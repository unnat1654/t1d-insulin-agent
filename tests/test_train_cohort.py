from src.shared.types import ADULT_PATIENTS, ADOLESCENT_PATIENTS, CHILD_PATIENTS
from src.training.train_cohort import _sample_cohort, _to_zip_path


def test_sample_cohort_builds_stratified_size_and_membership():
    cohort = _sample_cohort(n_per_group=5, seed=123)

    assert len(cohort) == 15
    assert sum(p in CHILD_PATIENTS for p in cohort) == 5
    assert sum(p in ADOLESCENT_PATIENTS for p in cohort) == 5
    assert sum(p in ADULT_PATIENTS for p in cohort) == 5


def test_to_zip_path_adds_extension_once():
    assert _to_zip_path("checkpoints/model") == "checkpoints/model.zip"
    assert _to_zip_path("checkpoints/model.zip") == "checkpoints/model.zip"

