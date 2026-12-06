import pytest

from quresal.selective_mckp import SelectiveMckpData


@pytest.fixture
def baseline_data():
    return SelectiveMckpData(
        2, 2, 4, (((8, 4), (3, 1)), ((7, 3), (2, 2))), "uncorrelated", 0.5, 7, "0.1.0"
    )
