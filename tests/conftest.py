import pytest
import torch

from rmldnet.fixtures import make_fixture


@pytest.fixture(scope="session", autouse=True)
def small_thread_pool():
    torch.set_num_threads(2)


@pytest.fixture
def fixture_path(tmp_path):
    return make_fixture(tmp_path / "fixture")
