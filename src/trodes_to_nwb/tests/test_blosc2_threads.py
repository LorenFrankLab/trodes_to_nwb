import blosc2
import pytest

from trodes_to_nwb.blosc2_threads import releasing_gil


@pytest.fixture(params=[False, True], ids=["held", "released"])
def setting_before(request):
    """The process-wide setting of blosc2 before the test, which is put back after it."""
    original = blosc2.set_releasegil(request.param)
    yield request.param
    blosc2.set_releasegil(original)


def current_setting() -> bool:
    # set_releasegil returns the setting it replaces
    setting = blosc2.set_releasegil(True)
    blosc2.set_releasegil(setting)
    return setting


def test_gil_stays_released_until_the_last_use_ends(setting_before):
    first, second = releasing_gil(), releasing_gil()
    first.__enter__()
    second.__enter__()
    assert current_setting() is True
    first.__exit__(None, None, None)
    assert current_setting() is True
    second.__exit__(None, None, None)
    assert current_setting() is setting_before


def test_setting_is_put_back_after_an_error(setting_before):
    with pytest.raises(OSError):
        with releasing_gil():
            raise OSError
    assert current_setting() is setting_before
