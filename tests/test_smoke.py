from mini_kona.core import hello


def test_hello():
    result = hello()
    assert result
    assert "mini_kona" in result
