from build import restore_package_dlls


def test_shared_dll_is_restored_in_every_package(tmp_path):
    site, internal = tmp_path / "site", tmp_path / "internal"
    for package in ("numpy.libs", "sentencepiece.libs", "unused.libs"):
        (site / package).mkdir(parents=True)
        (site / package / "shared.dll").write_bytes(b"x")
    (internal / "numpy.libs").mkdir(parents=True)
    (internal / "numpy.libs" / "shared.dll").write_bytes(b"x")
    (internal / "sentencepiece.libs").mkdir()

    restore_package_dlls(site, internal)

    assert (internal / "sentencepiece.libs" / "shared.dll").read_bytes() == b"x"
    assert not (internal / "unused.libs").exists()
