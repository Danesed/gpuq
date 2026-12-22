"""The Debian package: the files and places of install.sh, and who upgrades it."""
import os
import re
import shutil
import subprocess

import pytest

from gpuq import __version__, upgrade
from gpuq.ops import UserError
from test_security_r2 import dry_run, make_tree
from test_upgrade import gq, remote  # noqa: F401 - remote is a fixture

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


def test_the_version_is_the_same_everywhere():
    assert re.search(r'^version = "(.*)"$', read("pyproject.toml"), re.M).group(1) == __version__
    assert f"\n## {__version__}\n" in read("CHANGELOG.md")  # the text of the release


@pytest.mark.skipif(not shutil.which("dpkg-deb"), reason="needs dpkg-deb")
def test_the_package_has_the_files_of_install_sh(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("gpuq", "bin", "systemd", "packaging"):
        shutil.copytree(os.path.join(ROOT, name), src / name)
    shutil.copy(os.path.join(ROOT, "LICENSE"), src)
    subprocess.run([str(src / "packaging" / "build-deb.sh")], check=True, capture_output=True)
    deb = str(src / "dist" / f"gpuq_{__version__}_all.deb")
    out = subprocess.run(["dpkg-deb", "-c", deb], check=True, capture_output=True, text=True).stdout
    rows = [ln.split() for ln in out.splitlines()]
    assert {r[1] for r in rows} == {"root/root"}
    assert all(r[0][5] == r[0][8] == "-" for r in rows)  # only root can write
    files = {r[5][1:] for r in rows if r[0][0] == "-"}
    steps = [ln.split() for ln in dry_run(make_tree(tmp_path / "t"), tmp_path / "t").stdout.splitlines()
             if ln.startswith("+ install -m")]
    installed = {s[-1] + os.path.basename(s[-2]) if s[-1].endswith("/") else s[-1] for s in steps}
    code = {f for f in installed if f.startswith("/opt/")}
    assert len(code) > 20 and {f for f in files if f.startswith("/opt/")} == code | {"/opt/gpuq/VERSION"}
    assert {"/usr/bin/gq", "/usr/bin/gpuq", "/usr/lib/systemd/system/gpuq.service",
            "/usr/lib/systemd/system/gpuq-.slice.d/10-gpuq.conf"} <= files
    subprocess.run(["dpkg-deb", "-R", deb, str(tmp_path / "x")], check=True)
    for name in ("preinst", "postinst", "prerm", "postrm"):
        subprocess.run(["sh", "-n", str(tmp_path / "x" / "DEBIAN" / name)], check=True)
    assert upgrade.read_version_file(str(tmp_path / "x" / "opt" / "gpuq"))["package"] == "deb"


def test_a_package_is_not_upgraded_from_git(env, remote, tmp_path):  # noqa: F811
    url, _, main = remote
    (tmp_path / "opt" / "VERSION").write_text("version=9.9.9\ncommit=unknown\npackage=deb\n")
    out = gq(env, "version", "--repo", url)
    assert "installed as a deb package" in out and "gpuq_all.deb" in out and "sudo gq upgrade" not in out
    with pytest.raises((UserError, SystemExit, AssertionError)) as e:
        gq(env, "upgrade", "--repo", url, "--yes")
    assert "installed as a package" in str(e.value)
