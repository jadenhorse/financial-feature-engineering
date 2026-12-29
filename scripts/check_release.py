"""Offline unit tests and installed-wheel smoke test; no customer data needed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv


def run(*args, cwd, env, capture=False):
    return subprocess.run([str(arg) for arg in args], cwd=cwd, env=env,
                          check=True, text=True, capture_output=capture).stdout


def main():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    env.update(PIP_NO_INDEX="1", PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    run(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v", cwd=root, env=env)
    with tempfile.TemporaryDirectory(prefix="ffe-release-") as tmp:
        work = Path(tmp)
        wheels = work / "wheels"
        run(sys.executable, "-m", "pip", "wheel", "--no-build-isolation",
            "--no-index", "--no-deps", "--wheel-dir", wheels, root, cwd=work, env=env)
        (wheel,) = wheels.glob("financial_feature_engineering-*.whl")
        isolated = work / "venv"
        venv.EnvBuilder(with_pip=True).create(isolated)
        binary_dir = isolated / ("Scripts" if os.name == "nt" else "bin")
        suffix = ".exe" if os.name == "nt" else ""
        python = binary_dir / ("python" + suffix)
        run(python, "-m", "pip", "install", "--no-index", "--no-deps", wheel,
            cwd=work, env=env)
        run(python, "-m", "pip", "check", cwd=work, env=env)
        version = run(python, "-c",
                      "import importlib.metadata as m, feature_engineering as f; "
                      "d=m.distribution('financial-feature-engineering'); "
                      "assert d.version == f.__version__ and not d.requires; "
                      "assert d.metadata['License-Expression'] == 'MIT'; "
                      "assert any(str(p).endswith('/licenses/LICENSE') for p in d.files); "
                      "assert f.TemporalFeatureGenerator(windows=[3]).generate([1, 2, 3])['trend_3']==1; "
                      "print(d.version)", cwd=work, env=env, capture=True).strip()
        executable = binary_dir / ("financial-feature-demo" + suffix)
        run(executable, "--help", cwd=work, env=env, capture=True)
        demo = json.loads(run(executable, cwd=work, env=env, capture=True))
        if not demo["synthetic"] or demo["temporal"]["trend_3"] != 100:
            raise RuntimeError("unexpected synthetic demo")
        generated = json.loads(run(executable, "--report", cwd=work, env=env, capture=True))
        expected = json.loads((root / "examples/sample_report.json").read_text(encoding="utf-8"))
        if generated != expected or not generated["synthetic"]:
            raise RuntimeError("sample report does not match the installed implementation")
        print(f"Release smoke passed: {version}, wheel metadata, imports and both CLI examples")


if __name__ == "__main__":
    main()
