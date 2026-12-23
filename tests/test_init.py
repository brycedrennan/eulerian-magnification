import subprocess
import sys

import pytest


@pytest.mark.parametrize("program", ["eulerian-magnify", "script.py"])
def test_missing_opencv(program):
    code = f"import sys; sys.modules['cv2'] = None; sys.argv = ['/bin/{program}']; import eulerian_magnification.cli"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert 'pip install "eulerian-magnification[opencv]"' in result.stderr
    assert ("Traceback" in result.stderr) == (program == "script.py")
    assert len(result.stderr.splitlines()) == 1 or program == "script.py"
