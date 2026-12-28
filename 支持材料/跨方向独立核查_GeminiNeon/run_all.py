"""一键复现全部离线独立核查脚本（零网络依赖、纯相对路径）。"""
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
SCRIPTS = [
    "verify_thesis.py",
    "verify_paper8.py",
    "verify_paper5.py",
    "verify_paper4.py",
    "redteam_existing.py",
]

for sc in SCRIPTS:
    print(f"\n>>> Running {sc}")
    res = subprocess.run([sys.executable, str(BASE / sc)], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print(res.stderr)
        sys.exit(res.returncode)

print("=" * 60)
print(f"ALL {len(SCRIPTS)} PORTABLE VERIFICATION SCRIPTS PASSED!")
