import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANNED = r"\b(tight|coil\w*|near miss\w*|starred|track record|early entry|sector desk|money flow)\b"


def test_no_banned_words():
    files = [ROOT / "docs/index.html", ROOT / "config/settings.yaml", ROOT / "backend/run.py", ROOT / "backend/backtest.py", ROOT / "backend/ledger.py", ROOT / "backend/swing_live.py"]
    for f in files:
        assert not re.search(BANNED, f.read_text(), re.I), f.name
