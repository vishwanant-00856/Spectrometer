import ast, sys
from pathlib import Path

base = Path(__file__).parent

files = [
    'spectral_correction/__init__.py',
    'spectral_correction/config.py',
    'spectral_correction/models.py',
    'spectral_correction/signal_processing.py',
    'spectral_correction/peak_analysis.py',
    'spectral_correction/correction_engine.py',
    'spectral_correction/verification.py',
    'spectral_correction/file_io.py',
    'gui/spectral_correction_panel.py',
    'gui/main_window.py',
]

ok = True
for f in files:
    path = base / f
    try:
        src = path.read_text(encoding='utf-8')
        ast.parse(src)
        print(f'  OK  {f}')
    except SyntaxError as e:
        print(f'  ERR {f}:{e.lineno}: {e.msg}')
        ok = False
    except FileNotFoundError:
        print(f'  MISSING {f}')
        ok = False

sys.exit(0 if ok else 1)
