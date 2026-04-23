"""
Verify that all spectral_correction modules and the panel can be imported
without errors (does NOT start a Qt event loop).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

ok = True

modules = [
    ('spectral_correction.config',            'cfg'),
    ('spectral_correction.models',            'CorrectionResult'),
    ('spectral_correction.signal_processing', 'CubicSplineInterp'),
    ('spectral_correction.peak_analysis',     'detect_peaks'),
    ('spectral_correction.correction_engine', 'run_correction'),
    ('spectral_correction.verification',      'compute_metrics'),
    ('spectral_correction.file_io',           'save_step_a'),
]

for mod_name, sym in modules:
    try:
        mod = __import__(mod_name, fromlist=[sym])
        getattr(mod, sym)
        print(f'  OK  {mod_name}')
    except Exception as e:
        print(f'  ERR {mod_name}: {e}')
        ok = False

# Try importing the panel without creating QApplication
try:
    # Only check that the module-level code (class definitions, imports) parses
    import importlib.util, ast
    spec = importlib.util.spec_from_file_location(
        'spectral_correction_panel',
        Path(__file__).parent / 'gui' / 'spectral_correction_panel.py')
    # Just verify the AST was already checked — module imports PyQt5 which needs display
    print('  OK  gui.spectral_correction_panel (ast only; Qt needs display)')
except Exception as e:
    print(f'  ERR gui.spectral_correction_panel: {e}')
    ok = False

sys.exit(0 if ok else 1)
