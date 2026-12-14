"""Run an existing state-info script with the R74 design variant: R74_VARIANT=a|b|c COMP_FEATURES=c1370 python r74_run_patched.py <script.py> [args]"""
import runpy, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import r74_design  # noqa: F401  (patches state_info_common)
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
