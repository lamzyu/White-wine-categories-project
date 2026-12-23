"""Course project command-line entry point; run from any working directory."""
from pathlib import Path
import os
import sys
import runpy

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplconfig'))
sys.path.insert(0,str(ROOT/'code'))
COMMANDS={'evaluate-delivered':'src.evaluate_frozen_delivery','audit-frozen':'src.audit_frozen','verify':'src.reproduce','reproduce':'src.reproduce',
          'predict':'src.predict','baseline':'src.run_experiments',
          'prepare':'src.prepare_data','tune-logistic':'src.tune_logistic',
          'logistic-coefficients':'src.coef_analysis','forest-importance':'src.random_forest_analysis',
          'export-logistic':'src.export_logistic','train-forest':'src.random_forest','collect':'src.run_experiments'}
if len(sys.argv)<2 or sys.argv[1] not in COMMANDS:
    raise SystemExit('Usage: python code/run.py {'+', '.join(COMMANDS)+'} [arguments]')
command=sys.argv[1]
sys.argv=[sys.argv[0]]+sys.argv[2:]
if command=='reproduce':sys.argv.insert(1,'--refit')
if command in ('baseline','collect'):sys.argv.insert(1,command)
runpy.run_module(COMMANDS[command],run_name='__main__')
