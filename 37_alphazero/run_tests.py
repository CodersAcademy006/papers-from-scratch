"""Run every test without pytest (Kaggle-friendly). Gradcheck writes its log/figure; the rules test writes logs/rules_check.json."""
import json
import test_connect4, test_mcts, test_gradcheck
from pathlib import Path

HERE = Path(__file__).resolve().parent
(HERE / "logs").mkdir(exist_ok=True)
for f in (test_mcts.test_backup_signs, test_mcts.test_forced_win_and_block, test_mcts.test_noise_and_temperature):
    f(); print("PASS", f.__name__, flush=True)
json.dump(test_connect4.run(), open(HERE / "logs" / "rules_check.json", "w"), indent=1); print("PASS test_connect4", flush=True)
import runpy, sys
sys.argv = ["test_gradcheck.py"]; runpy.run_path(str(HERE / "test_gradcheck.py"), run_name="__main__")
