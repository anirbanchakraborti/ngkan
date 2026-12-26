# Contributing

Bug reports and pull requests are welcome.

1. Install with `pip install -e ".[experiments,dev]"`.
2. Run `pytest -q` and `ruff check ngkan` before opening a pull request.
3. A new feature map needs one class in `ngkan/features.py` that lists its factor tuples, and one test that compares its
   derivative with a finite difference (see `tests/test_core.py`).
4. If a change alters numbers in `results/`, say which script was rerun and on which machine.
