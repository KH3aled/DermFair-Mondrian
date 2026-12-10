.PHONY: test benchmark demo clean

test:
	pytest -q

benchmark:
	python scripts/run_fairness_audit.py

demo:
	python app.py

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
