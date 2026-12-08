# Contributing

1. Fork and create a feature branch.
2. `pip install -r requirements-dev.txt`
3. Make your change with tests; keep modules small and typed.
4. Run `ruff check app tests scripts` and `python -m pytest -q` — both must pass.
5. Never commit secrets, `.env`, databases or virtual environments.
6. Open a pull request describing the change and its test evidence.
