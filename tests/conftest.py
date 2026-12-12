def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running smoke test (run explicitly with -m slow if desired)")
