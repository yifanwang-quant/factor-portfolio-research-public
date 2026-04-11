# def test_imports():
#     import src.config
#     import src.data.loaders
#     import src.data.prep
#     import src.scoring.historical
#     import src.scoring.correlation
#     import src.scoring.factor_exposure
#     import src.scoring.composite
#     import src.pipeline.run_bl
#     import src.pipeline.run_backtest

def test_imports():
    import os
    import sys

    print("\nCWD:", os.getcwd())
    print("SYS.PATH:", sys.path)

    import src.config