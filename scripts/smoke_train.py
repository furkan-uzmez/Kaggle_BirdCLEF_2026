from birdclef2026.config import TrainConfig
from birdclef2026.train import run_training

if __name__ == "__main__":
    path = run_training(TrainConfig(), smoke=True)
    print(path)
