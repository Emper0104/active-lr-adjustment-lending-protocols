from pathlib import Path
ROOT = Path(__file__).parent

DATA = ROOT/'data'
DATA_RAW = DATA/'raw'
DATA_PROCESSED = DATA/'processed'

RESULTS = ROOT/'results'
SIMULATION_RESULTS = RESULTS/'simulation'
PPO_RESULTS = RESULTS/'ppo'
PPO_MODEL = PPO_RESULTS/'ppo_model'
