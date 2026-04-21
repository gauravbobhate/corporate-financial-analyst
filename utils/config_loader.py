import json
import os

def load_config(config_path: str = "config.json") -> dict:
    """Loads application settings from a JSON file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    
    with open(config_path, 'r') as f:
        return json.load(f)

# Optional: A helper to get specific values easily
CONFIG = load_config()