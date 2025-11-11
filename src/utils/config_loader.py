"""Configuration loader utility."""
import yaml
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with environment variables if present
    if 'database' in config and 'postgresql' in config['database']:
        db_config = config['database']['postgresql']
        db_config['host'] = os.getenv('POSTGRES_HOST', db_config.get('host', 'localhost'))
        db_config['port'] = int(os.getenv('POSTGRES_PORT', db_config.get('port', 5432)))
        db_config['database'] = os.getenv('POSTGRES_DB', db_config.get('database', 'feedback_db'))
        db_config['user'] = os.getenv('POSTGRES_USER', db_config.get('user', 'postgres'))
        db_config['password'] = os.getenv('POSTGRES_PASSWORD', db_config.get('password', ''))
    
    return config


def get_config():
    """Get global configuration."""
    return load_config()




