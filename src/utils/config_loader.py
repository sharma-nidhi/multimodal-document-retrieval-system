"""
Configuration loading.

The domain is read from config/default.yaml; prompts, guardrails and ontology come from
config/[domain]/.
"""

import json
import logging
import yaml
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)


def load_yaml(file_path: str) -> Dict[str, Any]:
    """Load YAML file safely."""
    if not Path(file_path).exists():
        return {}
    with open(file_path) as f:
        return yaml.safe_load(f) or {}


def load_json(file_path: str) -> Dict[str, Any]:
    """Load JSON file safely."""
    if not Path(file_path).exists():
        return {}
    with open(file_path) as f:
        return json.load(f)


def load_prompts(domain: str, config_dir: str = "config") -> Dict[str, Any]:
    """Load config/[domain]/prompts.yaml."""
    prompts_path = Path(config_dir) / domain / "prompts.yaml"
    if not prompts_path.exists():
        logger.warning(f"Prompts file not found: {prompts_path}")
        return {}
    return load_yaml(str(prompts_path))


def load_guardrails(domain: str, config_dir: str = "config") -> Dict[str, Any]:
    """Load config/[domain]/guardrails.yaml."""
    guardrails_path = Path(config_dir) / domain / "guardrails.yaml"
    if not guardrails_path.exists():
        logger.warning(f"Guardrails file not found: {guardrails_path}")
        return {}
    return load_yaml(str(guardrails_path))


def load_ontology(domain: str, config_dir: str = "config") -> Dict[str, Any]:
    """Load config/[domain]/ontology.json."""
    ontology_path = Path(config_dir) / domain / "ontology.json"
    if not ontology_path.exists():
        logger.warning(f"Ontology file not found: {ontology_path}")
        return {}
    return load_json(str(ontology_path))


def load_config(config_dir: str = "config") -> Dict[str, Any]:
    """
    Load the complete configuration for the domain named in config/default.yaml.

    Returns default.yaml plus the keys 'prompts', 'guardrails' and 'ontology' from
    config/[domain]/.

    Raises:
        FileNotFoundError: If default.yaml is missing
        ValueError: If 'domain' is not set in default.yaml
    """
    config_dir = Path(config_dir)
    default_config_path = config_dir / "default.yaml"
    if not default_config_path.exists():
        raise FileNotFoundError(
            f"Default config not found: {default_config_path}\n"
            f"Expected: {default_config_path.resolve()}"
        )

    config = load_yaml(str(default_config_path))
    domain = config.get("domain")
    if not domain:
        raise ValueError(
            "'domain' not specified in config/default.yaml\n"
            "Add 'domain: cybersecurity' (or other domain) to default.yaml"
        )

    config["prompts"] = load_prompts(domain, str(config_dir))
    config["guardrails"] = load_guardrails(domain, str(config_dir))
    config["ontology"] = load_ontology(domain, str(config_dir))

    logger.info(f"Config loaded for domain: {domain}")
    return config
