
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REGISTRY_FILE = BASE_DIR / "config" / "machines.json"


def load_machines():
    """Load registered machines from the JSON registry."""
    if not REGISTRY_FILE.exists():
        raise FileNotFoundError(
            f"Machine registry not found: {REGISTRY_FILE}"
        )

    with REGISTRY_FILE.open("r", encoding="utf-8") as file:
        registry = json.load(file)

    machines = registry.get("machines", [])

    if not isinstance(machines, list):
        raise ValueError("The 'machines' entry must be a list.")

    return machines


def get_machine_by_id(machine_id):
    """Return a registered machine by its unique ID."""
    for machine in load_machines():
        if machine.get("id") == machine_id:
            return machine

    return None
