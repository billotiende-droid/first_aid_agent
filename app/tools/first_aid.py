from app.data.protocols import FIRST_AID_PROTOCOLS

def get_first_aid_steps(scenario_key: str) -> dict:

    key = scenario_key.strip().lower()

    protocol = FIRST_AID_PROTOCOLS.get(key)

    if not protocol:
        return {
            "error": f"Unknown scenario `{scenario_key}`",
            "available_scenarios": list(FIRST_AID_PROTOCOLS.keys())

        }

    return {"scenario_key": key, **protocol}


