from app.data.emergency_contacts import EMERGENCY_CONTACTS



def lookup_emergency_contacts(country_code: str="KE") -> dict:
    code = country_code.upper().strip()

    contact = EMERGENCY_CONTACTS.get(code)

    if not contact:
        return {
            "country_code": code,
            "emergency_numbers":["112", "999"],
            "guidance": "Dial your local emergency medical dispatch number immediately.",
        }

    return {"country_code": code, **contact}


