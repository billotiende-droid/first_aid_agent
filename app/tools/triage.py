RED_FLAG_KEYWORDS = {
    "chest pain",
    "difficulty breathing",
    "shortness of breath",
    "blue lips",
    "cyanosis",
    "seizure",
    "convulsion",
    "unconscious",
    "fainting",
    "severe burn",
    "poisoning",
    "stroke",
    "severe head injury",
}

def evaluate_red_flags(
        symptoms: list[str],
        responsive: bool,
        breathing_normal: bool,
        heavy_bleeding: bool
) -> dict:

    normalized = {s.lower().strip() for s in symptoms}

    matched_keywords = sorted(
        kw for kw in RED_FLAG_KEYWORDS if any(kw in item for item in normalized )
    )
    if not responsive or not breathing_normal or heavy_bleeding or matched_keywords:
        reasons = []
        if not responsive:
            reasons.append('unresponsive')

        if not breathing_normal:
            reasons.append('abnormal breathing')

        if heavy_bleeding:
            reasons.append("heavy bleeding")  
        reasons.extend(matched_keywords)  

        return {
            "triage_level": "RED EMERGENCY",
            "call_emergency_now": True,
            "red_flags_detected": reasons
        }    

    return {
        "triage_level": "GREEN FIRST AID",
        "call_emergency_now": False,
        "red_flags_detected": []
    }

        

    
    pass