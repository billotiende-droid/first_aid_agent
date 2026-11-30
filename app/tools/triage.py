from typing import Literal

Urgency_level= Literal[
    "RED EMERGENCY",
    "YELLOW URGENT",
    "GREEN FIRST AID",
    "UNDETERMINED",
]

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

YELLOW_URGENT_KEYWORDS = {
    "high fever",
    "persistent vomiting",
    "moderate burn",
    "deep cut",
    "severe pain",
    "dizziness",
    "dehydration",
}

def evaluate_red_flags(
        symptoms: list[str],
        responsive: bool,
        breathing_normal: bool,
        heavy_bleeding: bool
) -> dict:

    normalized = {s.lower().strip() for s in symptoms if isinstance(s, str) and s.strip()}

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
    yellow_matches= sorted(
        kw for kw in YELLOW_URGENT_KEYWORDS if any (kw in item for item in normalized)   
    ) 
    if yellow_matches:
        return {
            "triage_level": "YELLOW URGENT",
            "call_emergency_now": False,
            "red_flags_detected": [],
            "urgent_flags_detected": yellow_matches
        }
    
    if not normalized and responsive and breathing_normal and not heavy_bleeding:
        return {
            "triage_level": "UNDETERMINED",
            "call_emergency_now": False,
            "red_flags_detected": [],
            
        }
    
    return {
            "triage_level": "GREEN FIRST AID",
            "call_emergency_now": False,
            "red_flags_detected": []
        }
    


        

    
    pass