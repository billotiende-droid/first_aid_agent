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
        responsiveness: bool,
        breathing_normal: bool,
        heavy_bleeding: bool
) -> dict:

    normalized = {s.lower().strip() for s in symptoms}
    pass