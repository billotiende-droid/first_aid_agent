from pydantic import BaseModel, Field

class TriageRequest(BaseModel):
    symptoms: list[str] = Field(default_factory=list)
    responsive: bool = True
    breathing_normal: bool = True
    heavy_bleeding: bool = False
    scenario_key: str | None = None
    country_code: str = Field(default="KE", min_length=1)
    context_notes: str | None = None