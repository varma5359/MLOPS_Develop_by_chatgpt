from pydantic import BaseModel, ConfigDict, Field


class HouseFeatures(BaseModel):
    """Validated California Housing feature payload."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    MedInc: float = Field(ge=0, le=20)
    HouseAge: float = Field(ge=0, le=100)
    AveRooms: float = Field(gt=0, le=100)
    AveBedrms: float = Field(gt=0, le=20)
    Population: float = Field(ge=0)
    AveOccup: float = Field(gt=0, le=1000)
    Latitude: float = Field(ge=32, le=42)
    Longitude: float = Field(ge=-125, le=-114)


class PredictionResponse(BaseModel):
    predicted_median_house_value: float
    target_unit: str = "hundreds of thousands of USD"
