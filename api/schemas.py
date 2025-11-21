from pydantic import BaseModel, Field

class PredictionInput(BaseModel):
    age: int
    taille: float
    poids: float
    sexe: str
    sport_licence: str
    niveau_etude: str
    region: str
    smoker: str
    nationalite_francaise: str = Field(..., alias="nationalité_francaise")
    revenu_estime_mois: float

    class Config:
        populate_by_name = True


class PredictionOutput(BaseModel):
    montant_pret: float
