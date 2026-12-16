import joblib
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["rf_model"] = joblib.load("model.joblib")
    yield
    ml_models.clear()


app = FastAPI(lifespan=lifespan)


class MachineInput(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: MachineInput):
    df = pd.DataFrame([data.model_dump()])
    model = ml_models["rf_model"]
    prediction = int(model.predict(df)[0])
    failure_prob = float(model.predict_proba(df)[0][1])

    return {
        "prediction": prediction,
        "probability_of_failure": round(failure_prob, 4)
    }
