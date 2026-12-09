# aqui a gente carrega os modelos de machine learning que foram treinados e salvos na pasta artifacts, e a gente vai usar eles pra fazer as previsões de preço dos jogos

from pathlib import Path
import re
import joblib
import numpy as np
from app.schemas import GameParametersUsed


# sobe de api/app/predictor.py até a raiz do projeto e aponta pra ml/artifacts
def _resolve_artifacts_dir() -> Path:
    current = Path(__file__).resolve().parent
    for candidate in [current.parent.parent, current.parent]:
        artifacts = candidate / "ml" / "artifacts"
        if artifacts.exists():
            return artifacts
    raise FileNotFoundError(f"Pasta ml/artifacts não encontrada a partir de {current}")


ARTIFACTS_DIR = _resolve_artifacts_dir()
model_path = ARTIFACTS_DIR / "steam_price_model.joblib"
scaler_path = ARTIFACTS_DIR / "steam_price_scaler.joblib"

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)


# aqui a gente vai guardar os ultimos valores calculados pra devolver estruturados na resposta
last_prediction_meta: dict[str, float | GameParametersUsed | None] = {
    "estimated_price_usd": None,
    "parameters_used": None,
}


def predict_steam_price(
    required_age: int = 0,
    dlc_count: int = 0,
    positive_reviews: int = 500,
    negative_reviews: int = 50,
    achievements: int = 20,
    average_playtime_minutes: int = 600,
    metacritic_score: int = 75,
    recommendations: int = 300,
) -> dict[str, object]:
    """Estima o preço em USD de um jogo na Steam com base nas métricas do modelo"""
    features = np.array(
        [
            [
                required_age,
                dlc_count,
                positive_reviews,
                negative_reviews,
                achievements,
                average_playtime_minutes,
                metacritic_score,
                recommendations,
            ]
        ],
        dtype=np.float64,
    )

    # aqui aplica o mesmo scaler do treino antes de prever
    scaled = scaler.transform(features)
    raw_prediction = float(model.predict(scaled)[0][0])
    price_usd = round(max(0.0, raw_prediction), 2)

    params = GameParametersUsed(
        required_age=required_age,
        dlc_count=dlc_count,
        positive_reviews=positive_reviews,
        negative_reviews=negative_reviews,
        achievements=achievements,
        average_playtime_minutes=average_playtime_minutes,
        metacritic_score=metacritic_score,
        recommendations=recommendations,
    )

    # atualiza os últimos valores calculados
    last_prediction_meta["estimated_price_usd"] = price_usd
    last_prediction_meta["parameters_used"] = params

    return {"estimated_price_usd": price_usd, "parameters_used": params.model_dump()}


def _extract_int(pattern: str, text: str, default: int) -> int:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return default
    raw_num = match.group(1).replace(".", "").replace(",", ".")
    try:
        return int(round(float(raw_num)))
    except ValueError:
        return default


def run_direct_model_fallback(message: str) -> tuple[float, GameParametersUsed]:
    """Executa o modelo direto com regex simples quando a API do Gemini não está disponível"""
    hours = _extract_int(r"(\d+(?:[.,]\d+)?)\s*(?:h|hora|horas)\b", message, default=10)
    dlc_count = _extract_int(r"(\d+)\s*dlcs?\b", message, default=0)
    achievements = _extract_int(
        r"(\d+)\s*(?:conquista|conquistas|achievement|achievements)\b",
        message,
        default=20,
    )
    metacritic_score = _extract_int(
        r"(?:metacritic|nota)\s*(?:de\s*)?(\d{1,3})\b",
        message,
        default=75,
    )
    metacritic_score = max(0, min(100, metacritic_score))

    result = predict_steam_price(
        required_age=0,
        dlc_count=dlc_count,
        positive_reviews=500,
        negative_reviews=50,
        achievements=achievements,
        average_playtime_minutes=hours * 60,
        metacritic_score=metacritic_score,
        recommendations=300,
    )

    price_usd = result["estimated_price_usd"]
    raw_params = result["parameters_used"]
    if not isinstance(price_usd, float) or not isinstance(raw_params, dict):
        raise ValueError("Retorno inesperado de predict_steam_price")

    params = GameParametersUsed.model_validate(raw_params)
    return price_usd, params
