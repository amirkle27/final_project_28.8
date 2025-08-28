import dal
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm

from pathlib import Path
import pandas as pd
import tempfile, json
import sqlite3
import re
from pydantic import BaseModel
import os, uuid, joblib

from File_Converter_Factory import FileConverterFactory
from model_factory import ModelFactory
import os, jwt
from datetime import datetime, timedelta
from fastapi import Depends, status
from fastapi.security import OAuth2PasswordBearer
from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def hash_password(p: str) -> str:
    return pwd_context.hash(p)

def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)

SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")


dal.init_db()
app = FastAPI(title="ML Server", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

class Signup(BaseModel):
    username: str
    password: str

class Login(BaseModel):
    username: str
    password: str

def _valid_password(p: str) -> bool:
    return (
        isinstance(p, str) and
        len(p) >= 6 and
        re.search(r"[A-Z]", p) and
        re.search(r"[^A-Za-z0-9]", p)
    )

def create_access_token(data: dict, minutes: int = ACCESS_TOKEN_EXPIRE_MINUTES) -> str:
    to_encode = data.copy()
    expire = datetime.now() + timedelta(minutes=minutes)
    to_encode.update({"exp": expire, "iat": datetime.now()})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def _save_upload_to_temp(upload: UploadFile) -> Path:
    suffix = Path(upload.filename).suffix or ".csv"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(upload.file.read()); tmp.flush()
    return Path(tmp.name)

def _load_df(upload: UploadFile) -> pd.DataFrame:
    p = _save_upload_to_temp(upload)
    converter = FileConverterFactory().get(p)
    csv_path = converter.convert_to_csv(p)
    return pd.read_csv(csv_path)

def _parse_json_field(s: str) -> dict:
    try:
        return json.loads(s) if s else {}
    except Exception:
        raise HTTPException(400, "model_params/data must be valid JSON")

@app.post("/token")
def issue_token(form: OAuth2PasswordRequestForm = Depends()):
    user = dal.get_user(form.username)
    if not user or not verify_password(form.password, user["password_hash"]):  # החלף ל-func שבחרת
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Bad credentials")

    token = create_access_token({"sub": user["username"]})
    return {"access_token": token, "token_type": "bearer"}

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/signup")
def signup(payload: Signup):
    if not _valid_password(payload.password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password too weak: min 6 chars, one uppercase, one special char."
        )
    try:
        dal.insert_user(payload.username, hash_password(payload.password), initial_tokens=15)
        dal.log_usage(payload.username, "signup", None, None, tokens_after_usage=15)
        return {"message": "user created", "username": payload.username, "tokens": 15}
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="username already exists")


@app.post("/login")
def login(payload: Login):
    user = dal.get_user(payload.username)
    # אימות עם passlib בלבד (bcrypt)
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Bad credentials")

    token = create_access_token({"sub": user["username"]})
    return {"access_token": token, "token_type": "bearer"}


def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if not username:
            raise HTTPException(status_code=401, detail="Invalid token")
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

    user = dal.get_user(username)
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user

@app.post("/predict/classification")
def predict_classification(
    file: UploadFile = File(...),
    target_col: str = Form(...),
    model: str = Form("logreg"),
    data: str = Form("{}"),
    model_params: str = Form("{}"),
    user: dict = Depends(get_current_user),
):
    try:
        df = _load_df(file)
        new_row = _parse_json_field(data)
        params = _parse_json_field(model_params)

        facade, kind = ModelFactory.create(model, params)
        if kind != "classification":
            raise HTTPException(400, f"Model '{model}' is not a classifier")

        results = facade.train_and_evaluate(df, target_col=target_col)
        pred = facade.predict(pd.DataFrame([new_row]))

        if hasattr(pred, "iloc"):
            pred_value = pred.iloc[0]
        elif isinstance(pred, (list, tuple)):
            pred_value = pred[0]
        else:
            pred_value = pred

        # חיוב 5 טוקנים + לוג שימוש
        try:
            dal.update_tokens_and_log(
                username=user["username"],
                cost=5,
                action="predict/classification",
                model_name=model,
                file_name=file.filename,
            )
        except ValueError as e:
            raise HTTPException(status_code=402, detail=str(e))

        return {
            "model": model,
            "target_col": target_col,
            "prediction": str(pred_value),
            "metrics": {"accuracy": float(results["accuracy"])},
            "used_params": params,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, str(e))



@app.post("/predict/regression")
def predict_regression(
    file: UploadFile = File(...),
    target_col: str = Form(...),
    model: str = Form("linear"),
    data: str = Form("{}"),
    model_params: str = Form("{}"),
    user: dict = Depends(get_current_user),
):
    try:
        df = _load_df(file)
        new_row = _parse_json_field(data)
        params = _parse_json_field(model_params)

        facade, kind = ModelFactory.create(model, params)
        if kind != "regression":
            raise HTTPException(400, f"Model '{model}' is not a regressor")

        results = facade.train_and_evaluate(df, target_col=target_col)
        pred = facade.predict(pd.DataFrame([new_row]))

        if hasattr(pred, "iloc"):
            pred_value = float(getattr(pred, "iloc")[0])
        elif isinstance(pred, (list, tuple)):
            pred_value = float(pred[0])
        else:
            pred_value = float(pred)

        try:
            dal.update_tokens_and_log(
                username=user["username"],
                cost=5,
                action="predict/regression",
                model_name=model,
                file_name=file.filename,
            )
        except ValueError as e:
            raise HTTPException(status_code=402, detail=str(e))

        return {
            "model": model,
            "target_col": target_col,
            "prediction": pred_value,
            "metrics": {
                "mse": float(results["mse"]),
                "rmse": float(results["rmse"]),
                "r2": float(results["r2"]),
            },
            "used_params": params,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, str(e))

def _ensure_features(df: pd.DataFrame, features: list[str], label: str):
    missing = [c for c in features+[label] if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing columns in CSV: {missing}")

def _subset_df(df: pd.DataFrame, features: list[str], label: str) -> pd.DataFrame:
    # שומרים רק את הפיצ'רים והלייבל (כדי שה-Preprocessor שלך יעבוד בדיוק על מה שביקשו)
    return df[features + [label]].copy()

@app.post("/train")
def train_model(
    file: UploadFile = File(...),
    model_name: str = Form(...),
    features: str = Form(...),      # JSON list: ["age","salary","rooms"]
    label: str = Form(...),
    model_params: str = Form("{}"), # JSON dict
    user: dict = Depends(get_current_user),
):
    """
    מאמן מודל, שומר אותו כ-pkl, רושם מטא-דאטה ב-DB, מחייב 1 טוקן, ומחזיר model_id.
    """
    try:
        # פרסינג
        try:
            features_list = json.loads(features)
            params = json.loads(model_params) if model_params else {}
            if not isinstance(features_list, list):
                raise ValueError()
        except Exception:
            raise HTTPException(400, "features must be a JSON array, model_params must be a JSON object")

        # טעינת CSV
        df = _load_df(file)
        _ensure_features(df, features_list, label)
        df = _subset_df(df, features_list, label)

        # בניית פאסאד לפי ה-Factory
        facade, kind = ModelFactory.create(model_name, params)

        # אימון + מטריקות
        results = facade.train_and_evaluate(df, target_col=label)

        # הכנת "חבילה" לשמירה (מה צריך כדי לנבא בעתיד)
        bundle = {
            "model_name": model_name,
            "kind": kind,
            "facade_class": facade.__class__.__name__,
            "model": getattr(facade, "model", None),          # המודל המאומן (או pipeline)
            "scaler": getattr(facade, "scaler", None),        # אם יש
            "poly": getattr(facade, "poly", None),            # אם יש (ל-Polynomial)
            "feature_cols": list(getattr(facade, "feature_cols", features_list)),
            "label": label,
        }

        # שמירה ל-disk
        model_id = str(uuid.uuid4())
        os.makedirs("models", exist_ok=True)
        pkl_path = os.path.join("models", f"{model_id}.pkl")
        joblib.dump(bundle, pkl_path)

        # שמירת מטא-דאטה ב-DB
        metrics = {}
        if kind == "classification":
            metrics = {"accuracy": float(results["accuracy"])}
        else:
            metrics = {
                "mse": float(results["mse"]),
                "rmse": float(results["rmse"]),
                "r2": float(results["r2"]),
            }

        dal.insert_model(
            model_id=model_id,
            username=user["username"],
            model_name=model_name,
            kind=kind,
            path=pkl_path,
            features=features_list,
            label=label,
            metrics=metrics,
        )

        # חיוב 1 טוקן + לוג
        try:
            dal.update_tokens_and_log(
                username=user["username"],
                cost=1,  # לפי דרישות המורה: אימון/מטא-דאטה = 1 טוקן
                action="train",
                model_name=model_name,
                file_name=file.filename,
            )
        except ValueError as e:
            # אם אין טוקנים – מחיקת הקובץ? לשיקולך. פה רק נחזיר שגיאה.
            raise HTTPException(status_code=402, detail=str(e))

        return {
            "status": "model trained",
            "model_id": model_id,
            "model_name": model_name,
            "kind": kind,
            "features": features_list,
            "label": label,
            "metrics": metrics,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, str(e))

@app.get("/models")
def list_user_models(user: dict = Depends(get_current_user)):
    """
    מחזיר את כל המודלים ששמורים למשתמש המחובר.
    """
    models = dal.list_models(user["username"])
    # פעולה זו היא “מטא־דאטה” – תרצה לחייב 1 טוקן? (לפי הדרישה – אפשר)
    try:
        dal.update_tokens_and_log(
            username=user["username"],
            cost=1,  # אם אתה רוצה לחייב גם על קריאת מטא־דאטה
            action="list_models",
            model_name=None,
            file_name=None,
        )
    except ValueError:
        # לא נכשיל את הבקשה על רשימת מודלים — לשיקולך. אפשר גם כן לזרוק 402.
        pass

    return {"models": models}

@app.post("/predict/by_id/{model_id}")
def predict_by_id(
    model_id: str,
    data: str = Form(...),  # JSON dict של פיצ'רים: {"age":35, "salary":70000, "rooms":3}
    user: dict = Depends(get_current_user),
):
    try:
        # 1) שליפת מטא־דאטה
        meta = dal.get_model(model_id)
        if not meta or meta["username"] != user["username"]:
            raise HTTPException(404, "Model not found")

        # 2) טעינת bundle
        bundle = joblib.load(meta["path"])
        feature_cols = bundle["feature_cols"]

        # 3) פרסינג של new_row ויישור לעמודות
        try:
            new_row = json.loads(data)
            if not isinstance(new_row, dict):
                raise ValueError()
        except Exception:
            raise HTTPException(400, "data must be a JSON object of features")

        X_new = pd.DataFrame([new_row]).reindex(columns=feature_cols, fill_value=0)

        # 4) טרנספורמציות לפי מה ששמרנו
        scaler = bundle.get("scaler")
        if scaler is not None:
            X_new = pd.DataFrame(scaler.transform(X_new), columns=feature_cols)

        poly = bundle.get("poly")
        if poly is not None:
            X_new = poly.transform(X_new)

        model = bundle["model"]
        if model is None:
            raise HTTPException(500, "Saved model bundle is missing 'model'")

        y_hat = model.predict(X_new)

        # 5) מיסוך תשובה
        if meta["kind"] == "classification":
            # לרוב זה מחזיר מערך של תוויות
            pred_value = y_hat[0] if hasattr(y_hat, "__len__") else y_hat
            resp = {"prediction": str(pred_value)}
        else:
            val = float(y_hat[0] if hasattr(y_hat, "__len__") else y_hat)
            resp = {"prediction": val}

        # חיוב 5 טוקנים + לוג
        try:
            dal.update_tokens_and_log(
                username=user["username"],
                cost=5,
                action="predict/by_id",
                model_name=meta["model_name"],
                file_name=None,
            )
        except ValueError as e:
            raise HTTPException(status_code=402, detail=str(e))

        return resp

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, str(e))
