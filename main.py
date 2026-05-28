from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import os
from dotenv import load_dotenv

load_dotenv() # Loads variables from the .env file
hf_token = os.getenv("HF_TOKEN")

app = FastAPI(title="Lightweight Depression API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)

class TextRequest(BaseModel):
    text: str


API_URL = "https://api-inference.huggingface.co/models/TRT1000/depression-detection-model"


HEADERS = {"Authorization": f"Bearer {hf_token}"} 

@app.post("/analyze")
async def analyze_text(request: TextRequest):
    try:
        response = requests.post(API_URL, headers=HEADERS, json={"inputs": request.text})
        
        if response.status_code != 200:
            raise Exception(f"Hugging Face API Error: {response.text}")
            
        predictions = response.json()[0] 
        
        best_prediction = max(predictions, key=lambda x: x['score'])
        
        label_map = {"LABEL_0": "No Depression Detected", "LABEL_1": "Depressive Content Detected"}
        final_label = label_map.get(best_prediction['label'], best_prediction['label'])
        
        return {
            "label": final_label, 
            "confidence": best_prediction['score']
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))






# fastapi
# uvicorn
# transformers
# pydantic
# --extra-index-url https://download.pytorch.org/whl/cpu
# torch



# from contextlib import asynccontextmanager
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# from transformers import pipeline
# from fastapi.middleware.cors import CORSMiddleware

# ml_models = {}


# LABEL_MAP = {
#     "LABEL_0": "No Depression Detected",
#     "LABEL_1": "Depressive Content Detected"
# }


# class TextRequest(BaseModel):
#     text: str

# class PredictionResponse(BaseModel):
#     label: str
#     raw_label: str
#     confidence: float



# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     print("Loading public DistilBERT depression model...")
    
#     # 2. Swap to the fully public, lightweight model
#     ml_models["depression_classifier"] = pipeline(
#         "text-classification", 
#         model="TRT1000/depression-detection-model"
#     )
    
#     print("Model loaded successfully!")
#     yield
#     ml_models.clear()
# # @asynccontextmanager
# # async def lifespan(app: FastAPI):
# #     print("Loading BitanBiswas/depression-detection-bert...")
    
# #     # Load your requested model here
# #     ml_models["depression_classifier"] = pipeline(
# #         "text-classification", 
# #         model="BitanBiswas/depression-detection-bert"
# #     )
    
# #     print("Model loaded successfully!")
# #     yield
# #     ml_models.clear()

# app = FastAPI(
#     title="BERT Depression Detection API",
#     version="1.0.0",
#     lifespan=lifespan
# )

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"], 
#     allow_credentials=True,
#     allow_methods=["*"], 
#     allow_headers=["*"], 
# )


# @app.post("/analyze", response_model=PredictionResponse)
# async def analyze_text(request: TextRequest):
#     try:
#         classifier = ml_models["depression_classifier"]
        
#         result = classifier(request.text)[0]
        
#         raw_model_label = result["label"]
#         confidence_score = result["score"]
        
#         human_readable_label = LABEL_MAP.get(raw_model_label, raw_model_label)
        
#         return PredictionResponse(
#             label=human_readable_label,
#             raw_label=raw_model_label,
#             confidence=confidence_score
#         )
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Error processing text: {str(e)}")