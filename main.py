from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
from fastapi.middleware.cors import CORSMiddleware

# Dictionary to store the loaded model
ml_models = {}

# ---------------------------------------------------------
# Step 1: Label Mapping
# ---------------------------------------------------------
# BERT models often default to LABEL_0 and LABEL_1. 
# Usually, 0 = Negative/Normal, and 1 = Positive/Depression.
# LABEL_MAP = {
#     "LABEL_0": "No Depression Detected",
#     "LABEL_1": "Depression Detected",
#     # Including lowercase fallbacks just in case the model is updated
#     "depression": "Depression Detected",
#     "non-depression": "No Depression Detected"
# }

LABEL_MAP = {
    "LABEL_0": "No Depression Detected",
    "LABEL_1": "Depressive Content Detected"
}



# ---------------------------------------------------------
# Step 2: Define Data Models
# ---------------------------------------------------------
class TextRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    label: str
    raw_label: str       # Keeping this so you can debug what the model actually output
    confidence: float

# ---------------------------------------------------------
# Step 3: Server Startup & Shutdown
# ---------------------------------------------------------

# Update the label map to match the new model's output


# 1. Update the label map to match this specific model's output
# 1. Update the label map for this model's outputs


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading public DistilBERT depression model...")
    
    # 2. Swap to the fully public, lightweight model
    ml_models["depression_classifier"] = pipeline(
        "text-classification", 
        model="TRT1000/depression-detection-model"
    )
    
    print("Model loaded successfully!")
    yield
    ml_models.clear()
# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     print("Loading BitanBiswas/depression-detection-bert...")
    
#     # Load your requested model here
#     ml_models["depression_classifier"] = pipeline(
#         "text-classification", 
#         model="BitanBiswas/depression-detection-bert"
#     )
    
#     print("Model loaded successfully!")
#     yield
#     ml_models.clear()

# ---------------------------------------------------------
# Step 4: Initialize FastAPI
# ---------------------------------------------------------
app = FastAPI(
    title="BERT Depression Detection API",
    version="1.0.0",
    lifespan=lifespan
)

#  Add the CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"], # Allows all methods (POST, GET, OPTIONS, etc.)
    allow_headers=["*"], # Allows all headers
)

# ---------------------------------------------------------
# Step 5: The API Endpoint
# ---------------------------------------------------------
@app.post("/analyze", response_model=PredictionResponse)
async def analyze_text(request: TextRequest):
    try:
        classifier = ml_models["depression_classifier"]
        
        # 1. Run the text through the model
        result = classifier(request.text)[0]
        
        # 2. Extract the raw label and score
        raw_model_label = result["label"]
        confidence_score = result["score"]
        
        # 3. Map it to a human-readable format (fallback to raw if not found in map)
        human_readable_label = LABEL_MAP.get(raw_model_label, raw_model_label)
        
        return PredictionResponse(
            label=human_readable_label,
            raw_label=raw_model_label,
            confidence=confidence_score
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing text: {str(e)}")