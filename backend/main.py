import matplotlib.cm as cm
import base64
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
import tensorflow as tf
import numpy as np
from PIL import Image
import io

from database import engine, get_db, Base
from models import User, ScanHistory
from schemas import UserCreate, UserLogin, UserOut, Token, ScanHistoryOut
from auth import get_password_hash, verify_password, create_access_token, decode_access_token

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Plant Disease Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login", auto_error=False)

MODEL_PATH = "model/mobilenetv2_finetuned.keras"
model = tf.keras.models.load_model(MODEL_PATH)

CLASS_NAMES = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight',
    'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite', 'Tomato__Target_Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus', 'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]

REMEDIES = {
    "Pepper__bell___Bacterial_spot": {
        "description": "A bacterial infection causing dark, water-soaked spots on leaves and fruit.",
        "treatment": "Remove infected leaves, avoid overhead watering, apply copper-based bactericides, and use disease-free seeds next season."
    },
    "Pepper__bell___healthy": {
        "description": "No disease detected. The plant appears healthy.",
        "treatment": "Continue regular care: consistent watering, adequate sunlight, and periodic inspection for early signs of disease."
    },
    "Potato___Early_blight": {
        "description": "A fungal disease causing dark concentric-ring spots on older leaves.",
        "treatment": "Remove affected leaves, apply fungicides (e.g., chlorothalonil), rotate crops yearly, and avoid overhead irrigation."
    },
    "Potato___Late_blight": {
        "description": "A serious fungal disease causing dark, water-soaked lesions that can rapidly destroy the crop.",
        "treatment": "Apply fungicides immediately (e.g., mancozeb), remove and destroy infected plants, and ensure good field drainage and spacing."
    },
    "Potato___healthy": {
        "description": "No disease detected. The plant appears healthy.",
        "treatment": "Maintain proper irrigation, crop rotation, and monitor regularly for early symptoms."
    },
    "Tomato_Bacterial_spot": {
        "description": "Bacterial infection causing small, dark, greasy-looking spots on leaves and fruit.",
        "treatment": "Use copper-based sprays, avoid working with wet plants, remove infected debris, and use resistant varieties."
    },
    "Tomato_Early_blight": {
        "description": "Fungal disease causing brown spots with concentric rings, usually starting on lower leaves.",
        "treatment": "Apply fungicides, remove infected foliage, mulch soil to prevent spore splash, and rotate crops."
    },
    "Tomato_Late_blight": {
        "description": "A fast-spreading fungal disease causing large dark blotches on leaves and fruit rot.",
        "treatment": "Apply fungicides promptly, remove and destroy infected plants, avoid overhead watering, and ensure good air circulation."
    },
    "Tomato_Leaf_Mold": {
        "description": "Fungal disease causing pale spots on upper leaf surfaces and olive-green mold underneath.",
        "treatment": "Improve air circulation, reduce humidity, apply fungicides, and remove infected leaves promptly."
    },
    "Tomato_Septoria_leaf_spot": {
        "description": "Fungal disease causing small circular spots with dark borders and grayish centers.",
        "treatment": "Remove infected leaves, apply fungicides, avoid overhead watering, and rotate crops each season."
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "description": "Pest infestation causing stippled, yellowing leaves and fine webbing.",
        "treatment": "Apply miticides or insecticidal soap, increase humidity, and introduce natural predators like ladybugs."
    },
    "Tomato__Target_Spot": {
        "description": "Fungal disease causing brown lesions with concentric rings, resembling a target.",
        "treatment": "Apply fungicides, remove infected leaves, improve air circulation, and avoid excess nitrogen fertilization."
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "description": "A viral disease spread by whiteflies, causing yellowing and upward curling of leaves.",
        "treatment": "Control whitefly populations with insecticides, remove infected plants, and use resistant varieties."
    },
    "Tomato__Tomato_mosaic_virus": {
        "description": "A viral disease causing mottled light and dark green patterns on leaves.",
        "treatment": "Remove and destroy infected plants, disinfect tools, avoid tobacco product contact, and use resistant seed varieties."
    },
    "Tomato_healthy": {
        "description": "No disease detected. The plant appears healthy.",
        "treatment": "Continue regular watering, fertilization, and periodic monitoring for early signs of disease."
    }
}

IMG_SIZE = (224, 224)

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

base_model = None
for layer in model.layers:
    if 'mobilenetv2' in layer.name.lower():
        base_model = layer
        break

LAST_CONV_LAYER = 'Conv_1'

def predict_with_gradcam(img_array_raw):
    """
    Runs prediction and Grad-CAM in a single forward+backward pass.
    Returns: (predictions_numpy, gradcam_base64_string)
    """
    preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_array_raw.copy())
    preprocessed = tf.convert_to_tensor(preprocessed)

    conv_layer_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[base_model.get_layer(LAST_CONV_LAYER).output, base_model.output]
    )

    top_layers = model.layers[-3:]

    with tf.GradientTape() as tape:
        conv_output, base_output = conv_layer_model(preprocessed)
        tape.watch(conv_output)

        x = base_output
        for layer in top_layers:
            x = layer(x)
        predictions = x

        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output_single = conv_output[0]
    heatmap = conv_output_single @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    heatmap_resized = tf.image.resize(heatmap[..., np.newaxis], (224, 224)).numpy().squeeze()
    heatmap_colored = cm.jet(heatmap_resized)[..., :3]
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)

    original = img_array_raw[0].astype(np.uint8)
    superimposed = heatmap_colored * 0.4 + original
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)

    overlay_img = Image.fromarray(superimposed)
    overlay_img = overlay_img.resize((160, 160))
    buffer = io.BytesIO()
    overlay_img.save(buffer, format="JPEG", quality=70)
    img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return predictions.numpy(), f"data:image/jpeg;base64,{img_str}"

def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    if not token:
        return None
    payload = decode_access_token(token)
    if payload is None:
        return None
    username = payload.get("sub")
    user = db.query(User).filter(User.username == username).first()
    return user

@app.get("/")
def read_root():
    return {"message": "Plant Disease Detection API is running"}

@app.post("/register", response_model=UserOut)
def register(user: UserCreate, db: Session = Depends(get_db)):
    existing_user = db.query(User).filter(
        (User.username == user.username) | (User.email == user.email)
    ).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Username or email already registered")

    hashed_password = get_password_hash(user.password)
    new_user = User(username=user.username, email=user.email, hashed_password=hashed_password)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user

@app.post("/login", response_model=Token)
def login(user: UserLogin, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.username == user.username).first()
    if not db_user or not verify_password(user.password, db_user.hashed_password):
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    access_token = create_access_token(data={"sub": db_user.username})
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/me", response_model=UserOut)
def read_current_user(current_user: User = Depends(get_current_user)):
    if not current_user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return current_user

@app.get("/history", response_model=list[ScanHistoryOut])
def get_history(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not current_user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    scans = db.query(ScanHistory).filter(ScanHistory.user_id == current_user.id).order_by(ScanHistory.created_at.desc()).all()
    return scans

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    image_bytes = await file.read()
    img_array = preprocess_image(image_bytes)

    predictions, gradcam_image = predict_with_gradcam(img_array)
    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_index])

    predicted_class = CLASS_NAMES[predicted_index]
    remedy_info = REMEDIES.get(predicted_class, {
        "description": "No information available.",
        "treatment": "Please consult a local agricultural expert."
    })

    if current_user:
        scan_record = ScanHistory(
            user_id=current_user.id,
            predicted_class=predicted_class,
            confidence=round(confidence * 100, 2)
        )
        db.add(scan_record)
        db.commit()

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence * 100, 2),
        "description": remedy_info["description"],
        "treatment": remedy_info["treatment"],
        "gradcam_image": gradcam_image,
        "all_predictions": {
            CLASS_NAMES[i]: round(float(predictions[0][i]) * 100, 2)
            for i in range(len(CLASS_NAMES))
        }
    }
if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)