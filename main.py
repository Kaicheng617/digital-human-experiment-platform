import os
import io
import torch
import torch.nn.functional as F
import librosa
import numpy as np
from scipy.spatial.transform import Rotation as R
from fastapi import FastAPI, UploadFile, File
import uvicorn

# Import the PantoMatrix/EMAGE model classes.
from models.emage_audio import EmageAudioModel, EmageVQVAEConv, EmageVAEConv, EmageVQModel

app = FastAPI()

# ==========================================
# Convert SMPL-X axis-angle poses to GLB-compatible quaternions.
# ==========================================
def smpl_to_glb_quat(smpl_poses, fps_target=30):
    seq_len = smpl_poses.shape[0]
    frames = []
    mapping = {
        "pelvis": 0, "left_hip": 1, "right_hip": 2, "spine1": 3, "left_knee": 4, "right_knee": 5,
        "spine2": 6, "left_ankle": 7, "right_ankle": 8, "spine3": 9, "left_foot": 10, "right_foot": 11,
        "neck": 12, "left_collar": 13, "right_collar": 14, "head": 15, "left_shoulder": 16, "right_shoulder": 17,
        "left_elbow": 18, "right_elbow": 19, "left_wrist": 20, "right_wrist": 21, "jaw": 22, 
        "left_eye_smplhf": 23, "right_eye_smplhf": 24,
        "left_index1": 25, "left_index2": 26, "left_index3": 27, "left_middle1": 28, "left_middle2": 29, "left_middle3": 30,
        "left_pinky1": 31, "left_pinky2": 32, "left_pinky3": 33, "left_ring1": 34, "left_ring2": 35, "left_ring3": 36,
        "left_thumb1": 37, "left_thumb2": 38, "left_thumb3": 39,
        "right_index1": 40, "right_index2": 41, "right_index3": 42, "right_middle1": 43, "right_middle2": 44, "right_middle3": 45,
        "right_pinky1": 46, "right_pinky2": 47, "right_pinky3": 48, "right_ring1": 49, "right_ring2": 50, "right_ring3": 51,
        "right_thumb1": 52, "right_thumb2": 53, "right_thumb3": 54
    }

    for i in range(seq_len):
        time_sec = i / fps_target
        frame_bones = {}
        current_pose = smpl_poses[i].reshape(-1, 3)
        for bone_name, smpl_idx in mapping.items():
            axis_angle = current_pose[smpl_idx]
            r = R.from_rotvec(axis_angle)
            q_final = r.as_quat() 
            frame_bones[bone_name] = q_final.tolist()   
        frames.append({ "time": round(time_sec, 3), "bones": frame_bones })
    return frames

# ==========================================
# Audio-to-gesture pipeline using the EMAGE model.
# ==========================================
class TrueAudio2GestureModel:
    def __init__(self):
        print("========================================")
        print("Initializing the PantoMatrix/EMAGE gesture model...")
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.face_motion_vq = EmageVQVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/face").to(self.device)
        self.upper_motion_vq = EmageVQVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/upper").to(self.device)
        self.lower_motion_vq = EmageVQVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/lower").to(self.device)
        self.hands_motion_vq = EmageVQVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/hands").to(self.device)
        self.global_motion_ae = EmageVAEConv.from_pretrained("H-Liu1997/emage_audio", subfolder="emage_vq/global").to(self.device)
        
        self.motion_vq = EmageVQModel(
            face_model=self.face_motion_vq, upper_model=self.upper_motion_vq,
            lower_model=self.lower_motion_vq, hands_model=self.hands_motion_vq,
            global_model=self.global_motion_ae).to(self.device)
        self.motion_vq.eval()

        self.model = EmageAudioModel.from_pretrained("H-Liu1997/emage_audio").to(self.device)
        self.model.eval()
        print("Gesture model loaded and ready.")

    def predict(self, audio_data, sample_rate=16000):
        if sample_rate != self.model.cfg.audio_sr:
            audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=self.model.cfg.audio_sr)
            
        audio_tensor = torch.from_numpy(audio_data).to(self.device).unsqueeze(0)
        speaker_id = torch.zeros(1,1).long().to(self.device)
        trans = torch.zeros(1, 1, 3).to(self.device)

        with torch.no_grad():
            latent_dict = self.model.inference(audio_tensor, speaker_id, self.motion_vq, masked_motion=None, mask=None)
            
            face_latent = latent_dict["rec_face"] if self.model.cfg.lf > 0 and self.model.cfg.cf == 0 else None
            upper_latent = latent_dict["rec_upper"] if self.model.cfg.lu > 0 and self.model.cfg.cu == 0 else None
            hands_latent = latent_dict["rec_hands"] if self.model.cfg.lh > 0 and self.model.cfg.ch == 0 else None
            lower_latent = latent_dict["rec_lower"] if self.model.cfg.ll > 0 and self.model.cfg.cl == 0 else None
            
            face_index = torch.max(F.log_softmax(latent_dict["cls_face"], dim=2), dim=2)[1] if self.model.cfg.cf > 0 else None
            upper_index = torch.max(F.log_softmax(latent_dict["cls_upper"], dim=2), dim=2)[1] if self.model.cfg.cu > 0 else None
            hands_index = torch.max(F.log_softmax(latent_dict["cls_hands"], dim=2), dim=2)[1] if self.model.cfg.ch > 0 else None
            lower_index = torch.max(F.log_softmax(latent_dict["cls_lower"], dim=2), dim=2)[1] if self.model.cfg.cl > 0 else None

            all_pred = self.motion_vq.decode(
                face_latent=face_latent, upper_latent=upper_latent, lower_latent=lower_latent, hands_latent=hands_latent,
                face_index=face_index, upper_index=upper_index, lower_index=lower_index, hands_index=hands_index,
                get_global_motion=True, ref_trans=trans[:,0])
            
        motion_pred = all_pred["motion_axis_angle"]
        seq_len = motion_pred.shape[1]
        motion_pred_np = motion_pred.cpu().numpy().reshape(seq_len, -1)
        
        fps_target = self.model.cfg.pose_fps 
        frames = smpl_to_glb_quat(motion_pred_np, fps_target=fps_target)
        
        return {"success": True, "fps": fps_target, "frames": frames}

model = TrueAudio2GestureModel()

@app.post("/predict_gestures")
async def predict_gestures(file: UploadFile = File(...)):
    try:
        audio_bytes = await file.read()
        audio_data, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000)
        result = model.predict(audio_data, sample_rate=sr)
        return result
    except Exception as e:
        print(f"Inference error: {e}")
        return {"success": False, "error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)