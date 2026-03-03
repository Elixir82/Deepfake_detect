import streamlit as st
import os
from PIL import Image

# Import the brain you built!
from ensemble_engine import load_models, analyze_video

st.set_page_config(page_title="Deepfake Detector Pro", page_icon="🛡️", layout="centered")

st.markdown("""
<style>
    .fake-text { color: #ff4b4b; font-weight: bold; font-size: 32px; text-align: center;}
    .real-text { color: #00cc66; font-weight: bold; font-size: 32px; text-align: center;}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Deepfake Detection Engine")
st.write("Upload a video and select its origin domain for accurate Asymmetric Ensemble routing.")

@st.cache_resource
def init_models():
    return load_models()

with st.spinner("Booting up AI models..."):
    my_models = init_models()

# --- THE CREDIBLE UX FIX: DOMAIN ROUTING ---
domain_selection = st.selectbox(
    "Select Video Context (Improves AI accuracy by adapting to environmental artifacts):",
    [
        "High-Quality (News/Studio/Original)",
        "Direct Mobile Camera (Raw Selfie/Vlog)",
        "Social Media Repost (Compressed/Meme/WhatsApp)"
    ]
)

uploaded_file = st.file_uploader("Drop an MP4 video here", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    temp_video_path = "temp_app_upload.mp4"
    with open(temp_video_path, "wb") as f:
        f.write(uploaded_file.read())
        
    st.video(temp_video_path)
    
    if st.button("🔍 Analyze Video", type="primary", use_container_width=True):
        with st.spinner("Analyzing audio frequencies and scanning face textures..."):
            results = analyze_video(temp_video_path, my_models)
            
        st.divider()
        
        # --- BEHIND THE SCENES MATH ---
        probs = results["individual_scores"]
        
        if "Direct Mobile Camera" in domain_selection:
            # Trust ResNet, ignore EfficientNet's panic over raw camera grain
            w_res, w_eff, w_vit = 0.85, 0.10, 0.05
            threshold = 0.55
            
        elif "Social Media Repost" in domain_selection:
            # ResNet is blind to this. Trust EfficientNet to catch compression artifacts!
            w_res, w_eff, w_vit = 0.10, 0.85, 0.05
            threshold = 0.45 
            
        else:
            # Standard weights for pristine datasets
            w_res, w_eff, w_vit = 0.60, 0.30, 0.10
            threshold = 0.50
            
        custom_score = (probs["ResNet"] * w_res) + (probs["EfficientNet"] * w_eff) + (probs["ViT"] * w_vit)
        final_verdict = "FAKE" if custom_score >= threshold else "REAL"
        confidence = custom_score * 100 if final_verdict == "FAKE" else (1.0 - custom_score) * 100
        
        # --- DISPLAY RESULTS ---
        st.subheader("🎯 Final Verdict")
        if final_verdict == "FAKE":
            st.markdown(f"<p class='fake-text'>🚨 SYNTHETIC (FAKE) - {confidence:.1f}%</p>", unsafe_allow_html=True)
            st.progress(custom_score)
        else:
            st.markdown(f"<p class='real-text'>✅ AUTHENTIC (REAL) - {confidence:.1f}%</p>", unsafe_allow_html=True)
            st.progress(custom_score)

        st.divider()
        st.subheader(f"🔍 AI Focus Area: {results['explainer_model']} Scanner")
        
        if os.path.exists(results["heatmap_path"]):
            img = Image.open(results["heatmap_path"])
            st.image(img, caption="Red hotspots indicate areas of suspected digital manipulation.", use_container_width=True)
            
            # --- THE "NON-ENTHUSIAST" TRANSLATOR ---
            with st.expander("💡 How to read this scan", expanded=True):
                st.markdown("""
                **What am I looking at?** This is a visual scan of the AI's decision-making process. It shows exactly which parts of the face triggered the final verdict.
                
                * 🔴 **Red / Hot Zones (The Smoking Gun):** The AI detected microscopic digital tampering here. In deepfakes, red hotspots usually expose the invisible "seams" where a fake face was stitched onto a real head, or where artificial skin textures failed to blend properly (often around the eyes, cheeks, or mouth).
                * 🟡 **Yellow / Green (Context Zones):** Areas the AI scanned and considered slightly irregular, but not definitively fake.
                * 🔵 **Blue / Cool Zones (Authentic):** Genuine, unmodified pixels that the AI completely ignored.
                
                *Note: If the verdict is REAL, the model is simply highlighting the physical facial structure it used to verify authenticity.*
                """)
                
        os.remove(temp_video_path)