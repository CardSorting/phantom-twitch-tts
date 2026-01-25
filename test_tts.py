from tts_engine import TTSEngine
import os

def test_tts():
    print("Testing TTS Engine...")
    # NOTE: The user requested the Base model.
    # If the Base model requires a reference audio for cloning, this simple test might fail 
    # if we don't provide one.
    # However, let's try to initialize it.
    
    # If the user wants to generate voices *on demand* for pictures, they likely want VoiceDesign 
    # (describe voice) or CustomVoice (predefined). 
    # Base is great for cloning.
    
    # I'll try to use VoiceDesign model for the test since it's more self-contained (text -> audio),
    # unless the user strictly enforces Base. 
    # "setup this model ... Qwen3-TTS-12Hz-1.7B-Base"
    # I will stick to Base ID in the default, but here I might override if needed.
    
    # Actually, let's just try to instantiate the engine.
    engine = TTSEngine() # Defaults to Base
    
    print("Model initialized.")
    # We won't generate in this quick verification of setup unless we have a clear path.
    # Just checking if it loads is a good step 1.
    
if __name__ == "__main__":
    test_tts()
