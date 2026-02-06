import streamlit as st
from googletrans import Translator

# Supported languages
LANGUAGES = {
    'fr': 'French',
    'en': 'English',
    'es': 'Spanish',
    'de': 'German',
    'ar': 'Arabic',
    'zh-cn': 'Chinese (Simplified)',
    'ru': 'Russian',
    'ja': 'Japanese',
    'it': 'Italian'
}

# App title and description
st.title("Automatic Translation Tool")
st.write("Use Google Translate to translate text into the language of your choice.")

# User input text area
text_to_translate = st.text_area("📝 Text to translate")

# Language selectors
source_lang = st.selectbox(
    "Source language",
    options=list(LANGUAGES.keys()),
    format_func=lambda code: LANGUAGES[code]
)

target_lang = st.selectbox(
    "Target language",
    options=list(LANGUAGES.keys()),
    index=1,  # default to English
    format_func=lambda code: LANGUAGES[code]
)

# Translate button
if st.button("Translate") and text_to_translate:
    translator = Translator()
    try:
        translation = translator.translate(
            text_to_translate,
            src=source_lang,
            dest=target_lang
        )
        st.success(f"📘 Translation:\n{translation.text}")
    except Exception as e:
        st.error(f"Error: {e}")
