import os
import re
import random
from datetime import datetime

import streamlit as st
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# To ensure that the required NLTK datasets are downloaded 
def download_nltk_data():
    required_data = [
        ('tokenizers/punkt', 'punkt'),
        ('corpora/stopwords', 'stopwords'),
        ('corpora/wordnet', 'wordnet'),
        ('vader_lexicon', 'vader_lexicon')
    ]
    for data_path, download_name in required_data:
        try:
            nltk.data.find(data_path)
        except LookupError:
            try:
                # downloading missing dataset
                nltk.download(download_name, quiet=True)
            except Exception as e:
                st.warning(f"Could not download {download_name}: {e}")

download_nltk_data()

try:
    stop_words = set(stopwords.words('english'))
except Exception:
    stop_words = set([
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those',
        'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'
    ])

try:
    lemmatizer = WordNetLemmatizer()
except Exception:
    lemmatizer = None

try:
    sia = SentimentIntensityAnalyzer()
except Exception:
    sia = None


# default dataset in case of errors
DEFAULT_FAQ_DATA = [
    {
        "question": "What are your shipping options?",
        "answer": "We offer standard shipping (3-5 business days) for $5.99, express shipping (1-2 business days) for $12.99, and free shipping on orders over $50."
    },
    {
        "question": "Who are you?",
        "answer": "I'm your personal assistant for e-commerce related questions."
    },
    {
        "question": "What is your name?",
        "answer": "I'm EComm-Chat."
    },
    {
        "question": "How can I track my order?",
        "answer": "You can track your order by logging into your account and clicking on 'Order History' or by using the tracking number sent to your email."
    },
    {
        "question": "What is your return policy?",
        "answer": "We accept returns within 30 days of purchase. Items must be unused and in original packaging. Return shipping is free for defective items."
    },
    {
        "question": "Do you offer international shipping?",
        "answer": "Yes, we ship to over 50 countries worldwide. International shipping costs vary by destination and typically take 7-14 business days."
    },
    {
        "question": "How can I change or cancel my order?",
        "answer": "You can modify or cancel your order within 1 hour of placing it by contacting our customer service team or through your account dashboard."
    },
    {
        "question": "What payment methods do you accept?",
        "answer": "We accept all major credit cards (Visa, MasterCard, American Express), PayPal, Apple Pay, and Google Pay."
    },
    {
        "question": "How do I apply a discount code?",
        "answer": "Enter your discount code in the 'Promo Code' field during checkout, then click 'Apply' to see the discount reflected in your total."
    },
    {
        "question": "What if I receive a damaged item?",
        "answer": "If you receive a damaged item, please contact us immediately with photos of the damage. We'll arrange a replacement or full refund at no cost to you."
    },
    {
        "question": "Do you have a customer service phone number?",
        "answer": "Yes, you can reach our customer service team at 1-800-123-4567, available Monday–Friday 9 AM–6 PM EST."
    },
    {
        "question": "How do I create an account?",
        "answer": "Click 'Sign Up' at the top of our website, enter your email, and create a password. You can also sign up during checkout."
    }
]


# loading the data preprocessing it and genrate response
class FAQBot:

    def __init__(self, faq_path: str = 'Ecommerce_FAQ_Chatbot_dataset.JSON'):

        # Load  dataset from file 
        if os.path.exists(faq_path):
            try:
                import json
                with open(faq_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                if isinstance(data, dict) and 'questions' in data:
                    self.faq_df = pd.DataFrame(data['questions'])
                elif isinstance(data, list):
                    self.faq_df = pd.DataFrame(data)
                else:
                    raise ValueError("Unsupported JSON structure")
                st.success(f"Successfully loaded {len(self.faq_df)} FAQ entries from {faq_path}")
            except Exception as e:
                # if loading fails
                st.warning(f"Error loading FAQ file: {e}. Using default FAQ data.")
                self.faq_df = pd.DataFrame(DEFAULT_FAQ_DATA)
        else:
            # if file not found
            st.warning(f"FAQ file '{faq_path}' not found. Using default FAQ data.")
            self.faq_df = pd.DataFrame(DEFAULT_FAQ_DATA)

        # loaded data structure
        if 'question' not in self.faq_df or 'answer' not in self.faq_df:
            raise ValueError("FAQ dataset must contain 'question' and 'answer' fields.")

        # store lists of questions and answers
        self.questions = self.faq_df['question'].astype(str).tolist()
        self.answers = self.faq_df['answer'].astype(str).tolist()

        # set up TF-IDF vectorizer for semantic similarity
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            max_features=2000
        )
        preprocessed_questions = self._preprocess_list(self.questions)
        self.question_vectors = self.vectorizer.fit_transform(preprocessed_questions)

        # regex patterns
        self.greeting_patterns = [r"\b(hi|hello|hey|good (morning|afternoon|evening)|greetings)\b"]
        self.goodbye_patterns = [r"\b(bye|goodbye|see you|farewell|thanks|thank you)\b"]


    # preprocessing 
    def _preprocess(self, text: str) -> str:
        try:
            txt = text.lower()
            txt = re.sub(r'[^a-zA-Z\s]', ' ', txt)
            tokens = word_tokenize(txt)
            if lemmatizer:
                lemmas = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 2]
            else:
                lemmas = [t for t in tokens if t not in stop_words and len(t) > 2]
            return ' '.join(lemmas)
        except Exception:
            # simple split tokenization fails
            txt = text.lower()
            txt = re.sub(r'[^a-zA-Z\s]', ' ', txt)
            words = txt.split()
            return ' '.join([w for w in words if len(w) > 2])

    def _preprocess_list(self, texts: list) -> list:
        return [self._preprocess(t) for t in texts]


    #analyzing the sentiment polarity
    def analyze_sentiment(self, text: str) -> str:
        if not sia:
            return 'neutral'
        try:
            score = sia.polarity_scores(text)['compound']
            if score >= 0.05:
                return 'positive'
            elif score <= -0.05:
                return 'negative'
            else:
                return 'neutral'
        except Exception:
            return 'neutral'

    # generating response
    def get_response(self, user_input: str) -> str:

        # if greetings
        for pat in self.greeting_patterns:
            if re.search(pat, user_input, re.IGNORECASE):
                return "Hello! How can I assist you with your shopping today?"

        # if end of the conversation
        for pat in self.goodbye_patterns:
            if re.search(pat, user_input, re.IGNORECASE):
                return "Goodbye! Have a great day."

        # semantic  matching
        processed = self._preprocess(user_input)
        if processed.strip():
            vec = self.vectorizer.transform([processed])
            sims = cosine_similarity(vec, self.question_vectors)[0]
            best_idx = sims.argmax()
            best_similarity = sims[best_idx]
            if best_similarity >= 0.15:
                return self.answers[best_idx]

        # default answer
        return "I'm sorry, I didn't understand that. Could you please rephrase your question?"


# user interface 
def main():
   
    st.title("ECommerce FAQ Chatbot")
    st.write("Ask me anything about our e-commerce store!")

    # initializing the bot and the message storage
    if 'bot' not in st.session_state:
        st.session_state.bot = FAQBot()

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # displaying existing chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # collecting user input and generate response
    if prompt := st.chat_input("Type your question here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        response = st.session_state.bot.get_response(prompt)
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)

    # sidebar 
    with st.sidebar:
        st.header("📋 FAQ Categories")
        st.write(f"**Total FAQ entries:** {len(st.session_state.bot.questions)}")
        st.subheader("Sample Questions:")
        for i, question in enumerate(st.session_state.bot.questions[:5], 1):
            st.write(f"{i}. {question}")
        st.header("🌐 Language Support")
        st.write("• English")
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()
