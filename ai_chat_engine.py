import os
import logging
from typing import Dict
from datetime import datetime
import streamlit as st
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from dotenv import load_dotenv
import sqlite3
import uuid
import shutil
import glob
from googletrans import Translator

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TranslationService:
    def __init__(self):
        self.translator = Translator()

    def translate(self, text: str, dest_lang: str) -> (str, str):
        try:
            detected = self.translator.detect(text)
            source_lang = detected.lang
            if source_lang == dest_lang:
                return text, source_lang
            translated = self.translator.translate(text, dest=dest_lang, src=source_lang)
            return translated.text, source_lang
        except Exception as e:
            logger.error(f"Translation failed: {e}")
            return text, 'en'

class AIProductChatEngine:
    def __init__(self, pdf_path: str = None, persist_directory: str = "chroma_db", data_folder: str = "Data"):
        self.pdf_path = pdf_path or "product_knowledge.pdf"
        self.persist_directory = persist_directory
        self.data_folder = data_folder
        self.vectorstore = None
        self.rag_chain = None
        self.chat_history = []
        self._setup_embeddings()
        self._setup_vectorstore()
        self._setup_llm()
        self._setup_rag_chain()

    def _setup_embeddings(self):
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

    def _check_for_pdf_updates(self) -> bool:
        if not os.path.exists(self.data_folder):
            return False
        pdf_files = glob.glob(os.path.join(self.data_folder, "*.pdf"))
        if not pdf_files:
            return False
        if not os.path.exists(self.persist_directory):
            return True
        vectorstore_time = os.path.getmtime(self.persist_directory)
        for pdf_file in pdf_files:
            if os.path.getmtime(pdf_file) > vectorstore_time:
                return True
        return False

    def _setup_vectorstore(self):
        needs_rebuild = self._check_for_pdf_updates()
        if needs_rebuild:
            if os.path.exists(self.persist_directory):
                shutil.rmtree(self.persist_directory)
            self._create_vectorstore_from_pdfs()
        else:
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )

    def _create_vectorstore_from_pdfs(self):
        pdf_files = glob.glob(os.path.join(self.data_folder, "*.pdf"))
        if not pdf_files:
            self._create_fallback_vectorstore()
            return
        all_documents = []
        for pdf_file in pdf_files:
            loader = PyPDFLoader(pdf_file)
            documents = loader.load()
            all_documents.extend(documents)
        if not all_documents:
            self._create_fallback_vectorstore()
            return
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        docs = text_splitter.split_documents(all_documents)
        self.vectorstore = Chroma.from_documents(
            documents=docs,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )

    def _create_fallback_vectorstore(self):
        fallback_docs = [
            "Mobitel Premium Package: Rs.2999/month, 100GB Data, Unlimited Calls, Free Netflix, Free Spotify, 5G Ready",
            "Mobitel Family Package: Rs.4999/month, 300GB Shared Data, 5 SIM Cards, Disney+ & Netflix, Parental Controls",
            "Mobitel Business Package: Rs.7999/month, Unlimited Data, Priority Network, 24/7 Support, Cloud Storage",
            "All packages include island-wide coverage, no contract commitment, 30-day money-back guarantee",
            "Mobitel offers the best network coverage in Sri Lanka with 95% 4G coverage nationwide"
        ]
        from langchain.schema import Document
        docs = [Document(page_content=content) for content in fallback_docs]
        self.vectorstore = Chroma.from_documents(
            documents=docs,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )

    def _setup_llm(self):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.3,
            max_tokens=200,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

    def _setup_rag_chain(self):
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 10, "lambda_mult": 0.5, "score_threshold": 0.3}
        )
        system_prompt = (
            "You are ALEX, a friendly and knowledgeable AI assistant for Mobitel product consultation. "
            "Use the provided context to answer questions. Keep responses concise, max 4 sentences.\n\nContext: {context}"
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        docs_chain = create_stuff_documents_chain(self.llm, self.prompt)
        self.rag_chain = create_retrieval_chain(self.retriever, docs_chain)

    def force_reload_vectorstore(self):
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)
        self._create_vectorstore_from_pdfs()
        self._setup_rag_chain()
        return True

    def chat(self, user_input: str, customer_name: str = "Customer") -> Dict[str, str]:
        try:
            enhanced_input = f"Customer {customer_name} asks: {user_input}"
            response = self.rag_chain.invoke({"input": enhanced_input})
            ai_response = response.get('answer', 'Error processing your request.')
            context_docs = response.get('context', [])
            if customer_name != "Customer" and customer_name not in ai_response:
                ai_response = f"Hi {customer_name}! {ai_response}"
            self._log_conversation(user_input, ai_response, customer_name)
            return {
                'response': ai_response,
                'context_docs': len(context_docs),
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'status': 'success'
            }
        except Exception:
            return {
                'response': "I'm sorry, I'm experiencing technical difficulties.",
                'context_docs': 0,
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'status': 'error'
            }

    def _log_conversation(self, user_input: str, ai_response: str, customer_name: str):
        entry = {
            'timestamp': datetime.now(),
            'customer': customer_name,
            'user_input': user_input,
            'ai_response': ai_response
        }
        self.chat_history.append(entry)
        self._save_to_database(entry)

    def _save_to_database(self, entry: Dict):
        conn = sqlite3.connect('product_promotion.db')
        conn.execute('''CREATE TABLE IF NOT EXISTS ai_chat_logs (
            id TEXT PRIMARY KEY,
            timestamp TIMESTAMP,
            customer_name TEXT,
            user_input TEXT,
            ai_response TEXT,
            session_id TEXT)''')
        conn.execute('''INSERT INTO ai_chat_logs VALUES (?, ?, ?, ?, ?, ?)''', (
            str(uuid.uuid4()), entry['timestamp'], entry['customer'], entry['user_input'], entry['ai_response'],
            st.session_state.get('chat_session_id', 'unknown')
        ))
        conn.commit()
        conn.close()

    def get_conversation_summary(self) -> Dict[str, int]:
        return {
            'total_messages': len(self.chat_history),
            'session_duration': len(self.chat_history) * 30,
            'last_activity': self.chat_history[-1]['timestamp'] if self.chat_history else None
        }

    def clear_history(self):
        self.chat_history = []

class StreamlitChatInterface:
    def __init__(self, chat_engine: AIProductChatEngine):
        self.chat_engine = chat_engine
        self.translator = TranslationService()
        self._initialize_session_state()

    def _initialize_session_state(self):
        if 'chat_messages' not in st.session_state:
            st.session_state.chat_messages = []
        if 'chat_session_id' not in st.session_state:
            st.session_state.chat_session_id = str(uuid.uuid4())
        if not st.session_state.chat_messages:
            initial_message = """
            Hello! I am ALEX, from Mobitel. Here are some of our packages:
            * Premium: 100GB Data, unlimited calls, free streaming.
            * Family: 300GB shared, 5 SIMs, Disney+ & Netflix.
            * Business: Unlimited data, priority access, 24/7 support.
            Wanna try out these?
            """
            sinhala_initial_message, _ = self.translator.translate(initial_message, 'si')
            st.session_state.chat_messages.append({
                "role": "assistant",
                "content": sinhala_initial_message,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "context_docs": 3
            })

    def render_chat_interface(self, customer_name: str = "Customer"):
        st.markdown("###ALEX AI - Product Consultant")
        st.markdown(f"*Chatting with: {customer_name}*")
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.chat_messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if message["role"] == "assistant" and "timestamp" in message:
                        st.caption(f"{message['timestamp']}")
        if prompt := st.chat_input("අපගේ මොබිටෙල් පැකේජ ගැන විමසන්න... (Ask about our packages...)"):
            self._handle_user_input(prompt, customer_name, chat_container)

    def _handle_user_input(self, user_input: str, customer_name: str, chat_container):
        st.session_state.chat_messages.append({"role": "user", "content": user_input})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(user_input)
        with st.spinner("ALEX හිතනවා... (ALEX is thinking...)"):
            english_input, source_lang = self.translator.translate(user_input, 'en')
            response_data = self.chat_engine.chat(english_input, customer_name)
            english_response = response_data['response']
            if source_lang != 'en':
                final_response, _ = self.translator.translate(english_response, source_lang)
            else:
                final_response = english_response
            response_data['response'] = final_response
        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": response_data['response'],
            "timestamp": response_data['timestamp'],
            "context_docs": response_data['context_docs']
        })
        with chat_container:
            with st.chat_message("assistant"):
                st.markdown(response_data['response'])
                st.caption(f"{response_data['timestamp']} |  {response_data['context_docs']} sources")
        st.rerun()

    def render_chat_sidebar(self):
        with st.sidebar:
            if st.button("Clear Chat History"):
                st.session_state.chat_messages = []
                self.chat_engine.clear_history()
                st.success("Chat history cleared!")
                st.rerun()
            if st.button("Reload Knowledge Base"):
                with st.spinner("Reloading knowledge base..."):
                    success = self.chat_engine.force_reload_vectorstore()
                if success:
                    st.success("Knowledge base reloaded successfully!")
                else:
                    st.error("Failed to reload knowledge base!")
                st.rerun()
            if st.session_state.chat_messages:
                stats = self.chat_engine.get_conversation_summary()
                st.metric("Messages", len(st.session_state.chat_messages))
                st.metric("Session Duration", f"{len(st.session_state.chat_messages) * 30}s")
            if st.session_state.chat_messages and st.button("📥 Export Chat"):
                chat_export = self._export_chat_history()
                st.download_button(
                    label="Download Chat Log",
                    data=chat_export,
                    file_name=f"chat_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )

    def _export_chat_history(self) -> str:
        export_text = f"Chat Session Export - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n" + "=" * 50 + "\n\n"
        for message in st.session_state.chat_messages:
            role = "Customer" if message["role"] == "user" else "ALEX AI"
            export_text += f"{role}: {message['content']}\n"
            if "timestamp" in message:
                export_text += f"Time: {message['timestamp']}\n"
            export_text += "\n"
        return export_text

def main():
    st.set_page_config(page_title="AI Chat Interface", page_icon="🤖", layout="wide")
    if 'chat_engine' not in st.session_state:
        with st.spinner("Initializing AI Chat Engine..."):
            st.session_state.chat_engine = AIProductChatEngine()
    chat_interface = StreamlitChatInterface(st.session_state.chat_engine)
    st.title("ALEX with you")
    customer_name = st.text_input("Customer Name", value="John Doe")
    chat_interface.render_chat_interface(customer_name)
    chat_interface.render_chat_sidebar()

if __name__ == "__main__":
    main()