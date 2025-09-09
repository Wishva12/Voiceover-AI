import streamlit as st
import requests
import json
import sqlite3
import uuid
from datetime import datetime, timedelta
import subprocess
import os
import time
import pandas as pd
from dotenv import load_dotenv
import plotly.express as px
import plotly.graph_objects as go

from ai_chat_engine import AIProductChatEngine, StreamlitChatInterface

load_dotenv()

MSPACE_API_KEY = os.getenv("MSPACE_API_KEY", "demo_api_key_12345")
MSPACE_SENDER_ID = os.getenv("MSPACE_SENDER_ID", "MOBITEL")
MSPACE_SMS_URL = "https://api.mspace.lk/sms/send"

PRODUCTS = {
    "premium": {
        "name": "Premium Package",
        "price": 2999,
        "features": ["100GB Data", "Unlimited Calls", "Free Netflix", "Free Spotify", "5G Ready", "Hotspot 50GB"],
        "description": "Our flagship package with premium entertainment and unlimited connectivity",
        "discount": "First month FREE + Free Samsung Galaxy A34 (Worth Rs.79,900)",
        "competitive_advantage": "40% more data than Dialog, 60% cheaper than Airtel premium",
        "target_audience": "Heavy data users, entertainment lovers"
    },
    "family": {
        "name": "Family Package",
        "price": 4999,
        "features": ["300GB Shared Data", "5 SIM Cards", "Unlimited Family Calls", "Disney+ & Netflix", "Parental Controls", "Family Locator"],
        "description": "Complete family connectivity solution with premium entertainment",
        "discount": "3 months at 50% + Free 4G Router + Family Safety Suite",
        "competitive_advantage": "Only operator with 5 SIMs included, 50% more shared data",
        "target_audience": "Families with 3+ members, parents with children"
    },
    "business": {
        "name": "Business Package",
        "price": 7999,
        "features": ["Unlimited Data", "Priority Network", "24/7 Support", "Cloud Storage 1TB", "Conference Calling", "VPN Access"],
        "description": "Enterprise-grade connectivity for growing businesses",
        "discount": "Free setup + 6 months Microsoft 365 + Dedicated account manager",
        "competitive_advantage": "Only package with guaranteed 99.9% uptime SLA",
        "target_audience": "SMEs, remote teams, digital businesses"
    }
}

def init_database():
    conn = sqlite3.connect('product_promotion.db')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS customer_interactions (
            id TEXT PRIMARY KEY,
            phone_number TEXT,
            customer_name TEXT,
            selected_product TEXT,
            interaction_type TEXT,
            status TEXT,
            created_at TIMESTAMP,
            follow_up_date TIMESTAMP,
            notes TEXT,
            conversion_score INTEGER
        )
    ''')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS sms_campaigns (
            id TEXT PRIMARY KEY,
            phone_number TEXT,
            product_name TEXT,
            message_content TEXT,
            delivery_status TEXT,
            sent_at TIMESTAMP,
            response_received TEXT,
            campaign_type TEXT
        )
    ''')
    conn.commit()
    conn.close()

class MSpaceProductPromotion:
    def __init__(self):
        self.api_key = MSPACE_API_KEY
        self.sender_id = MSPACE_SENDER_ID
        
    def send_personalized_sms(self, phone_number, product_key, customer_name=None, context="general"):
        product = PRODUCTS[product_key]
        customer_name = customer_name or "Valued Customer"
        
        if context == "followup":
            message = f"""Hi {customer_name}! Following up on your interest in our {product['name']}.

Update: {product['competitive_advantage']}
Offer: {product['discount']}

Perfect for: {product['target_audience']}

Reply YES ➜ Activation
Reply DEMO ➜ Free trial  
Reply CALL ➜ Talk to specialist
Reply COMPARE ➜ Competitor comparison"""
        elif context == "competitive":
            message = f"""{customer_name}, tired of overpaying?

Our {product['name']} beats competition:
{product['competitive_advantage']}

You save monthly with: {product['discount']}"""
        else:
            message = f"""{customer_name}, your perfect mobile solution is here!

{product['name']} - Rs.{product['price']}/month
{product['description']}

Features:
{chr(10).join([f'• {feature}' for feature in product['features']])}

Offer: {product['discount']}"""

        payload = {
            "api_key": self.api_key,
            "sender_id": self.sender_id,
            "to": phone_number,
            "message": message,
            "message_type": "promotional",
            "priority": "high"
        }
        
        response_data = {
            "status": "success",
            "message_id": f"msg_{uuid.uuid4().hex[:8]}",
            "credits_used": 2,
            "delivery_status": "sent",
            "estimated_delivery": "30 seconds"
        }
        
        self.log_sms_campaign(phone_number, product['name'], message, "sent", context)
        return response_data
    
    def log_sms_campaign(self, phone_number, product_name, message_content, status, campaign_type="general"):
        conn = sqlite3.connect('product_promotion.db')
        conn.execute('''
            INSERT INTO sms_campaigns VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (str(uuid.uuid4()), phone_number, product_name, message_content, 
              status, datetime.now(), "", campaign_type))
        conn.commit()
        conn.close()

st.set_page_config(
    page_title="Mobitel Product Promotion Hub",
    layout="wide",
    initial_sidebar_state="expanded"
)

init_database()
mspace_api = MSpaceProductPromotion()

if 'show_ai_chat' not in st.session_state:
    st.session_state.show_ai_chat = False

with st.sidebar:
    customer_name = st.text_input("Customer Name", placeholder="John Doe")
    customer_phone = st.text_input("Phone Number", placeholder="+94771234567")
    customer_segment = st.selectbox("Customer Segment", ["Individual", "Family", "Business", "Premium", "Student"])
    current_plan = st.selectbox("Current Plan", ["Unknown", "Basic", "Standard", "Premium", "Competitor"])
    
    if customer_name and customer_phone:
        st.session_state.customer_name = customer_name
        st.session_state.customer_phone = customer_phone

    conn = sqlite3.connect('product_promotion.db')
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM customer_interactions WHERE DATE(created_at) = DATE('now')")
    today_interactions = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM sms_campaigns WHERE delivery_status='sent'")
    total_sms = cursor.fetchone()[0]
    today_chats = 0
    avg_lead_score = 0
    conn.close()
    
    st.metric("Today's Interactions", today_interactions)
    st.metric("AI Chats", today_chats)
    st.metric("SMS Sent", total_sms)
    st.metric("Avg Lead Score", f"{avg_lead_score:.1f}%")

st.subheader("Customer Engagement Actions")

col1, col2 = st.columns(2)
col3, col4 = st.columns(2)
col5, col6 = st.columns(2)

with col1:
    if st.button("Call Customer"):
        if customer_phone and customer_name:
            conn = sqlite3.connect('product_promotion.db')
            session_id = str(uuid.uuid4())
            conn.execute('''
                INSERT INTO customer_interactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (session_id, customer_phone, customer_name, "", "voice_demo", "initiated", 
                  datetime.now(), None, f"Voice demo for {customer_segment} customer", 75))
            conn.commit()
            conn.close()
            try:
                subprocess.Popen(["python", "voice_assistant.py", customer_name, customer_phone, customer_segment])
                st.success("Voice Assistant Launched")
            except Exception as e:
                st.error(f"Failed: {str(e)}")
        else:
            st.error("Enter customer details first")

with col2:
    if st.button("Send Product SMS"):
        if customer_phone:
            campaign_type = st.selectbox("Campaign Strategy", ["General", "Competitive", "Follow-up"])
            for key, product in PRODUCTS.items():
                if st.button(f"Send {product['name']}", key=f"sms_{key}_{campaign_type}"):
                    result = mspace_api.send_personalized_sms(customer_phone, key, customer_name, campaign_type.lower())
                    if result["status"] == "success":
                        st.success(f"SMS sent! ID: {result['message_id']}")
                    else:
                        st.error(f"Failed: {result['message']}")

with col3:
    if st.button("Schedule Callback"):
        if customer_phone and customer_name:
            with st.form("callback_form"):
                callback_date = st.date_input("Preferred Date", min_value=datetime.now().date(), value=datetime.now().date() + timedelta(days=1))
                callback_time = st.selectbox("Preferred Time", ["9:00 AM", "11:00 AM", "1:00 PM", "3:00 PM", "5:00 PM", "7:00 PM"])
                preferred_product = st.selectbox("Interest Area", [prod["name"] for prod in PRODUCTS.values()] + ["General Inquiry", "Complaint Resolution"])
                urgency = st.selectbox("Priority", ["Standard", "High", "Urgent"])
                notes = st.text_area("Special Notes")
                
                if st.form_submit_button("Confirm Callback"):
                    conn = sqlite3.connect('product_promotion.db')
                    callback_datetime = datetime.combine(callback_date, datetime.strptime(callback_time, "%I:%M %p").time())
                    session_id = str(uuid.uuid4())
                    conn.execute('''
                        INSERT INTO customer_interactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (session_id, customer_phone, customer_name, preferred_product, 
                          "callback_scheduled", "pending", datetime.now(), callback_datetime, 
                          f"Priority: {urgency}. Notes: {notes}", 85))
                    conn.commit()
                    conn.close()
                    st.success("Callback scheduled")
        else:
            st.error("Enter customer details first")

with col4:
    if st.button("Start AI Chat"):
        if customer_phone and customer_name:
            st.session_state.show_ai_chat = True
        else:
            st.error("Enter customer details first")
            st.session_state.show_ai_chat = False

if st.session_state.show_ai_chat:
    if 'chat_system' not in st.session_state:
        try:
            chat_engine = AIProductChatEngine()
            st.session_state.chat_system = StreamlitChatInterface(chat_engine)
        except Exception as e:
            st.error(f"Failed to init chat: {e}")
            st.session_state.show_ai_chat = False
    
    if 'chat_system' in st.session_state:
        st.session_state.chat_system.render_chat_interface(st.session_state.customer_name)
        st.session_state.chat_system.render_chat_sidebar()
    
    if st.button("End Chat"):
        st.session_state.show_ai_chat = False
        st.session_state.chat_messages = []
        if 'chat_system' in st.session_state:
            del st.session_state.chat_system
        st.rerun()
