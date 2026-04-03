import os
import json
import base64
import httpx
import io
import pytesseract
from PIL import Image
from pdf2image import convert_from_bytes
from datetime import datetime
from typing import List, Optional, Any
from dateutil import parser
from tenacity import retry, stop_after_attempt, wait_fixed

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from supabase import create_client, Client

# Load environment variables
load_dotenv()

# --- ENVIRONMENT-AWARE SYSTEM CONFIG ---
# This allows the same code to work on Windows and in Docker/Render
if os.name == 'nt':  # Windows Environment
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    POPPLER_PATH = r'C:\Users\adity\Downloads\Release-25.12.0-0\poppler-25.12.0\Library\bin' 
else:  # Linux/Docker Environment
    # Linux finds these automatically if installed via the Dockerfile
    pytesseract.pytesseract.tesseract_cmd = 'tesseract'
    POPPLER_PATH = None 

app = FastAPI(title="InvoiceAI Pro - Enterprise Extraction Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Supabase
supabase: Client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

# OpenRouter Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_ID = "google/gemini-2.0-flash-001" 

# --- RETRY LOGIC (Bonus Requirement) ---
@retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
async def call_llm_with_retry(payload: dict):
    """Retries the LLM call 3 times if the API is busy or flickers"""
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=60.0
        )
        response.raise_for_status()
        return response.json()

def extract_raw_text(file_bytes: bytes, content_type: str) -> str:
    """Uses Tesseract to extract raw text from Images or PDFs"""
    try:
        if "pdf" in content_type:
            # Uses POPPLER_PATH on Windows, defaults to system path on Linux
            images = convert_from_bytes(file_bytes, poppler_path=POPPLER_PATH) if POPPLER_PATH else convert_from_bytes(file_bytes)
            text = ""
            for img in images:
                text += pytesseract.image_to_string(img)
            return text
        else:
            img = Image.open(io.BytesIO(file_bytes))
            return pytesseract.image_to_string(img)
    except Exception as e:
        print(f"OCR Error: {e}")
        return ""

@app.post("/upload")
async def process_invoice(file: UploadFile = File(...)):
    try:
        content = await file.read()
        file_type = file.content_type
        
        # 1. OCR Step (Requirement 2)
        raw_ocr_text = extract_raw_text(content, file_type)

        # 2. Storage Step
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        safe_filename = f"{timestamp}_{file.filename.replace(' ', '_')}"
        file_path = f"public/{safe_filename}"
        supabase.storage.from_("invoices").upload(path=file_path, file=content)
        file_url = supabase.storage.from_("invoices").get_public_url(file_path)

        # 3. LLM Parsing + Learning System Context (Requirement 3 & Bonus)
        payload = {
            "model": MODEL_ID,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an adaptive accounting AI. Return JSON only. "
                        "Requirement: Auto-group/Normalize vendors. (e.g., 'Zomato Limited' and 'ZOMATO' become 'Zomato'). "
                        "Requirement: Provide a confidence_score (0.0-1.0) based on text clarity."
                    )
                },
                {
                    "role": "user",
                    "content": f"Extract: vendor_name, total_amount (float), currency, invoice_date. \n\nTEXT:\n{raw_ocr_text}"
                }
            ],
            "response_format": {"type": "json_object"}
        }

        # 4. LLM Execution with Retry
        ai_res = await call_llm_with_retry(payload)
        parsed_json = json.loads(ai_res['choices'][0]['message']['content'])
        extracted_data = parsed_json[0] if isinstance(parsed_json, list) else parsed_json

        # 5. Data Cleaning & Validation (Requirement 4)
        v_name = extracted_data.get("vendor_name") or "Unknown Vendor"
        
        try:
            t_amount = float(extracted_data.get("total_amount") or 0.0)
        except (ValueError, TypeError):
            t_amount = 0.0

        raw_date = extracted_data.get("invoice_date")
        formatted_date = None
        if raw_date:
            try:
                formatted_date = parser.parse(str(raw_date)).strftime('%Y-%m-%d')
            except Exception:
                formatted_date = None

        # 6. Duplicate Detection (Requirement: Detect Duplicates)
        existing = supabase.table("invoices").select("id").match({
            "vendor_name": v_name,
            "total_amount": t_amount
        }).execute()
        is_duplicate = len(existing.data) > 0

        # 7. Final Database Insertion
        db_insert = {
            "file_url": file_url,
            "vendor_name": v_name,
            "total_amount": t_amount,
            "currency": extracted_data.get("currency", "INR"),
            "invoice_date": formatted_date,
            "raw_data": extracted_data,
            "is_duplicate": is_duplicate
        }
        supabase.table("invoices").insert(db_insert).execute()

        return {"message": "Success", "duplicate": is_duplicate, "data": extracted_data}

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/analytics")
async def get_analytics():
    """Requirement 5: Dashboard for Analytics"""
    try:
        res = supabase.table("invoices").select("*").execute()
        data = res.data
        
        valid_entries = [item for item in data if item.get('total_amount') is not None]
        
        currency_totals = {}
        vendor_breakdown = {} 
        monthly_trends = {}

        for item in valid_entries:
            amt = float(item['total_amount'])
            curr = item.get('currency') or "INR"
            
            # Currency Totals
            currency_totals[curr] = currency_totals.get(curr, 0) + amt

            # Vendor Grouping
            v = item.get('vendor_name') or "Unknown Vendor"
            vendor_breakdown[v] = vendor_breakdown.get(v, 0) + amt

            # Monthly Trends
            date_str = item.get('invoice_date')
            if date_str:
                month_key = date_str[:7] 
                monthly_trends[month_key] = monthly_trends.get(month_key, 0) + amt

        return {
            "total_invoices": len(data),
            "currency_wise": currency_totals,
            "vendor_breakdown": vendor_breakdown,
            "monthly_trends": dict(sorted(monthly_trends.items())),
            "recent_entries": data[-10:] if data else []
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # 0.0.0.0 is necessary for Docker/Render to expose the port
    uvicorn.run(app, host="0.0.0.0", port=8000)