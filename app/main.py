"""
レシート・領収書 構造化抽出デモ
==================================
レシートや領収書の画像をアップロードすると、Claudeの画像認識+ツール呼び出し(Function
Calling)を使って、店舗名・日付・合計金額・明細などを構造化データ(JSON)として
抽出するデモアプリです。

FAQボット版・RAG版との違い:
    自由なテキストで回答させるのではなく、tool_choiceでツールの呼び出しを強制することで、
    「必ず決まった形式のJSONで返ってくる」ことを保証しています。人が読む文章ではなく、
    後続の業務システムにそのまま渡せるデータを作る、という用途を想定した構成です。

起動方法:
    uv run uvicorn app.main:app --reload

環境変数:
    ANTHROPIC_API_KEY - Anthropic の APIキー (.env に設定してください)
"""

import base64
import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import ExtractedReceipt, ExtractResponse

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"

MODEL_NAME = "claude-sonnet-5"
MAX_FILE_SIZE = 8 * 1024 * 1024  # 8MB
SUPPORTED_MEDIA_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}


class UTF8JSONResponse(JSONResponse):
    # ブラウザで直接開いたときに日本語が文字化けしないよう、charsetを明示する。
    media_type = "application/json; charset=utf-8"


app = FastAPI(title="レシート構造化抽出デモ", default_response_class=UTF8JSONResponse)
app.mount("/samples", StaticFiles(directory=BASE_DIR / "samples"), name="samples")

# レシートの内容を構造化して記録させるためのツール定義。
# tool_choiceでこのツールの呼び出しを強制することで、必ずこの形式のJSONで結果を得る。
RECORD_RECEIPT_TOOL = {
    "name": "record_receipt",
    "description": "レシート・領収書の画像から読み取った内容を構造化して記録する。",
    "input_schema": {
        "type": "object",
        "properties": {
            "store_name": {
                "type": ["string", "null"],
                "description": "店舗名・発行者名。読み取れない場合はnull。",
            },
            "date": {
                "type": ["string", "null"],
                "description": "発行日。可能であればYYYY-MM-DD形式に正規化する。読み取れない場合はnull。",
            },
            "total_amount": {
                "type": ["number", "null"],
                "description": "合計金額(円)。読み取れない場合はnull。",
            },
            "tax_amount": {
                "type": ["number", "null"],
                "description": "消費税額(円)。記載がない場合はnull。",
            },
            "payment_method": {
                "type": ["string", "null"],
                "description": "支払い方法(現金・クレジットカードなど)。記載がない場合はnull。",
            },
            "items": {
                "type": "array",
                "description": "明細品目のリスト。読み取れる範囲でよい。",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "price": {"type": ["number", "null"]},
                    },
                    "required": ["name"],
                },
            },
        },
        "required": ["store_name", "total_amount", "items"],
    },
}


@app.get("/")
def index():
    return FileResponse(STATIC_INDEX)


@app.post("/api/extract", response_model=ExtractResponse)
async def extract(file: UploadFile):
    if file.content_type not in SUPPORTED_MEDIA_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"対応していないファイル形式です({file.content_type})。JPEG/PNG/GIF/WebPのいずれかをアップロードしてください。",
        )

    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="ファイルサイズが大きすぎます(上限8MB)。")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="ANTHROPIC_API_KEY が設定されていません。.env ファイルに設定してください(.env.example を参照)。",
        )

    image_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")

    client = Anthropic(api_key=api_key)
    message = client.messages.create(
        model=MODEL_NAME,
        max_tokens=1024,
        tools=[RECORD_RECEIPT_TOOL],
        tool_choice={"type": "tool", "name": "record_receipt"},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": file.content_type,
                            "data": image_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": "この画像はレシートまたは領収書です。record_receiptツールを使って内容を記録してください。読み取れない項目はnullにしてください。",
                    },
                ],
            }
        ],
    )

    tool_input = None
    for block in message.content:
        if block.type == "tool_use" and block.name == "record_receipt":
            tool_input = block.input
            break

    if tool_input is None:
        raise HTTPException(status_code=502, detail="Claudeから構造化データを取得できませんでした。")

    receipt = ExtractedReceipt.model_validate(tool_input)
    return ExtractResponse(receipt=receipt)
