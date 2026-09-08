from pydantic import BaseModel


class ReceiptItem(BaseModel):
    name: str
    price: float | None = None


class ExtractedReceipt(BaseModel):
    store_name: str | None = None
    date: str | None = None
    total_amount: float | None = None
    tax_amount: float | None = None
    payment_method: str | None = None
    items: list[ReceiptItem] = []


class ExtractResponse(BaseModel):
    receipt: ExtractedReceipt
