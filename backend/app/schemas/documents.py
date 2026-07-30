from pydantic import BaseModel
from datetime import datetime

class DocumentOut(BaseModel):
    id :str
    filename: str
    status: str
    created_at: datetime
    file_path: str