from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel


class ResumeRecord(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    filename: str
    content_text: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
