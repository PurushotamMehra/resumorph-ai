from typing import Literal

from pydantic import BaseModel

AIProvider = Literal[
    "mock",
    "gemini",
    "deepseek",
    "deepseek_v4_flash",
    "deepseek_v4_pro",
]


class StubMessage(BaseModel):
    message: str
