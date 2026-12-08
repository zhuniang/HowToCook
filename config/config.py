from dataclasses import dataclass
@dataclass
class Config:
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    model: str = "deepseek-flash"
    def __post_init__(self):
        if not self.llm_api_key:
            raise(ValueError("请配置llm_api_key"))
        if not self.llm_base_url:
            raise(ValueError("请配置llm_api_key"))